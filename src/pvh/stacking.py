"""Ансамбль с весами из бэктеста, привязанный к naive.

прогноз = naive × exp(Σ w_m · log(f_m / naive)),  0 ≤ w_m ≤ 1, Σ w_m ≤ 1,
веса минимизируют сумму |лог-ошибки| на бэктесте (≈ sMAPE; квадратичная ошибка переоценивает
крупные кризисные движения и «разжимает» поправки), отдельно для корзин горизонтов.
Нулевые веса = чистый naive: член попадает в ансамбль, только если на прошлом реально помогал.

Честная оценка в бэктесте (oos_stack_records): для отсечки o веса учатся только на отсечках p,
у которых весь горизонт закончился к o (p + H недель ≤ o). Для боевого прогноза — на всех отсечках
бэктеста (они все до боевой отсечки), веса сохраняются в outputs/stack_weights.csv.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .models.base import Context, Forecaster

ANCHOR = "naive"


def _log_tables(records: pd.DataFrame, members: list[str]):
    piv = lambda m, col: np.log(records[records["model"] == m].pivot(index="origin", columns="h", values=col))  # noqa: E731
    N = piv(ANCHOR, "forecast")
    A = piv(ANCHOR, "actual")
    D = {m: piv(m, "forecast").reindex_like(N) - N for m in members}   # отклонение члена от naive, в логарифмах
    return N, A - N, D


def _fit(target: pd.DataFrame, D: dict, members: list[str], origins, hs) -> np.ndarray:
    X = np.column_stack([D[m].loc[origins, hs].to_numpy().ravel() for m in members])
    yv = target.loc[origins, hs].to_numpy().ravel()
    ok = np.isfinite(X).all(axis=1) & np.isfinite(yv)
    if ok.sum() < len(members) * 10:
        return np.zeros(len(members))
    return _l1_weights(X[ok], yv[ok])


def _l1_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """min Σ|y − Xw| при 0 ≤ w ≤ 1, Σw ≤ 1 — линейная программа: переменные [w, e⁺, e⁻]."""
    n, k = X.shape
    c = np.concatenate([np.zeros(k), np.ones(2 * n)])
    A_eq = np.hstack([X, np.eye(n), -np.eye(n)])            # Xw + e⁺ − e⁻ = y
    A_ub = np.concatenate([np.ones(k), np.zeros(2 * n)])[None, :]
    res = linprog(c, A_ub=A_ub, b_ub=[1.0], A_eq=A_eq, b_eq=y,
                  bounds=[(0, 1)] * k + [(0, None)] * (2 * n), method="highs")
    return res.x[:k] if res.success else np.zeros(k)


def fit_weights(records: pd.DataFrame, members: list[str], buckets, origins=None) -> pd.DataFrame:
    """Таблица весов: строка — корзина горизонтов (h_from, h_to), колонки — члены."""
    N, T, D = _log_tables(records, members)
    origins = list(N.index if origins is None else origins)
    rows = []
    for lo, hi in buckets:
        hs = [h for h in range(lo, hi + 1) if h in N.columns]
        rows.append({"h_from": lo, "h_to": hi, **dict(zip(members, _fit(T, D, members, origins, hs)))})
    return pd.DataFrame(rows)


def apply_weights(weights: pd.DataFrame, naive_f: np.ndarray, member_f: dict[str, np.ndarray]) -> np.ndarray:
    ln = np.log(np.asarray(naive_f, dtype=float))
    out = ln.copy()
    h = np.arange(1, len(ln) + 1)
    for _, row in weights.iterrows():
        sel = (h >= row["h_from"]) & (h <= row["h_to"])
        for m, f in member_f.items():
            w = float(row.get(m, 0.0))
            if w:
                out[sel] += w * (np.log(np.asarray(f, dtype=float)[sel]) - ln[sel])
    return np.exp(out)


def oos_stack_records(records: pd.DataFrame, members: list[str], buckets, horizon: int,
                      min_past: int = 52, name: str = "stack") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Записи бэктеста для стека с весами только из прошлого + история весов по отсечкам."""
    N, T, D = _log_tables(records, members)
    origins = list(N.index)
    base = records[records["model"] == ANCHOR].set_index(["origin", "h"]).sort_index()
    out, hist_w = [], []
    for o in origins:
        past = [p for p in origins if p + pd.Timedelta(weeks=horizon) <= o]
        f = np.exp(N.loc[o].to_numpy())
        if len(past) >= min_past:
            w = fit_weights(records, members, buckets, origins=past)
            f = apply_weights(w, f, {m: np.exp(N.loc[o] + D[m].loc[o]).to_numpy() for m in members})
            hist_w.append(w.assign(origin=o))
        g = base.loc[o].reset_index()
        out.append(g.assign(model=name, forecast=f[: len(g)], origin=o))
    rec = pd.concat(out, ignore_index=True)[records.columns]
    return rec, (pd.concat(hist_w, ignore_index=True) if hist_w else pd.DataFrame())


class StackEnsemble(Forecaster):
    """Боевой стек: веса из файла, который пишет `run.py backtest` (модель stack в списке моделей)."""

    def __init__(self, weights_path: str | Path, builder: Callable[[str], Forecaster]):
        p = Path(weights_path)
        if not p.exists():
            raise FileNotFoundError(f"Нет {p} — сначала `python run.py backtest` с моделью stack в списке")
        self.weights = pd.read_csv(p)
        self.members = [c for c in self.weights.columns if c not in ("h_from", "h_to")]
        self._builder = builder
        self._models: dict[str, Forecaster] = {}

    def _member(self, m: str, ctx: Context) -> np.ndarray:
        if m not in ctx.cache:
            self._models.setdefault(m, self._builder(m))
            ctx.cache[m] = self._models[m].predict(ctx)
        return np.asarray(ctx.cache[m], dtype=float)

    def predict(self, ctx: Context) -> np.ndarray:
        used = [m for m in self.members if self.weights[m].abs().sum() > 0]
        return apply_weights(self.weights, self._member(ANCHOR, ctx), {m: self._member(m, ctx) for m in used})


# --- Переключатель по горизонтам: на каждую корзину h — одна лучшая модель ---------------------------

def _bucket_errors(records: pd.DataFrame, candidates: list[str]) -> pd.DataFrame:
    """sMAPE каждой записи (%), таблица (origin, h) × модель."""
    r = records[records["model"].isin(candidates)]
    ape = 200 * (r["forecast"] - r["actual"]).abs() / (r["forecast"].abs() + r["actual"].abs())
    return r.assign(ape=ape).pivot_table(index=["origin", "h"], columns="model", values="ape")


def select_best(records: pd.DataFrame, candidates: list[str], buckets, origins=None) -> pd.DataFrame:
    """Для каждой корзины горизонтов — модель с наименьшим средним sMAPE на заданных отсечках."""
    E = _bucket_errors(records, candidates)
    if origins is not None:
        E = E[E.index.get_level_values("origin").isin(list(origins))]
    rows = []
    for lo, hi in buckets:
        h = E.index.get_level_values("h")
        m = E[(h >= lo) & (h <= hi)].mean()
        rows.append({"h_from": lo, "h_to": hi, "model": m.idxmin(), "smape": m.min()})
    return pd.DataFrame(rows)


def oos_select_records(records: pd.DataFrame, candidates: list[str], buckets, horizon: int,
                       min_past: int = 52, name: str = "switch") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Честный переключатель: на отсечке o модель для корзины выбирается только по прошлым отсечкам.

    Пока прошлых отсечек меньше min_past — naive. Возвращает записи бэктеста и историю выбора.
    """
    origins = sorted(records["origin"].unique())
    by = records.set_index(["model", "origin"]).sort_index()
    E = _bucket_errors(records, candidates)
    eo = E.index.get_level_values("origin")
    out, hist = [], []
    for o in origins:
        past = [p for p in origins if p + pd.Timedelta(weeks=horizon) <= o]
        g = by.loc[(ANCHOR, o)].reset_index().sort_values("h")
        f = g["forecast"].to_numpy().copy()
        if len(past) >= min_past:
            Ep = E[eo.isin(past)]
            hp = Ep.index.get_level_values("h")
            for lo, hi in buckets:
                best = Ep[(hp >= lo) & (hp <= hi)].mean().idxmin()
                sel = (g["h"] >= lo).to_numpy() & (g["h"] <= hi).to_numpy()
                f[sel] = by.loc[(best, o)].sort_values("h")["forecast"].to_numpy()[sel]
                hist.append({"origin": o, "h_from": lo, "h_to": hi, "model": best})
        out.append(g.assign(model=name, origin=o, forecast=f))
    rec = pd.concat(out, ignore_index=True)[records.columns]
    return rec, pd.DataFrame(hist)


class HorizonSwitch(Forecaster):
    """Боевой переключатель: на корзину горизонтов — модель из файла (его пишет `run.py backtest`)."""

    def __init__(self, choice_path: str | Path, builder: Callable[[str], Forecaster]):
        p = Path(choice_path)
        if not p.exists():
            raise FileNotFoundError(f"Нет {p} — сначала `python run.py backtest` с моделью switch в списке")
        self.choice = pd.read_csv(p)
        self._builder = builder
        self._models: dict[str, Forecaster] = {}

    def predict(self, ctx: Context) -> np.ndarray:
        h = np.arange(1, ctx.horizon + 1)
        out = np.full(ctx.horizon, np.nan)
        for _, row in self.choice.iterrows():
            m = row["model"]
            if m not in ctx.cache:
                self._models.setdefault(m, self._builder(m))
                ctx.cache[m] = self._models[m].predict(ctx)
            sel = (h >= row["h_from"]) & (h <= row["h_to"])
            out[sel] = np.asarray(ctx.cache[m], dtype=float)[sel]
        return out
