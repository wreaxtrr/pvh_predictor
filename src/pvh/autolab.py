"""Быстрый движок для массового перебора идей (сотни за ночь).

Признаки считаются один раз на всей истории до боевой отсечки, а не заново на каждой из 242 дат бэктеста.
Это корректно, только если функция признаков использует лишь прошлое, — поэтому каждая группа
проходит проверку причинности (causality_check): значения, посчитанные по усечённой истории, должны
совпасть со значениями по полной истории на всех неделях до даты усечения.

DirectEngine повторяет логику models/direct.DirectLinear (признак на t → изменение лог-цены через h недель,
обучение на строках t + h ≤ последней известной точке, без свободного члена) и умеет:
  loss="l2"  — Ridge (λ = shrink · n), как DirectLinear;
  loss="l1"  — медианная регрессия (IRLS): при абсолютной ошибке оптимален прогноз-медиана, поэтому модель
               сама остаётся на месте, когда не уверена, и сдвигается только при сильном сигнале.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame, str], pd.DataFrame]


def causality_check(fn: FeatureFn, panel: pd.DataFrame, target: str, cut_points, tol: float = 1e-9) -> bool:
    full = fn(panel, target)
    for o in cut_points:
        part = fn(panel.loc[:o], target)
        a = full.loc[:o].reindex(columns=part.columns)
        b = part
        both = a.notna() & b.notna()
        if (a.isna() != b.isna()).to_numpy().any():
            return False
        if both.to_numpy().any() and np.nanmax(np.abs((a - b).where(both).to_numpy())) > tol:
            return False
    return True


class DirectEngine:
    def __init__(self, panel: pd.DataFrame, target: str, origins, horizon: int = 13, max_gap: int = 3,
                 shrink: float = 0.05, winsor: float = 0.01, min_rows: int = 40, halflife: float | None = None):
        self.panel = panel
        self.target = target
        self.origins = pd.DatetimeIndex(origins)
        self.H = horizon
        self.shrink, self.winsor, self.min_rows, self.halflife = shrink, winsor, min_rows, halflife
        s = panel[target]
        ly = np.log(s.where(s > 0)).interpolate(limit_area="inside", limit=4)
        self.d = ly
        self.idx = panel.index
        self.Y = {h: (ly.shift(-h) - ly).to_numpy() for h in range(1, horizon + max_gap + 1)}
        # последняя известная точка цели на каждую дату отсечки
        lv = s.notna()
        self.t0 = []
        for o in self.origins:
            known = s.loc[:o]
            t0 = known.last_valid_index()
            self.t0.append(self.idx.get_loc(t0))
        self.t0 = np.array(self.t0)
        self.gap = np.array([int((o - self.idx[t]).days // 7) for o, t in zip(self.origins, self.t0)])
        self.d0 = self.d.to_numpy()[self.t0]

    def _solve(self, Z, Y, loss, sw=None):
        lam = self.shrink * len(Y)
        sw = np.ones(len(Y)) if sw is None else sw / sw.mean()
        Zs = Z * sw[:, None]
        beta = np.linalg.solve(Z.T @ Zs + lam * np.eye(Z.shape[1]), Zs.T @ Y)
        if loss == "l1":
            for _ in range(8):
                r = np.abs(Y - Z @ beta)
                w = sw / np.maximum(r, 1e-4)
                w = w / w.mean()
                Zw = Z * w[:, None]
                beta = np.linalg.solve(Z.T @ Zw + lam * np.eye(Z.shape[1]), Zw.T @ Y)
        return beta

    def run(self, X: pd.DataFrame, loss: str = "l2") -> np.ndarray:
        """Прогноз лог-изменений к последней известной цене: массив [дата отсечки, h=1..H]."""
        Xv = X.reindex(self.idx).to_numpy(dtype=float)
        ok_x = np.isfinite(Xv).all(axis=1)
        n = len(self.idx)
        tpos = np.arange(n)
        out = np.zeros((len(self.origins), self.H))
        if Xv.shape[1] == 0:
            return out
        for i, (t0, g) in enumerate(zip(self.t0, self.gap)):
            if not ok_x[t0]:
                continue
            x_now = Xv[t0]
            for k in range(1, self.H + 1):
                h = k + g
                Yh = self.Y[h]
                m = ok_x & np.isfinite(Yh) & (tpos + h <= t0)
                if m.sum() < self.min_rows:
                    continue
                Xm, Ym = Xv[m], Yh[m]
                if self.winsor:
                    lo, hi = np.quantile(Ym, [self.winsor, 1 - self.winsor])
                    Ym = np.clip(Ym, lo, hi)
                mu, sd = Xm.mean(axis=0), Xm.std(axis=0)
                sd[sd == 0] = 1.0
                sw = 0.5 ** ((t0 - tpos[m]) / self.halflife) if self.halflife else None
                beta = self._solve((Xm - mu) / sd, Ym, loss, sw)
                out[i, k - 1] = float(((x_now - mu) / sd) @ beta)
        return out

    def run_sklearn(self, X: pd.DataFrame, make_model, every: int = 1) -> np.ndarray:
        """То же, но любая модель с fit/predict (нелинейные). every > 1 — переобучать на каждой every-й дате
        (между ними — последняя обученная, она видит только прошлое своей даты)."""
        Xv = X.reindex(self.idx).to_numpy(dtype=float)
        ok_x = np.isfinite(Xv).all(axis=1)
        tpos = np.arange(len(self.idx))
        out = np.zeros((len(self.origins), self.H))
        models = {}
        for i, (t0, g) in enumerate(zip(self.t0, self.gap)):
            if not ok_x[t0]:
                continue
            refit = i % every == 0
            for k in range(1, self.H + 1):
                h = k + g
                if refit or (k, g) not in models:
                    Yh = self.Y[h]
                    m = ok_x & np.isfinite(Yh) & (tpos + h <= t0)
                    if m.sum() < self.min_rows:
                        continue
                    Ym = Yh[m]
                    if self.winsor:
                        lo, hi = np.quantile(Ym, [self.winsor, 1 - self.winsor])
                        Ym = np.clip(Ym, lo, hi)
                    sw = 0.5 ** ((t0 - tpos[m]) / self.halflife) if self.halflife else None
                    mdl = make_model()
                    try:
                        mdl.fit(Xv[m], Ym, sample_weight=sw) if sw is not None else mdl.fit(Xv[m], Ym)
                    except TypeError:
                        mdl.fit(Xv[m], Ym)
                    models[(k, g)] = mdl
                out[i, k - 1] = float(models[(k, g)].predict(Xv[t0][None])[0])
        return out

    def to_levels(self, changes: np.ndarray) -> np.ndarray:
        return np.exp(self.d0[:, None] + changes)


def smape_matrix(F: np.ndarray, A: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return 200 * np.abs(F - A) / (np.abs(F) + np.abs(A))


class Scorer:
    """Оценка прогнозов [дата отсечки, h] по протоколу: отдельно, вместо big_gaps в сдаче и третьим членом сдачи.

    Сдача собирается из записей бэктеста (неделя 1 — week1_strong, к 4-й — среднее членов) и сверяется с
    записанной сдачей. dev — даты отсечки до 2024 г. (отбор), conf — с 2024 г. (подтверждение).
    """

    def __init__(self, records: pd.DataFrame, sub_model: str = "horizon_blend", split: str = "2024-01-01",
                 regimes=None, ramp_weeks: int = 3):
        self.rec = records
        self.origins = pd.DatetimeIndex(sorted(records["origin"].unique()))
        self.A = self.mat("naive", "actual")
        self.SUB, self.W1 = self.mat(sub_model), self.mat("week1_strong")
        self.BG, self.PP = self.mat("big_gaps"), self.mat("pressure_plus")
        self.NAIVE = self.mat("naive")
        self.H = self.A.shape[1]
        self.W = np.clip(np.arange(self.H) / ramp_weeks, 0, 1)[None, :]
        assert np.nanmax(np.abs(self.blend([self.BG, self.PP]) - self.SUB)) < 1e-8, "сдача не собирается из записей"
        self.dev = self.origins < pd.Timestamp(split)
        self.E_sub, self.E_naive = smape_matrix(self.SUB, self.A), smape_matrix(self.NAIVE, self.A)
        self.s_sub, self.s_naive = np.nanmean(self.E_sub, axis=1), np.nanmean(self.E_naive, axis=1)
        self.reg = [] if regimes is None else [(self.origins >= a) & (self.origins <= b) for _, a, b in regimes]

    def mat(self, model, col="forecast"):
        r = self.rec[self.rec["model"] == model]
        return r.pivot(index="origin", columns="h", values=col).reindex(self.origins).to_numpy()

    def blend(self, members, anchor=None):
        anchor = self.W1 if anchor is None else anchor
        L = np.mean([np.log(np.clip(m, 1e-12, None)) for m in members], axis=0)
        return np.exp((1 - self.W) * np.log(anchor) + self.W * L)

    def _cmp(self, F, ref_s, prefix):
        E = smape_matrix(F, self.A)
        s = np.nanmean(E, axis=1)
        d = s - ref_s
        out = {f"{prefix}sMAPE": np.nanmean(s), f"{prefix}dev": np.nanmean(d[self.dev]), f"{prefix}conf": np.nanmean(d[~self.dev])}
        if self.reg:
            out[f"{prefix}худший режим"] = max(np.nanmean(d[m]) for m in self.reg)
        return out, E

    def score(self, F) -> dict:
        F = np.where(np.isfinite(F) & (F > 0), F, self.NAIVE)
        row, E = self._cmp(F, self.s_naive, "к naive: ")
        h1 = E[:, 0] - self.E_naive[:, 0]
        row.update({"h1": np.nanmean(E[:, 0]), "h1 к naive: dev": np.nanmean(h1[self.dev]),
                    "h1 к naive: conf": np.nanmean(h1[~self.dev])})
        row.update(self._cmp(F, self.s_sub, "отдельно к сдаче: ")[0])
        row.update(self._cmp(self.blend([F, self.PP]), self.s_sub, "вместо bg: ")[0])
        row.update(self._cmp(self.blend([self.BG, self.PP, F]), self.s_sub, "третьим: ")[0])
        return row


def findings(ledger: pd.DataFrame, variant: str, dev_quantile: float = 0.1) -> pd.DataFrame:
    """Кандидаты в находки: идея из лучших dev_quantile по dev, лучше сдачи на dev и на conf лучше ВСЕХ плацебо
    из тех же лучших. Это проверка на уровне одной идеи; сколько таких «находок» ждать от чистого везения —
    в attrs["ожидаемо случайных"] (≈ отобранных реальных / (отобранных плацебо + 1)). Окончательное решение —
    только после проверки устойчивости к гиперпараметрам (scripts/factory_verify.py)."""
    d, c = f"{variant}dev", f"{variant}conf"
    cut = ledger[d].quantile(dev_quantile)
    top = ledger[(ledger[d] <= cut) & (ledger[d] < 0)]
    plac = top[top["плацебо"]]
    thr = min(0.0, plac[c].min()) if len(plac) else 0.0
    out = top[(~top["плацебо"]) & (top[c] < thr)].copy()
    out.attrs["порог conf"] = thr
    out.attrs["плацебо в отборе"] = len(plac)
    out.attrs["реальных в отборе"] = int((~top["плацебо"]).sum())
    out.attrs["ожидаемо случайных"] = out.attrs["реальных в отборе"] / (len(plac) + 1)
    return out


class Week1Engine:
    """Быстрый аналог models/week1.Week1Classifier на готовых признаках (для перебора тысяч наборов).

    На каждой дате отсечки: строки t < t0 с известным шагом цены на следующей неделе, классы вверх/вниз/стоим,
    логистическая регрессия; сдвиг на медианный шаг последних 2 лет, только если сторона вероятнее порога.
    Возвращает уровень прогноза (одинаковый для всех h, как у Week1Classifier).
    """

    def __init__(self, panel: pd.DataFrame, target: str, origins, step: float = 1e-3, min_rows: int = 104,
                 size_window: int = 104):
        self.idx = panel.index
        s = panel[target]
        ly = np.log(s.where(s > 0)).interpolate(limit_area="inside", limit=4)
        self.nxt = (ly.shift(-1) - ly).to_numpy()
        self.d = ly.to_numpy()
        self.origins = pd.DatetimeIndex(origins)
        self.t0 = np.array([self.idx.get_loc(s.loc[:o].last_valid_index()) for o in self.origins])
        self.step, self.min_rows, self.size_window = step, min_rows, size_window

    def run(self, X: pd.DataFrame, C: float = 0.3, threshold: float = 0.5) -> np.ndarray:
        from sklearn.linear_model import LogisticRegression

        Xv = X.reindex(self.idx).to_numpy(dtype=float)
        ok_x = np.isfinite(Xv).all(axis=1)
        tpos = np.arange(len(self.idx))
        out = np.exp(self.d[self.t0])
        for i, t0 in enumerate(self.t0):
            if not ok_x[t0]:
                continue
            m = ok_x & np.isfinite(self.nxt) & (tpos < t0)
            if m.sum() < self.min_rows:
                continue
            r = self.nxt[m]
            cls = np.where(r > self.step, 1, np.where(r < -self.step, -1, 0))
            if len(np.unique(cls)) < 2:
                continue
            Z = Xv[m]
            mu, sd = Z.mean(axis=0), Z.std(axis=0)
            sd[sd == 0] = 1.0
            clf = LogisticRegression(C=C, max_iter=500).fit((Z - mu) / sd, cls)
            p = dict(zip(clf.classes_, clf.predict_proba(((Xv[t0] - mu) / sd)[None])[0]))
            recent = r[-self.size_window:]
            stepv = 0.0
            if p.get(1, 0.0) > threshold and (recent > self.step).any():
                stepv = np.median(recent[recent > self.step])
            elif p.get(-1, 0.0) > threshold and (recent < -self.step).any():
                stepv = np.median(recent[recent < -self.step])
            out[i] = np.exp(self.d[t0] + stepv)
        return out
