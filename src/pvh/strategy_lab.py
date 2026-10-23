"""Лаборатория стратегий: правила «информация на дату отсечки → позиции {−1, 0, +1} на 13 недель».

Оценка — баллы рубрики жюри на каждой дате бэктеста (strategy.rubric_points), P&L и просадка.
Стратегия «работает», если больше ожидаемых баллов И не меньше P&L, чем у текущей стратегии,
на обоих периодах (2017–2023 и 2024–2026). Плацебо-стратегии должны провалиться.
Надёжность разницы — блочный бутстреп по датам отсечки (блоки по 7 дат ≈ 13 недель).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .metrics import pnl_report
from .strategy import max_drawdown, positions_from_forecast, rubric_points

SPLIT = pd.Timestamp("2024-01-01")


@dataclass
class OriginInfo:
    origin: pd.Timestamp
    last: float
    actual: np.ndarray
    forecasts: dict          # модель -> прогноз на 13 недель
    state: pd.Series         # признаки на дату отсечки (только прошлое)


def score(pos: np.ndarray, info: OriginInfo) -> dict:
    a, last = info.actual, info.last
    bh = np.ones(len(a))
    pnl = pnl_report(pos, a, last)["pnl_pct"]
    dd = max_drawdown(pos, a, last)
    bh_pnl, bh_dd = pnl_report(bh, a, last)["pnl_pct"], max_drawdown(bh, a, last)
    return {"points": rubric_points(pnl, dd, bh_pnl, bh_dd), "pnl": pnl, "dd": dd}


def evaluate(strategies: dict[str, Callable[[OriginInfo], np.ndarray]], infos: list[OriginInfo]) -> pd.DataFrame:
    rows = []
    for info in infos:
        for name, fn in strategies.items():
            pos = np.clip(np.round(np.nan_to_num(np.asarray(fn(info), dtype=float))), -1, 1)
            rows.append({"strategy": name, "origin": info.origin, **score(pos, info),
                         "in_market": float(np.mean(pos != 0)), "short_share": float(np.mean(pos < 0))})
    return pd.DataFrame(rows)


def block_bootstrap_p(diff: pd.Series, block: int = 7, n: int = 2000, seed: int = 0) -> float:
    """Доля бутстреп-выборок, где средняя разница ≤ 0 (одностороннее p-value «улучшение случайно»)."""
    d = diff.dropna().to_numpy()
    if len(d) < 2 * block:
        return float("nan")
    rng = np.random.default_rng(seed)
    starts = np.arange(len(d) - block + 1)
    k = int(np.ceil(len(d) / block))
    means = np.array([np.concatenate([d[s:s + block] for s in rng.choice(starts, k)])[: len(d)].mean() for _ in range(n)])
    return float((means <= 0).mean())


def verdicts(ev: pd.DataFrame, base: str) -> pd.DataFrame:
    piv_pts = ev.pivot(index="origin", columns="strategy", values="points")
    piv_pnl = ev.pivot(index="origin", columns="strategy", values="pnl")
    dev = piv_pts.index < SPLIT
    rows = []
    for s in piv_pts.columns:
        dp, dl = piv_pts[s] - piv_pts[base], piv_pnl[s] - piv_pnl[base]
        r = {"стратегия": s,
             "баллы": piv_pts[s].mean(), "P&L, %": piv_pnl[s].mean(),
             "просадка, %": ev[ev.strategy == s]["dd"].mean(),
             "в рынке, %": 100 * ev[ev.strategy == s]["in_market"].mean(),
             "Δ баллы 2017–23": dp[dev].mean(), "Δ баллы 2024–26": dp[~dev].mean(),
             "Δ P&L 2017–23": dl[dev].mean(), "Δ P&L 2024–26": dl[~dev].mean(),
             "p (бутстреп)": block_bootstrap_p(dp) if s != base else np.nan}
        ok = (r["Δ баллы 2017–23"] > 0 and r["Δ баллы 2024–26"] > 0
              and r["Δ P&L 2017–23"] >= 0 and r["Δ P&L 2024–26"] >= 0)
        r["вердикт"] = "база" if s == base else ("работает" if ok else "нет")
        rows.append(r)
    return pd.DataFrame(rows).set_index("стратегия").sort_values("баллы", ascending=False).round(3)


# ---------------------------------------------------------------- строительные блоки стратегий

def step_of(model: str):
    return lambda i: positions_from_forecast(i.forecasts[model], i.last, 0.0, "step")


def level_of(model: str, deadband: float = 0.0):
    return lambda i: positions_from_forecast(i.forecasts[model], i.last, deadband, "level")


def const(v: int):
    return lambda i: np.full(len(i.actual), v)


def sign_state(col: str, flip: bool = False, default: int = 0):
    """Позиция на все недели = знак признака состояния (flip — наоборот)."""
    def f(i):
        v = i.state.get(col, np.nan)
        s = default if not np.isfinite(v) or v == 0 else int(np.sign(v))
        return np.full(len(i.actual), -s if flip else s)
    return f
