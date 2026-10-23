"""Сравнение правил стратегии на бэктесте — по баллам рубрики жюри (P&L и просадка против buy & hold).

Правила заданы заранее (не перебираются): шаговое и уровневое по прогнозу модели с порогами 0/1/2%,
и «консенсус» — позиция только там, где ≥70% кандидатов ансамбля согласны в направлении.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import pnl_report
from .strategy import consensus_positions, max_drawdown, positions_from_forecast, rubric_points

RULES = {
    "step": ("step", 0.0), "level": ("level", 0.0), "level_1%": ("level", 0.01), "level_2%": ("level", 0.02),
}


def evaluate(records: pd.DataFrame, models, members=None, min_agree: float = 0.7) -> pd.DataFrame:
    rows = []
    by = {k: g.sort_values("h") for k, g in records.groupby(["model", "origin"])}
    origins = sorted(records["origin"].unique())
    for o in origins:
        base = by.get(("naive", o))
        if base is None:
            continue
        a, last = base["actual"].to_numpy(), float(base["last_value"].iloc[0])
        if np.isnan(a).all():
            continue
        bh = np.ones(len(a))
        bh_pnl = pnl_report(bh, a, last)["pnl_pct"]
        bh_dd = max_drawdown(bh, a, last)
        cons = None
        if members:
            fc = {m: by[(m, o)]["forecast"].to_numpy() for m in members if (m, o) in by}
            if len(fc) == len(members) and all(np.isfinite(f).all() for f in fc.values()):
                cons = consensus_positions(fc, last, min_agree)
        for m in models:
            g = by.get((m, o))
            if g is None or not np.isfinite(g["forecast"]).all():
                continue
            f = g["forecast"].to_numpy()
            variants = {name: positions_from_forecast(f, last, db, mode) for name, (mode, db) in RULES.items()}
            if cons is not None:
                variants["consensus"] = cons
                # согласие моделей + направление выбранной модели
                lvl = positions_from_forecast(f, last, 0.0, "level")
                variants["level+consensus"] = np.where(lvl == cons, lvl, 0)
            for rule, pos in variants.items():
                pnl = pnl_report(pos, a, last)["pnl_pct"]
                dd = max_drawdown(pos, a, last)
                rows.append({"model": m, "rule": rule, "origin": o, "pnl_pct": pnl, "maxdd_pct": dd,
                             "bh_pnl_pct": bh_pnl, "bh_dd_pct": bh_dd, "points": rubric_points(pnl, dd, bh_pnl, bh_dd),
                             "in_market": float(np.mean(pos != 0))})
    return pd.DataFrame(rows)


def summarize(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev.groupby(["model", "rule"])
    out = pd.DataFrame({
        "баллы (ожид.)": g["points"].mean(),
        "доля 12.5": g["points"].apply(lambda p: (p == 12.5).mean()),
        "доля 2.5": g["points"].apply(lambda p: (p == 2.5).mean()),
        "P&L, %": g["pnl_pct"].mean(),
        "просадка, %": g["maxdd_pct"].mean(),
        "buy&hold P&L, %": g["bh_pnl_pct"].mean(),
        "в рынке, % недель": g["in_market"].mean() * 100,
    })
    return out.sort_values("баллы (ожид.)", ascending=False).round(2)
