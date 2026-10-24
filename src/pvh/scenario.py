"""Сценарии «что если» для закупщика: как изменится прогноз Достыка, если на неделе отсечки Китай, нефть
или сырьё резко сдвинутся. Сценарий меняет только последнюю неделю истории (как будто рынок так закрылся),
после чего модель сдачи пересчитывает прогноз по тем же правилам — никаких ручных поправок к прогнозу.
"""
from __future__ import annotations

import pandas as pd

from .data import history_until
from .pipeline import make_forecast

# Какие колонки двигает каждый фактор (внешние — в долларах и юанях, ряды оргов — по группам конфига)
CHINA_EXTRA = ["x_spot_V_spot", "x_fut_V0_close", "x_fut_far_usd"]


def factor_columns(cfg: dict, panel: pd.DataFrame) -> dict:
    g = cfg["group_ids"]
    china = list(dict.fromkeys(g.get("china_external", []) + g.get("china", []) + CHINA_EXTRA))
    return {"china": [c for c in china if c in panel], "oil": [c for c in g.get("oil", []) if c in panel],
            "costs": [c for c in g.get("costs", []) if c in panel]}


def shocked_history(panel: pd.DataFrame, cfg: dict, shocks: dict) -> pd.DataFrame:
    hist = history_until(panel, cfg["origin"]).copy()
    cols = factor_columns(cfg, hist)
    for factor, pct in shocks.items():
        for c in cols[factor]:
            last = hist[c].last_valid_index()
            if last is not None:
                hist.loc[last, c] = hist.loc[last, c] * (1 + pct / 100.0)
    return hist


def scenario_table(panel: pd.DataFrame, cfg: dict, model: str, scenarios: dict, qtable=None, records=None) -> pd.DataFrame:
    """scenarios: {название: {"china": +10, "oil": -20, ...}} → прогноз на недели 1, 4, 8, 13 в % к последней цене."""
    rows = []
    for name, shocks in scenarios.items():
        hist = shocked_history(panel, cfg, shocks)
        df, last = make_forecast(hist, cfg, model, cfg["origin"], cfg["target"], qtable, records)
        f = df.set_index("horizon")["forecast"]
        rows.append({"сценарий": name, **{f"неделя {h}, %": 100 * (f[h] / last - 1) for h in (1, 4, 8, 13)},
                     "позиция (неделя 1)": int(df["position"].iloc[0])})
    return pd.DataFrame(rows)


DEFAULT_SCENARIOS = {
    "базовый (без изменений)": {},
    "Китай +5% за неделю": {"china": 5}, "Китай +10% за неделю": {"china": 10},
    "Китай −5% за неделю": {"china": -5}, "Китай −10% за неделю": {"china": -10},
    "нефть +20%": {"oil": 20}, "нефть −20%": {"oil": -20},
    "сырьё (нафта, этилен) +20%": {"costs": 20},
    "шок как в марте 2026: нефть +30%, сырьё +30%, Китай +5%": {"oil": 30, "costs": 30, "china": 5},
}


def default_scenarios(panel, cfg, model, qtable=None, records=None) -> pd.DataFrame:
    return scenario_table(panel, cfg, model, DEFAULT_SCENARIOS, qtable, records).round(2).set_index("сценарий")
