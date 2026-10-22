"""Сценарии «что если» для дашборда: «нафта +20% — что будет с ПВХ?».

Простая и объяснимая схема: эластичность цели к драйверу по 13-недельным лог-доходностям,
шок вводится плавно за ramp_weeks недель.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import log_level


def driver_elasticity(history: pd.DataFrame, target: str, driver: str, window: int = 13, lag: int = 0) -> float:
    lt = log_level(history[target]).ffill()
    ld = log_level(history[driver]).ffill()
    rt = lt.diff(window)
    rd = ld.diff(window).shift(lag)
    m = rt.notna() & rd.notna()
    if m.sum() < 30 or rd[m].var() == 0:
        return 0.0
    return float(np.cov(rt[m], rd[m])[0, 1] / rd[m].var())


def apply_scenario(forecast, beta: float, shock: float, ramp_weeks: int = 8) -> np.ndarray:
    f = np.asarray(forecast, dtype=float)
    h = np.arange(1, len(f) + 1)
    ramp = np.minimum(1.0, h / max(ramp_weeks, 1))
    return f * np.exp(beta * np.log1p(shock) * ramp)
