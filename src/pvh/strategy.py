"""Прогноз → позиции {-1, 0, +1} на каждую неделю горизонта.

Стратегия сдаётся один раз вместе с прогнозом, поэтому позиции — функция только от прогноза
и того, что известно на дату отсечки.
"""
from __future__ import annotations

import numpy as np


def positions_from_forecast(forecast, last_value: float, deadband: float = 0.0, mode: str = "step") -> np.ndarray:
    f = np.asarray(forecast, dtype=float)
    if mode == "step":
        ref = np.concatenate([[last_value], f[:-1]])
    elif mode == "level":
        ref = np.full_like(f, last_value)
    else:
        raise ValueError(f"Неизвестный режим стратегии: {mode}")
    change = f / ref - 1.0
    pos = np.sign(change)
    pos[np.abs(change) <= deadband] = 0
    return pos.astype(int)
