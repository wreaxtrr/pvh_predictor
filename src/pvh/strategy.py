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


def consensus_positions(forecasts: dict, last_value: float, min_agree: float = 0.7, deadband: float = 0.0) -> np.ndarray:
    """Позиция только там, где модели согласны: доля моделей, ждущих рост (падение) к неделе t
    относительно последней цены, ≥ min_agree — иначе 0 («модели спорят — вне рынка»)."""
    F = np.vstack([np.asarray(f, dtype=float) for f in forecasts.values()])
    chg = F / last_value - 1.0
    up = (chg > deadband).mean(axis=0)
    dn = (chg < -deadband).mean(axis=0)
    return np.where(up >= min_agree, 1, np.where(dn >= min_agree, -1, 0)).astype(int)


def max_drawdown(positions, actual, last_value: float) -> float:
    """Максимальная просадка накопленного P&L (в % от последней цены): насколько P&L падал от пика."""
    a = np.asarray(actual, dtype=float)
    prev = np.concatenate([[last_value], a[:-1]])
    pnl = np.cumsum(np.asarray(positions, dtype=float) * np.nan_to_num(a - prev))
    peak = np.maximum.accumulate(np.concatenate([[0.0], pnl]))[1:]
    return float(100.0 * np.max(peak - pnl) / last_value) if len(pnl) else 0.0


def rubric_points(pnl: float, dd: float, bh_pnl: float, bh_dd: float) -> float:
    """Баллы рубрики жюри (середины диапазонов): 2.5 — хуже buy&hold или в минус; 7.5 — лучше buy&hold,
    но просадка не ниже; 12.5 — лучше и по P&L, и по просадке."""
    if pnl <= bh_pnl or pnl <= 0:
        return 2.5
    return 12.5 if dd < bh_dd else 7.5
