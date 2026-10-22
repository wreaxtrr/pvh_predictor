"""Признаки для ML. Всё считается только по прошлому: сдвиги, скользящие окна, ffill.

Цены анонимизированы (у каждого ряда свой масштаб), поэтому только логарифмы:
лог-доходности и z-score лог-спредов от масштаба не зависят.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_LAGS = (1, 2, 4, 8, 13, 26, 52)
WEEKS_PER_YEAR = 52.1775


def log_level(s: pd.Series) -> pd.Series:
    return np.log(s.where(s > 0))


def make_features(panel: pd.DataFrame, sid: str, drivers=(), lags=DEFAULT_LAGS) -> pd.DataFrame:
    ly = log_level(panel[sid]).ffill()
    r1 = ly.diff()
    cols: dict[str, pd.Series] = {}
    for k in lags:
        cols[f"ret_{k}"] = ly - ly.shift(k)
    for w in (4, 13, 26):
        cols[f"vol_{w}"] = r1.rolling(w, min_periods=max(2, w // 2)).std()
    for w in (13, 26, 52):
        cols[f"dev_ma_{w}"] = ly - ly.rolling(w, min_periods=w // 2).mean()
    for d in drivers:
        ld = log_level(panel[d]).ffill()
        for k in (1, 4, 13):
            cols[f"{d}_ret_{k}"] = ld - ld.shift(k)
        spread = ly - ld
        mu = spread.rolling(52, min_periods=26).mean()
        sd = spread.rolling(52, min_periods=26).std()
        cols[f"{d}_spread_z"] = (spread - mu) / sd
    return pd.DataFrame(cols, index=panel.index)


def target_week_features(index, h: int) -> pd.DataFrame:
    """Сезонность недели, на которую делаем прогноз (t + h)."""
    idx = pd.DatetimeIndex(index)
    woy = (idx + pd.Timedelta(weeks=h)).isocalendar().week.to_numpy(dtype=float)
    ang = 2 * np.pi * woy / WEEKS_PER_YEAR
    return pd.DataFrame({"woy_sin": np.sin(ang), "woy_cos": np.cos(ang)}, index=idx)
