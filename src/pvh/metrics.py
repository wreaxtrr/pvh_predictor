"""Метрики как в ТЗ: sMAPE по всему пути + отдельные горизонты, P&L стратегии."""
from __future__ import annotations

import numpy as np
import pandas as pd


def smape(actual, forecast) -> float:
    """sMAPE в процентах; пропуски в факте пропускаем."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    m = ~(np.isnan(a) | np.isnan(f))
    a, f = a[m], f[m]
    if a.size == 0:
        return float("nan")
    denom = np.abs(a) + np.abs(f)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(denom == 0, 0.0, 2.0 * np.abs(f - a) / denom)
    return float(100.0 * v.mean())


def smape_at(actual, forecast, horizons=(1, 4, 13)) -> dict[str, float]:
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    return {f"smape_h{h}": smape(a[h - 1 : h], f[h - 1 : h]) if h <= len(a) else float("nan") for h in horizons}


def pnl_report(positions, actual, last_value: float) -> dict[str, float]:
    """Недельная прибыль = позиция × (цена_t − цена_{t−1}); цена_0 — последняя известная.

    Цены анонимизированы, поэтому дополнительно считаем P&L в % от последней цены —
    так можно усреднять по разным датам отсечки.
    """
    a = pd.Series(np.asarray(actual, dtype=float)).ffill().to_numpy()
    prev = np.concatenate([[last_value], a[:-1]])
    diff = np.nan_to_num(a - prev)
    pos = np.asarray(positions, dtype=float)
    out = {
        "pnl": float(np.sum(pos * diff)),
        "pnl_buy_hold": float(np.sum(diff)),
        "pnl_oracle": float(np.sum(np.abs(diff))),
    }
    for k in list(out):
        out[f"{k}_pct"] = 100.0 * out[k] / last_value
    return out
