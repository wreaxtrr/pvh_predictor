"""Сканер опережающих рядов: какие из 154 рядов двигаются раньше цели.

corr(доходность цели в неделю t, доходность ряда в неделю t − k), k = 1..max_lag.
Считается только по истории до даты отсечки. Результат — кандидаты в драйверы для ML.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import log_level


def lead_lag_table(history: pd.DataFrame, target: str, max_lag: int = 12, min_overlap: int = 52) -> pd.DataFrame:
    # ffill с лимитом: склеиваем короткие пропуски, но не тянем закончившиеся ряды вечно
    r = history.apply(log_level).ffill(limit=5).diff()
    rt = r[target]
    rows = []
    for sid in r.columns:
        if sid == target:
            continue
        x = r[sid]
        corrs = {}
        for k in range(0, max_lag + 1):
            xs = x.shift(k)
            m = rt.notna() & xs.notna()
            if m.sum() >= min_overlap and xs[m].std() > 0:
                corrs[k] = float(np.corrcoef(rt[m], xs[m])[0, 1])
        if not corrs:
            continue
        lagged = {k: c for k, c in corrs.items() if k >= 1}
        best_k = max(lagged, key=lambda k: abs(lagged[k])) if lagged else None
        n = int((rt.notna() & x.notna()).sum())
        rows.append({
            "series_id": sid,
            "n_overlap": n,
            "corr_lag0": corrs.get(0, np.nan),
            "best_lag": best_k,
            "best_corr": lagged.get(best_k, np.nan) if best_k else np.nan,
            # грубая значимость: |corr| * sqrt(n) > ~2.5 — уже не похоже на шум
            "t_stat": abs(lagged.get(best_k, 0.0)) * np.sqrt(n) if best_k else np.nan,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("t_stat", ascending=False).reset_index(drop=True)
