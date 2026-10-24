"""Интервалы неопределённости.

Основной способ — эмпирические квантили лог-ошибок бэктеста на каждом горизонте
(честно отражают, как модель реально ошибалась). Запасной — случайное блуждание.
Адаптивный (forecast.interval_scale: china_vol) — те же квантили, но ошибки нормированы на волатильность
Китая за 13 недель на дату отсечки: в спокойном рынке интервал уже, в турбулентном — шире.
На истории (квантили только по прошлому) покрытие 80%-интервала в худший год — 46% против 37% без масштаба
при той же средней ширине (docs/IDEAS_LOG.md, «Интервалы прогноза»).
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd


def _cols(level: float) -> tuple[str, str]:
    p = int(round(level * 100))
    return f"lo_{p}", f"hi_{p}"


def residual_quantiles(records: pd.DataFrame, model: str, levels=(0.8, 0.95)) -> pd.DataFrame:
    """Таблица лог-квантилей ошибок: индекс h, колонки lo_80, hi_80, ..."""
    r = records[(records["model"] == model)].dropna(subset=["actual", "forecast"])
    r = r[(r["actual"] > 0) & (r["forecast"] > 0)]
    err = np.log(r["actual"] / r["forecast"])
    out = {}
    for lv in levels:
        lo, hi = _cols(lv)
        q = err.groupby(r["h"]).quantile([(1 - lv) / 2, (1 + lv) / 2]).unstack()
        # Ширина не должна сужаться с горизонтом — квантили по 30–40 датам шумные.
        out[lo] = q.iloc[:, 0].cummin()
        out[hi] = q.iloc[:, 1].cummax()
    return pd.DataFrame(out).rename_axis("h")


def random_walk_quantiles(y: pd.Series, horizon: int, levels=(0.8, 0.95), window: int = 104) -> pd.DataFrame:
    r = np.log(y[y > 0]).diff().dropna().iloc[-window:]
    sigma = float(r.std()) if len(r) > 2 else 0.02
    h = np.arange(1, horizon + 1)
    out = {}
    for lv in levels:
        lo, hi = _cols(lv)
        z = NormalDist().inv_cdf((1 + lv) / 2)
        out[lo] = -z * sigma * np.sqrt(h)
        out[hi] = z * sigma * np.sqrt(h)
    return pd.DataFrame(out, index=pd.Index(h, name="h"))


def apply_intervals(forecast, qtable: pd.DataFrame) -> pd.DataFrame:
    f = np.asarray(forecast, dtype=float)
    h = np.arange(1, len(f) + 1)
    q = qtable.reindex(h).ffill().fillna(0.0)
    return pd.DataFrame({c: f * np.exp(q[c].to_numpy()) for c in q.columns}, index=h)


def china_vol(panel: pd.DataFrame, leaders, window: int = 13) -> pd.Series:
    """Волатильность Китая: std недельных лог-изменений индекса лидеров за window недель (только прошлое)."""
    cols = [c for c in leaders if c in panel.columns]
    if not cols:
        return pd.Series(np.nan, index=panel.index)
    c = pd.concat([np.log(panel[x].where(panel[x] > 0)).ffill(limit=2) for x in cols], axis=1).mean(axis=1, skipna=False)
    return c.diff().rolling(window, min_periods=window // 2 + 1).std()


def scaled_quantiles(records: pd.DataFrame, model: str, scale: pd.Series, scale_now: float,
                     levels=(0.8, 0.95)) -> pd.DataFrame | None:
    """Квантили лог-ошибок, нормированных на волатильность на дату отсечки, × текущая волатильность."""
    r = records[(records["model"] == model)].dropna(subset=["actual", "forecast"])
    r = r[(r["actual"] > 0) & (r["forecast"] > 0)]
    s = scale.reindex(pd.to_datetime(r["origin"])).to_numpy()
    ok = np.isfinite(s) & (s > 0)
    if ok.sum() < 100 or not np.isfinite(scale_now) or scale_now <= 0:
        return None
    r = r[ok]
    z = np.log(r["actual"] / r["forecast"]).to_numpy() / s[ok]
    out = {}
    for lv in levels:
        lo, hi = _cols(lv)
        q = pd.Series(z).groupby(r["h"].to_numpy()).quantile([(1 - lv) / 2, (1 + lv) / 2]).unstack()
        out[lo] = (q.iloc[:, 0] * scale_now).cummin()
        out[hi] = (q.iloc[:, 1] * scale_now).cummax()
    return pd.DataFrame(out).rename_axis("h")
