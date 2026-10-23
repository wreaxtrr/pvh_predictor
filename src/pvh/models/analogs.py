"""Исторические аналоги: «что было дальше в похожих ситуациях».

Состояние ряда на неделе t: изменения за 4 и 13 недель, отклонение от средней за год,
волатильность за 13 недель, отклонение от доударного уровня (см. direct.shock_state).
Ищем k ближайших состояний по всем недельным рядам ПВХ (цель + пул) среди недель, чей путь
на 13 недель вперёд уже известен к дате отсечки. Прогноз — медиана их будущих путей.

Чтобы один общий для всех рынков эпизод (например, бум 2021) не дал все k аналогов, берём
не больше одного аналога на окно ±diversity недель по дате.
Последние найденные аналоги лежат в self.last_neighbors — для графика «похожие случаи» на защите.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Context, Forecaster
from .direct import log_price, shock_state


def state_features(panel: pd.DataFrame, sid: str) -> pd.DataFrame:
    lp = log_price(panel, sid)
    r = lp.diff()
    st = shock_state(lp)
    return pd.DataFrame({
        "ret_4": lp - lp.shift(4),
        "ret_13": lp - lp.shift(13),
        "dev_52": lp - lp.rolling(52, min_periods=26).mean(),
        "vol_13": r.rolling(13, min_periods=8).std(),
        "shock_dev": st["shock_dev"],
    })


class Analogs(Forecaster):
    name = "analogs"

    def __init__(self, pool=(), k: int = 15, diversity: int = 6):
        self.pool = list(pool)
        self.k = k
        self.diversity = diversity
        self.last_neighbors: pd.DataFrame | None = None

    def predict(self, ctx: Context) -> np.ndarray:
        hist = ctx.history
        y = ctx.y()
        t_last = y.index[-1]
        H = ctx.horizon + ctx.gap()
        series = [ctx.target] + [s for s in self.pool if s in hist.columns and s != ctx.target]

        rows, paths = [], []
        x_now = None
        for sid in series:
            F = state_features(hist, sid)
            lp = np.log(hist[sid].where(hist[sid] > 0)).interpolate(limit_area="inside", limit=4)
            fut = np.column_stack([lp.shift(-h) - lp for h in range(1, H + 1)])
            ok = (F.index + pd.Timedelta(weeks=H) <= t_last) & F.notna().all(axis=1).to_numpy() \
                & np.isfinite(fut).all(axis=1)
            if sid == ctx.target:
                x_now = F.loc[[t_last]].to_numpy(dtype=float)[0]
            if ok.any():
                rows.append(F[ok].assign(sid=sid, date=F.index[ok]))
                paths.append(fut[ok])
        if x_now is None or not np.isfinite(x_now).all() or not rows:
            return np.repeat(float(y.iloc[-1]), ctx.horizon)
        cand = pd.concat(rows, ignore_index=True)
        P = np.vstack(paths)
        X = cand[["ret_4", "ret_13", "dev_52", "vol_13", "shock_dev"]].to_numpy(dtype=float)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        dist = np.sqrt((((X - x_now) / sd) ** 2).sum(axis=1))
        order = np.argsort(dist)

        picked, used_dates = [], []
        for j in order:
            dt = cand["date"].iat[j]
            if any(abs((dt - u).days) <= 7 * self.diversity for u in used_dates):
                continue
            picked.append(j)
            used_dates.append(dt)
            if len(picked) == self.k:
                break
        path = np.median(P[picked], axis=0)
        nb = cand.iloc[picked][["sid", "date"]].assign(distance=dist[picked], ret_13_after=P[picked, -1])
        self.last_neighbors = nb.reset_index(drop=True)
        return (float(y.iloc[-1]) * np.exp(path))[ctx.gap():]


class AnalogsFeat(Forecaster):
    """Аналоги по истории самой цели в пространстве заданных признаков (например, разрыв с Китаем и его движения)."""

    name = "analogs_feat"

    def __init__(self, features, k: int = 15, diversity: int = 6):
        self.features = features
        self.k = k
        self.diversity = diversity

    def predict(self, ctx: Context) -> np.ndarray:
        hist = ctx.history
        y = ctx.y()
        t_last = y.index[-1]
        H = ctx.horizon + ctx.gap()
        F = self.features(hist, ctx.target)
        lp = np.log(hist[ctx.target].where(hist[ctx.target] > 0)).interpolate(limit_area="inside", limit=4)
        fut = np.column_stack([lp.shift(-h) - lp for h in range(1, H + 1)])
        ok = (F.index + pd.Timedelta(weeks=H) <= t_last) & F.notna().all(axis=1).to_numpy() & np.isfinite(fut).all(axis=1)
        x_now = F.loc[[t_last]].to_numpy(dtype=float)[0]
        if ok.sum() < 3 * self.k or not np.isfinite(x_now).all():
            return np.repeat(float(y.iloc[-1]), ctx.horizon)
        X, P, dates = F[ok].to_numpy(dtype=float), fut[ok], F.index[ok]
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        dist = np.sqrt((((X - x_now) / sd) ** 2).sum(axis=1))
        picked, used = [], []
        for j in np.argsort(dist):
            if any(abs((dates[j] - u).days) <= 7 * self.diversity for u in used):
                continue
            picked.append(j)
            used.append(dates[j])
            if len(picked) == self.k:
                break
        return (float(y.iloc[-1]) * np.exp(np.median(P[picked], axis=0)))[ctx.gap():]
