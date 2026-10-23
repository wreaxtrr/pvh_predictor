"""Ещё два взгляда на ступенчатую цену — без регрессии на признаки.

GapAR: разрыв Достык − Китай (в логах) затухает к своему среднему как AR(1):
  gap[t+h] = μ + φ^h (gap[t] − μ); Китай дальше стоит; Достык = Китай + разрыв.
  μ и φ оцениваются по последним window неделям — две цифры, переобучаться нечему.
StepRate: «прерывистый спрос» для шагов цены (идея метода Кростона): частота и средний размер шагов
  вверх и вниз за последние window недель → ожидаемое изменение за неделю, тренд затухает (damp).
"""
from __future__ import annotations

import numpy as np

from .base import Context, Forecaster
from .direct import log_price


class GapAR(Forecaster):
    name = "gap_ar"

    def __init__(self, leaders, window: int = 104):
        self.leaders = list(leaders)
        self.window = window

    def predict(self, ctx: Context) -> np.ndarray:
        import pandas as pd

        y = ctx.y()
        last = float(y.iloc[-1])
        cols = [c for c in self.leaders if c in ctx.history.columns]
        if not cols:
            return np.repeat(last, ctx.horizon)
        c = pd.concat([log_price(ctx.history, x) for x in cols], axis=1).mean(axis=1, skipna=False)
        d = log_price(ctx.history, ctx.target)
        gap = (d - c).loc[: y.index[-1]].dropna().iloc[-self.window:]
        if len(gap) < 52:
            return np.repeat(last, ctx.horizon)
        mu = gap.mean()
        x0, x1 = (gap.iloc[:-1] - mu).to_numpy(), (gap.iloc[1:] - mu).to_numpy()
        phi = float(np.clip((x0 @ x1) / (x0 @ x0), 0.0, 0.995)) if (x0 @ x0) > 0 else 0.0
        H = ctx.horizon + ctx.gap()
        h = np.arange(1, H + 1)
        g_path = mu + phi ** h * (gap.iloc[-1] - mu)
        # Привязка к последней цене: меняется только разрыв (Китай стоит)
        path = np.log(last) + (g_path - gap.iloc[-1])
        return np.exp(path)[ctx.gap():]


class StepRate(Forecaster):
    name = "step_rate"

    def __init__(self, window: int = 26, damp: float = 0.9):
        self.window = window
        self.damp = damp

    def predict(self, ctx: Context) -> np.ndarray:
        y = ctx.y()
        last = float(y.iloc[-1])
        r = np.log(y).diff().dropna().iloc[-self.window:]
        if len(r) < 8:
            return np.repeat(last, ctx.horizon)
        up, dn = r[r > 1e-3], r[r < -1e-3]
        mu = (len(up) / len(r)) * (up.mean() if len(up) else 0.0) + (len(dn) / len(r)) * (dn.mean() if len(dn) else 0.0)
        H = ctx.horizon + ctx.gap()
        path = np.log(last) + mu * np.cumsum(self.damp ** np.arange(1, H + 1))
        return np.exp(path)[ctx.gap():]
