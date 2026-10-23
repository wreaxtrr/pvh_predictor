"""Пороговые модели передачи цены (Band-TAR) и динамическая чувствительность к Китаю.

BandTAR — классика эконометрики ценовой передачи: пока отклонение разрыва «Достык − Китай» от нормы
(dev) внутри коридора ±τ (транзакционные издержки, логистика), Достык на Китай не реагирует;
за коридором возвращается к его границе со скоростью ρ. Плюс реакция на последнее движение Китая.
  Δd[t+1] = −ρ↑·(dev − τ)·1(dev > τ) − ρ↓·(dev + τ)·1(dev < −τ) + β·Δc[t]
τ выбирается по прошлому (сетка квантилей |dev|, минимум суммы квадратов), ρ и β — МНК.
asymmetric=False — одна скорость в обе стороны. Прогноз — рекурсия, Китай дальше стоит.

DynamicBeta — Достык реагирует на прошлонедельное движение Китая с коэффициентом β_t,
который медленно меняется (локальный уровень, фильтр Калмана); прогноз — реакция на последнее
движение Китая на 1-й неделе плюс затухающий возврат разрыва (как в BandTAR без коридора).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Context, Forecaster
from .direct import log_price


def _china(hist: pd.DataFrame, leaders) -> pd.Series:
    cols = [c for c in leaders if c in hist.columns]
    if not cols:
        return pd.Series(np.nan, index=hist.index)
    return pd.concat([log_price(hist, c) for c in cols], axis=1).mean(axis=1, skipna=False)


class BandTAR(Forecaster):
    name = "band_tar"

    def __init__(self, leaders, asymmetric: bool = True, window: int = 52, train_weeks: int = 312):
        self.leaders = list(leaders)
        self.asymmetric = asymmetric
        self.window = window
        self.train_weeks = train_weeks

    def _design(self, dev, dc, tau):
        up = np.where(dev > tau, dev - tau, 0.0)
        dn = np.where(dev < -tau, dev + tau, 0.0)
        cols = [up, dn] if self.asymmetric else [up + dn]
        return np.column_stack(cols + [dc])

    def predict(self, ctx: Context) -> np.ndarray:
        y = ctx.y()
        last = float(y.iloc[-1])
        d = log_price(ctx.history, ctx.target)
        c = _china(ctx.history, self.leaders)
        gap = d - c
        norm = gap.rolling(self.window, min_periods=self.window // 2).mean()
        df = pd.DataFrame({"dev": gap - norm, "dc": c.diff(), "nxt": d.shift(-1) - d}).loc[: y.index[-1]]
        tr = df.iloc[:-1].dropna().iloc[-self.train_weeks:]
        if len(tr) < 104 or not np.isfinite(df["dev"].iloc[-1]):
            return np.repeat(last, ctx.horizon)
        a = np.abs(tr["dev"].to_numpy())
        best = None
        for q in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8):
            tau = float(np.quantile(a, q)) if q > 0 else 0.0
            X = self._design(tr["dev"].to_numpy(), tr["dc"].to_numpy(), tau)
            coef, *_ = np.linalg.lstsq(X, tr["nxt"].to_numpy(), rcond=None)
            sse = float(((tr["nxt"].to_numpy() - X @ coef) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, tau, coef)
        _, tau, coef = best
        # скорость возврата не может быть «от разрыва» (знак) и больше полного закрытия за неделю
        k = 2 if self.asymmetric else 1
        coef[:k] = np.clip(coef[:k], -1.0, 0.0)
        dev = float(df["dev"].iloc[-1])
        dc = float(df["dc"].iloc[-1]) if np.isfinite(df["dc"].iloc[-1]) else 0.0
        H = ctx.horizon + ctx.gap()
        path, dlog = [], np.log(last)
        for h in range(H):
            step = float((self._design(np.array([dev]), np.array([dc]), tau) @ coef)[0])
            dlog += step
            dev += step            # Китай стоит, норма разрыва фиксирована — разрыв меняется на шаг Достыка
            dc = 0.0
            path.append(dlog)
        return np.exp(np.array(path))[ctx.gap():]


class DynamicBeta(Forecaster):
    name = "dynamic_beta"

    def __init__(self, leaders, q: float = 1e-3, window: int = 52):
        self.leaders = list(leaders)
        self.q = q                 # дисперсия шага β (насколько быстро меняется чувствительность)
        self.window = window

    def predict(self, ctx: Context) -> np.ndarray:
        y = ctx.y()
        last = float(y.iloc[-1])
        d = log_price(ctx.history, ctx.target)
        c = _china(ctx.history, self.leaders)
        df = pd.DataFrame({"x": c.diff(), "y": (d.shift(-1) - d)}).loc[: y.index[-1]].iloc[:-1].dropna()
        if len(df) < 104:
            return np.repeat(last, ctx.horizon)
        beta, P = 0.0, 1.0
        r = float(np.var(df["y"]))
        for x, yy in zip(df["x"].to_numpy(), df["y"].to_numpy()):
            P += self.q
            k = P * x / (x * x * P + r)
            beta += k * (yy - beta * x)
            P *= (1 - k * x)
        gap = d - c
        devs = (gap - gap.rolling(self.window, min_periods=self.window // 2).mean()).loc[: y.index[-1]]
        dev = float(devs.iloc[-1])
        # скорость возврата разрыва — МНК по прошлому: следующий шаг Достыка на текущее отклонение
        rv_df = pd.DataFrame({"dev": devs, "nxt": (d.shift(-1) - d).loc[: y.index[-1]]}).iloc[:-1].dropna()
        revert = float(np.clip(-(rv_df["dev"] @ rv_df["nxt"]) / (rv_df["dev"] @ rv_df["dev"]), 0.0, 1.0)) \
            if len(rv_df) > 52 else 0.0
        x_last = float(c.diff().loc[: y.index[-1]].iloc[-1])
        H = ctx.horizon + ctx.gap()
        steps = np.zeros(H)
        steps[0] = beta * (x_last if np.isfinite(x_last) else 0.0)
        dev_h = dev + steps[0]
        for h in range(H):
            rv = -revert * dev_h
            steps[h] += rv
            dev_h += rv
        return (last * np.exp(np.cumsum(steps)))[ctx.gap():]
