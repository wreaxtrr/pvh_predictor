"""Naive + сжатая поправка от драйверов (модель Кирилла, перенесена из ветки kirill-dev без изменений).

Прогноз = последняя цена × exp(Σ β_h · x_t), где x_t — что произошло с драйверами к неделе t
(лог-доходности за 1/2/4 недели, по желанию — уровни вроде наклона фьючерсной кривой).
Своя ridge-регрессия на каждый горизонт h = 1..H, без свободного члена: без сигнала прогноз = naive.

Почему так, а не LightGBM на десятках признаков: цель «залипает» (около половины недель без изменений),
данных ~500 недель, поэтому выигрывает модель с парой сильных признаков и сильным сжатием к naive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Context, Forecaster


class DriverRidge(Forecaster):
    def __init__(self, drivers=(), ret_lags=(1, 2, 4), levels=(), relative: bool = False, alpha: float = 1.0,
                 halflife: float | None = None, min_rows: int = 52):
        """
        drivers  — ряды, чьи лог-доходности за ret_lags недель берём признаками;
        levels   — ряды, которые берём как есть (уже относительные: наклон кривой и т.п.);
        relative — доходность драйвера минус доходность цели за то же окно («движение, которое цель ещё не догнала»);
        alpha    — сила сжатия к naive (в долях от числа наблюдений, признаки стандартизованы);
        halflife — вес наблюдений падает вдвое каждые halflife недель в прошлое (None — все равны).
        """
        self.drivers, self.ret_lags, self.levels = list(drivers), list(ret_lags), list(levels)
        self.relative, self.alpha, self.halflife, self.min_rows = relative, alpha, halflife, min_rows

    def required_series(self) -> list[str]:
        return self.drivers + self.levels

    def features(self, hist: pd.DataFrame, ly: pd.Series) -> pd.DataFrame:
        cols = {}
        for d in self.drivers:
            ld = np.log(hist[d].where(hist[d] > 0)).ffill(limit=2)
            for k in self.ret_lags:
                r = ld - ld.shift(k)
                cols[f"{d}_r{k}"] = r - (ly - ly.shift(k)) if self.relative else r
        for s in self.levels:
            cols[s] = hist[s].ffill(limit=2)
        return pd.DataFrame(cols, index=hist.index)

    def predict(self, ctx: Context) -> np.ndarray:
        missing = [s for s in self.required_series() if s not in ctx.history.columns]
        if missing:
            raise KeyError(f"нет рядов {missing} в панели (не скачаны внешние данные?)")
        y = ctx.y()
        ly = np.log(y)
        F = self.features(ctx.history.loc[y.index], ly)
        gap, t_last = ctx.gap(), y.index[-1]
        x0 = np.nan_to_num(F.loc[t_last].to_numpy(dtype=float))   # нет свежего значения драйвера = нет сигнала
        X_all = np.nan_to_num(F.to_numpy(dtype=float))              # драйвер ещё не существовал = нет сигнала

        out, coefs = [], {}
        for h in range(1, ctx.horizon + gap + 1):
            target = (ly.shift(-h) - ly).to_numpy()
            ok = np.isfinite(target) & (np.abs(X_all).sum(axis=1) > 0)
            if ok.sum() < self.min_rows:
                out.append(0.0)
                continue
            X, b = X_all[ok], target[ok]
            sd = X.std(axis=0)
            sd[sd == 0] = 1.0
            Xs = X / sd
            w = np.ones(len(b)) if not self.halflife else 0.5 ** ((len(b) - 1 - np.arange(len(b))) / self.halflife)
            A = Xs.T @ (Xs * w[:, None]) + self.alpha * w.sum() * np.eye(X.shape[1])
            beta = np.linalg.solve(A, Xs.T @ (w * b))
            out.append(float((x0 / sd) @ beta))
            coefs[h - gap] = beta / sd
        # для интерпретации: лог-изменение цели через h недель на единицу признака (последняя подгонка)
        self.coef_ = pd.DataFrame(coefs, index=F.columns).T.rename_axis("h")
        self.x_last_ = pd.Series(x0, index=F.columns)
        return np.exp(ly.iloc[-1] + np.array(out))[gap:]
