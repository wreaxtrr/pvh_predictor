"""Классические одномерные модели. На 52 неделях их очень трудно обыграть — это фундамент ансамбля."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .base import SeriesForecaster


class Naive(SeriesForecaster):
    name = "naive"

    def _forecast(self, z: pd.Series, steps: int) -> np.ndarray:
        return np.repeat(z.iloc[-1], steps)


class Drift(SeriesForecaster):
    """Линия от первой до последней точки истории (бенчмарк оргов «drift»)."""

    name = "drift"

    def _forecast(self, z: pd.Series, steps: int) -> np.ndarray:
        slope = (z.iloc[-1] - z.iloc[0]) / max(len(z) - 1, 1)
        return z.iloc[-1] + slope * np.arange(1, steps + 1)


class SeasonalNaive(SeriesForecaster):
    """Сезонное случайное блуждание: последнее значение + изменение за те же недели год назад."""

    name = "snaive"

    def __init__(self, period: int = 52, log: bool = True):
        super().__init__(log)
        self.period = period

    def _forecast(self, z: pd.Series, steps: int) -> np.ndarray:
        v = z.to_numpy()
        n, p = len(v), self.period
        if n < p + 1:
            return np.repeat(v[-1], steps)
        base = v[n - 1 - p]
        k = (np.arange(steps) % p) + 1
        return v[-1] + (v[n - 1 - p + k] - base)


def _fit_quiet(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit()


class SES(SeriesForecaster):
    name = "ses"

    def _forecast(self, z: pd.Series, steps: int) -> np.ndarray:
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

        return _fit_quiet(SimpleExpSmoothing(z.to_numpy(), initialization_method="estimated")).forecast(steps)


class Holt(SeriesForecaster):
    """Holt с линейным трендом; damped=True — тренд затухает (устойчивее на длинном горизонте)."""

    name = "holt"

    def __init__(self, damped: bool = False, log: bool = True):
        super().__init__(log)
        self.damped = damped

    def _forecast(self, z: pd.Series, steps: int) -> np.ndarray:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        m = ExponentialSmoothing(
            z.to_numpy(), trend="add", damped_trend=self.damped, initialization_method="estimated"
        )
        return _fit_quiet(m).forecast(steps)


class Theta(SeriesForecaster):
    name = "theta"

    def _forecast(self, z: pd.Series, steps: int) -> np.ndarray:
        from statsmodels.tsa.forecasting.theta import ThetaModel

        m = ThetaModel(z.to_numpy(), period=52, deseasonalize=False)
        return np.asarray(_fit_quiet(m).forecast(steps))
