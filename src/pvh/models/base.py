from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Context:
    """Всё, что модель знает на дату отсечки. history уже обрезана — будущего в ней нет."""

    history: pd.DataFrame
    target: str
    origin: pd.Timestamp
    horizon: int
    # Прогнозы уже посчитанных моделей на этой дате: ансамбль берёт их отсюда, а не пересчитывает.
    cache: dict = field(default_factory=dict)

    def y(self) -> pd.Series:
        """Целевой ряд от первого до последнего известного значения, внутренние пропуски интерполированы."""
        s = self.history[self.target]
        first, last = s.first_valid_index(), s.last_valid_index()
        if first is None:
            raise ValueError(f"Ряд {self.target} пуст на дату {self.origin.date()}")
        return s.loc[first:last].interpolate(limit_area="inside")

    def gap(self) -> int:
        """Сколько недель между последним известным значением цели и origin."""
        return int((self.origin - self.y().index[-1]).days // 7)


class Forecaster:
    name = "base"

    def predict(self, ctx: Context) -> np.ndarray:
        """Точечный прогноз цели на недели origin+1 … origin+horizon (в исходных единицах)."""
        raise NotImplementedError


class SeriesForecaster(Forecaster):
    """Модель только по целевому ряду. log=True — обучаемся и прогнозируем в логарифмах."""

    def __init__(self, log: bool = True):
        self.log = log

    def predict(self, ctx: Context) -> np.ndarray:
        y = ctx.y()
        gap = ctx.gap()
        steps = ctx.horizon + gap
        use_log = self.log and bool((y > 0).all())
        z = np.log(y) if use_log else y
        path = np.asarray(self._forecast(z, steps), dtype=float)[gap:]
        return np.exp(path) if use_log else path

    def _forecast(self, z: pd.Series, steps: int) -> np.ndarray:
        raise NotImplementedError
