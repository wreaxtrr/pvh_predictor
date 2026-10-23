from __future__ import annotations

from typing import Callable

import numpy as np

from .base import Context, Forecaster


class Ensemble(Forecaster):
    """Взвешенное среднее прогнозов в логарифмах (или медиана).

    fade = {член: N} — вес члена падает вдвое каждые N недель горизонта. Так ML-поправка
    работает на коротких горизонтах, а на длинных остаются устойчивые статистические модели.
    """

    def __init__(self, members, builder: Callable[[str], Forecaster], weights=None, fade=None, how: str = "mean",
                 name: str = "ensemble"):
        self.members = list(members)
        self.weights = list(weights) if weights is not None else [1.0] * len(self.members)
        if len(self.weights) != len(self.members):
            raise ValueError("ensemble.weights должен быть той же длины, что members")
        self.fade = dict(fade or {})
        self.how = how
        self.name = name
        self._builder = builder
        self._models: dict[str, Forecaster] = {}

    def _member_forecast(self, m: str, ctx: Context) -> np.ndarray:
        if m not in ctx.cache:
            if m not in self._models:
                self._models[m] = self._builder(m)
            ctx.cache[m] = self._models[m].predict(ctx)
        return np.asarray(ctx.cache[m], dtype=float)

    def predict(self, ctx: Context) -> np.ndarray:
        h = np.arange(1, ctx.horizon + 1)
        logs, ws = [], []
        for m, w in zip(self.members, self.weights):
            f = self._member_forecast(m, ctx)
            if not np.all(np.isfinite(f)) or np.any(f <= 0):
                continue  # сломанный член (например, Holt в уровнях ушёл в минус) не портит ансамбль
            hl = self.fade.get(m)
            ws.append(w * 0.5 ** (h / hl) if hl else np.full(len(h), float(w)))
            logs.append(np.log(f))
        if not logs:
            raise RuntimeError(f"{self.name}: ни один член ансамбля не дал валидный прогноз")
        L, W = np.vstack(logs), np.vstack(ws)
        if self.how == "median":
            return np.exp(np.median(L, axis=0))
        return np.exp((L * W).sum(axis=0) / W.sum(axis=0))


class HorizonBlend(Forecaster):
    """Разные модели на разных неделях: на 1-й неделе — опорная модель (naive: цена чаще всего стоит),
    к неделе ramp_weeks + 1 вес плавно переходит к смеси основных моделей (геометрическое среднее)."""

    def __init__(self, anchor: str, members, builder: Callable[[str], Forecaster], ramp_weeks: int = 3,
                 name: str = "horizon_blend"):
        self.anchor = anchor
        self.members = list(members)
        self.ramp_weeks = ramp_weeks
        self.name = name
        self._builder = builder
        self._models: dict[str, Forecaster] = {}

    def _f(self, m: str, ctx: Context) -> np.ndarray:
        if m not in ctx.cache:
            if m not in self._models:
                self._models[m] = self._builder(m)
            ctx.cache[m] = self._models[m].predict(ctx)
        return np.asarray(ctx.cache[m], dtype=float)

    def predict(self, ctx: Context) -> np.ndarray:
        h = np.arange(1, ctx.horizon + 1)
        w = np.clip((h - 1) / self.ramp_weeks, 0.0, 1.0)          # вес основных моделей: 0 → 1
        core = np.exp(np.mean([np.log(self._f(m, ctx)) for m in self.members], axis=0))
        return np.exp((1 - w) * np.log(self._f(self.anchor, ctx)) + w * np.log(core))


class HorizonBlendDyn(HorizonBlend):
    """Как HorizonBlend, но вес основных моделей на неделе h — вероятность, что цена к этой неделе хоть раз
    шагнёт (по модели шагов prob_model): 1 − Π(1 − p_k). Сильное давление — модели включаются раньше."""

    def __init__(self, anchor, members, builder, prob_model: str = "pressure_plus", name: str = "horizon_dyn"):
        super().__init__(anchor, members, builder, name=name)
        self.prob_model = prob_model

    def predict(self, ctx: Context) -> np.ndarray:
        core = np.exp(np.mean([np.log(self._f(m, ctx)) for m in self.members], axis=0))
        anchor = self._f(self.anchor, ctx)
        m = self._models.get(self.prob_model)
        p = getattr(m, "last_pchange", None) if m is not None else None
        if p is None or len(p) != ctx.horizon:
            return super().predict(ctx)
        w = 1 - np.cumprod(1 - np.clip(p, 0, 1))
        return np.exp((1 - w) * np.log(anchor) + w * np.log(core))
