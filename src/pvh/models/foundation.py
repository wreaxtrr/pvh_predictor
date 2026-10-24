"""Chronos-2 (Amazon, 2025) — предобученная нейросеть для временных рядов, без дообучения (zero-shot).

Модель не обучается на наших данных: история цели и драйверов подаётся ей в контекст, связь между ними
она оценивает «на лету» на каждой отсечке. Прогноз — медиана (sMAPE близка к L1, а для L1 лучший точечный
прогноз — медиана), квантили сохраняются в quantiles_ для интервалов.

Зависимости тяжёлые (torch + веса ~0.5 ГБ), поэтому модель опциональная: requirements-nn.txt.
Без них build_model падает с ImportError, и бэктест пропускает модель с предупреждением.
Веса — Hugging Face amazon/chronos-2 (Apache-2.0), выпуск октября 2025: holdout 2026 года модель видеть не могла.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..data import actuals_after, history_until, horizon_weeks
from .base import Context, Forecaster

QUANTILES = (0.1, 0.5, 0.9)
MODEL_ID = "amazon/chronos-2"


@lru_cache(maxsize=2)
def _pipeline(model_id: str):
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained(model_id, device_map="cpu")


def _item(ctx: Context, covariates: list[str], log: bool) -> dict:
    """Вход модели на дату отсечки: цель и драйверы на тех же неделях, только прошлое."""
    y = ctx.y()
    hist = ctx.history.loc[y.index]
    item = {"target": (np.log(y) if log else y).to_numpy(dtype=float)}
    if covariates:
        item["past_covariates"] = {c: hist[c].ffill(limit=2).to_numpy(dtype=float) for c in covariates}
    return item


def _quantiles(items: list[dict], steps: int, model_id: str, context_length: int | None) -> np.ndarray:
    """Квантили QUANTILES: массив (ряд, шаг, квантиль)."""
    q, _ = _pipeline(model_id).predict_quantiles(items, prediction_length=steps, quantile_levels=list(QUANTILES),
                                                 context_length=context_length, batch_size=64)
    return np.stack([qi[0].numpy() for qi in q])


class Chronos2(Forecaster):
    def __init__(self, covariates=(), context_length: int | None = None, log: bool = False, model_id: str = MODEL_ID):
        """
        covariates     — ряды панели, которые модель видит в контексте вместе с целью (только прошлое);
        context_length — сколько последних недель видит модель (None — всю историю цели);
        log            — подавать цель в логарифмах.
        """
        import chronos  # noqa: F401 — проверяем зависимость при сборке модели, а не на каждой отсечке

        self.covariates, self.context_length, self.log, self.model_id = list(covariates), context_length, log, model_id

    def required_series(self) -> list[str]:
        return self.covariates

    def predict(self, ctx: Context) -> np.ndarray:
        gap = ctx.gap()
        q = _quantiles([_item(ctx, self.covariates, self.log)], ctx.horizon + gap, self.model_id, self.context_length)
        q = q[0, gap:]
        if self.log:
            q = np.exp(q)
        self.quantiles_ = {lvl: q[:, i] for i, lvl in enumerate(QUANTILES)}
        return self.quantiles_[0.5]


def backtest_records(model: Chronos2, panel: pd.DataFrame, target: str, origins, horizon: int,
                     name: str = "chronos2") -> pd.DataFrame:
    """То же, что run_backtest для одной модели, но все отсечки — одним батчем (в разы быстрее).

    Формат записей как у run_backtest, плюс квантили q10 и q90.
    """
    ctxs = [Context(history_until(panel, o), target, o, horizon) for o in origins]
    gaps = [c.gap() for c in ctxs]
    q = _quantiles([_item(c, model.covariates, model.log) for c in ctxs], horizon + max(gaps), model.model_id,
                   model.context_length)
    if model.log:
        q = np.exp(q)
    out = []
    for c, g, qi in zip(ctxs, gaps, q):
        qi = qi[g:g + horizon]
        out.append(pd.DataFrame({
            "model": name, "origin": c.origin, "h": np.arange(1, horizon + 1),
            "week_start": horizon_weeks(c.origin, horizon), "forecast": qi[:, 1],
            "actual": actuals_after(panel, target, c.origin, horizon), "last_value": float(c.y().iloc[-1]),
            "q10": qi[:, 0], "q90": qi[:, 2]}))
    return pd.concat(out, ignore_index=True)
