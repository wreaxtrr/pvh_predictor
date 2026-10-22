"""Реестр моделей: имя из конфига → объект с методом predict(ctx).

Чтобы добавить модель: напишите класс с predict(ctx) -> np.ndarray (или _forecast для
SeriesForecaster) и добавьте строку в _FACTORIES.
"""
from __future__ import annotations

from ..config import resolve
from .base import Context, Forecaster, SeriesForecaster
from .ensemble import Ensemble
from .ml import DEFAULT_TRAIN_H, DirectML
from .stats import SES, Drift, Holt, Naive, SeasonalNaive, Theta


def _direct(kind):
    def make(cfg):
        m = cfg.get("models", {})
        return DirectML(kind, drivers=m.get("drivers", []), pool=m.get("pool", []),
                        train_horizons=m.get("ml_train_horizons") or DEFAULT_TRAIN_H)
    return make


def _futures(cfg):
    from ..external.futures import FuturesDrift

    return FuturesDrift(resolve(cfg["models"]["futures_curve"]))


def _ensemble(cfg):
    e = cfg["ensemble"]
    return Ensemble(e["members"], builder=lambda n: build_model(n, cfg), weights=e.get("weights"),
                    fade=e.get("fade"), how=e.get("how", "mean"))


_FACTORIES = {
    "naive": lambda cfg: Naive(),
    "drift": lambda cfg: Drift(),
    "snaive": lambda cfg: SeasonalNaive(),
    "ses": lambda cfg: SES(),
    "holt": lambda cfg: Holt(log=False),          # как бенчмарк оргов (в уровнях)
    "holt_log": lambda cfg: Holt(log=True),
    "holt_damped": lambda cfg: Holt(damped=True),
    "theta": lambda cfg: Theta(),
    "comb": lambda cfg: Ensemble(["naive", "holt_damped", "theta"], builder=lambda n: build_model(n, cfg), name="comb"),
    "ridge_direct": _direct("ridge"),
    "lgbm_direct": _direct("lgbm"),
    "futures_drift": _futures,
    "ensemble": _ensemble,
}

AVAILABLE = sorted(_FACTORIES)


def build_model(name: str, cfg: dict) -> Forecaster:
    if name not in _FACTORIES:
        raise KeyError(f"Нет модели '{name}'. Есть: {', '.join(AVAILABLE)}")
    model = _FACTORIES[name](cfg)
    model.name = name
    return model


__all__ = ["AVAILABLE", "Context", "Forecaster", "SeriesForecaster", "build_model"]
