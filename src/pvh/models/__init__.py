"""Реестр моделей: имя из конфига → объект с методом predict(ctx).

Чтобы добавить модель: напишите класс с predict(ctx) -> np.ndarray (или _forecast для
SeriesForecaster) и добавьте строку в _FACTORIES.
"""
from __future__ import annotations

from ..config import resolve
from .base import Context, Forecaster, SeriesForecaster
from .drivers import DriverRidge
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


def _driver(params: dict):
    def make(cfg):
        p = dict(params)
        return DriverRidge(drivers=p.pop("drivers", []), **p)
    return make


def _stack(cfg):
    from ..stacking import StackEnsemble

    st = cfg.get("stack", {})
    path = resolve(st.get("weights_file") or resolve(cfg["paths"]["outputs"]) / "stack_weights.csv")
    return StackEnsemble(path, builder=lambda n: build_model(n, cfg))


def _switch(cfg):
    from ..stacking import HorizonSwitch

    sw = cfg.get("switch", {})
    path = resolve(sw.get("choice_file") or resolve(cfg["paths"]["outputs"]) / "switch_choice.csv")
    return HorizonSwitch(path, builder=lambda n: build_model(n, cfg))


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
    "stack": _stack,
    "switch": _switch,
}

AVAILABLE = sorted([*_FACTORIES, "driver_ridge"])  # + варианты из models.driver_variants и models.chronos


def _driver_factories(cfg: dict) -> dict:
    """driver_ridge — из models.driver_model; варианты для сравнения — из models.driver_variants."""
    m = cfg.get("models", {})
    out = {"driver_ridge": _driver(m.get("driver_model") or {"drivers": m.get("drivers", [])})}
    out.update({name: _driver(p) for name, p in (m.get("driver_variants") or {}).items()})
    return out


def _chronos(params: dict):
    def make(cfg):
        from .foundation import Chronos2   # torch/chronos — опциональные (requirements-nn.txt)

        return Chronos2(**params)
    return make


def _chronos_factories(cfg: dict) -> dict:
    """Варианты Chronos-2 из models.chronos: имя → набор рядов в контексте."""
    return {name: _chronos(p or {}) for name, p in (cfg.get("models", {}).get("chronos") or {}).items()}


def build_model(name: str, cfg: dict) -> Forecaster:
    factories = {**_FACTORIES, **_driver_factories(cfg), **_chronos_factories(cfg)}
    if name not in factories:
        raise KeyError(f"Нет модели '{name}'. Есть: {', '.join(sorted(factories))}")
    model = factories[name](cfg)
    model.name = name
    return model


__all__ = ["AVAILABLE", "Context", "Forecaster", "SeriesForecaster", "build_model"]
