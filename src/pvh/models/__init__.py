"""Реестр моделей: имя из конфига → объект с методом predict(ctx).

Чтобы добавить модель: напишите класс с predict(ctx) -> np.ndarray (или _forecast для
SeriesForecaster, или функцию признаков для DirectLinear) и добавьте строку в _FACTORIES.
Группы рядов (china, costs, ...) задаются в config.yaml именами и разрешаются в series_id при загрузке.
"""
from __future__ import annotations

from ..config import resolve
from . import direct as D
from .base import Context, Forecaster, SeriesForecaster
from .direct import DirectLinear
from .drivers import DriverRidge
from .ensemble import Ensemble, HorizonBlend, HorizonBlendDyn
from .ml import DEFAULT_TRAIN_H, DirectML
from .stats import ARIMA, SES, Drift, Holt, Naive, SeasonalNaive, Theta


def _group(cfg, name) -> list[str]:
    ids = cfg.get("group_ids", {})
    return ids[name] if name in ids else cfg.get("groups", {}).get(name, [])


def _pool(cfg) -> list[str]:
    pool = cfg.get("models", {}).get("pool", [])
    return pool if isinstance(pool, list) else []


def _direct(kind, pool=False, external=False):
    def make(cfg):
        m = cfg.get("models", {})
        drivers = list(m.get("drivers", []))
        if external:
            drivers += _group(cfg, "external_drivers")
        return DirectML(kind, drivers=drivers, pool=_pool(cfg) if pool else [],
                        train_horizons=m.get("ml_train_horizons") or DEFAULT_TRAIN_H)
    return make


def _lin(features, pooled=True):
    """DirectLinear; pooled=True — учимся на цели и всех недельных рядах ПВХ."""
    def make(cfg):
        return DirectLinear(features(cfg), name="", pool=_pool(cfg) if pooled else [])
    return make


def _pressure(china_path="flat", group="china_external", point="mean"):
    def make(cfg):
        from .pressure import Pressure

        curve = resolve(cfg["models"]["futures_curve"])
        return Pressure(_group(cfg, group), china_path=china_path, curve_path=curve if curve.exists() else None,
                        point=point)
    return make


def _pressure_plus(cfg):
    """pressure + все находки лаборатории: крупные движения Китая и нефти, крупные разрывы с Китаем."""
    from .pressure import Pressure

    ext = _group(cfg, "china_external")
    extra = D.combine(D.f_big_moves(ext), D.f_big_moves(_group(cfg, "oil"), ks=(4,)), D.f_big_gap_levels(ext))
    return Pressure(ext, extra=extra)


def _band_tar(cfg):
    from .tar import BandTAR

    return BandTAR(_group(cfg, "china_external"))


def _week1(cfg):
    from .week1 import Week1Classifier, f_strong_signals

    return Week1Classifier(f_strong_signals(_group(cfg, "china_external")))


def _analogs(cfg):
    from .analogs import Analogs

    return Analogs(pool=_pool(cfg))


def _futures(cfg):
    from ..external.futures import FuturesDrift

    return FuturesDrift(resolve(cfg["models"]["futures_curve"]))


def _ensemble(cfg):
    e = cfg["ensemble"]
    return Ensemble(e["members"], builder=lambda n: build_model(n, cfg), weights=e.get("weights"),
                    fade=e.get("fade"), how=e.get("how", "mean"))


_FACTORIES = {
    # --- бейзлайны (бенчмарки оргов)
    "naive": lambda cfg: Naive(),
    "drift": lambda cfg: Drift(),
    "holt": lambda cfg: Holt(log=False),          # как бенчмарк оргов (в уровнях)
    "ar_x": _lin(lambda cfg: D.f_arx(_group(cfg, "arx")), pooled=False),
    # --- одномерные
    "snaive": lambda cfg: SeasonalNaive(),
    "ses": lambda cfg: SES(),
    "holt_log": lambda cfg: Holt(log=True),
    "holt_damped": lambda cfg: Holt(damped=True),
    "theta": lambda cfg: Theta(),
    "arima": lambda cfg: ARIMA(),
    "mean_revert": _lin(lambda cfg: D.f_mean_revert()),
    # --- драйверы и шоки
    "catch_up_china": _lin(lambda cfg: D.f_catch_up(_group(cfg, "china")), pooled=False),
    "cost_spread": _lin(lambda cfg: D.f_cost(_group(cfg, "costs")), pooled=False),
    "post_shock": _lin(lambda cfg: D.f_post_shock()),
    # --- индикаторы трейдинга (стандартные параметры)
    "ind_mom4": _lin(lambda cfg: D.f_momentum(4)),
    "ind_mom13": _lin(lambda cfg: D.f_momentum(13)),
    "ind_ma_cross": _lin(lambda cfg: D.f_ma_cross(4, 13)),
    "ind_macd": _lin(lambda cfg: D.f_macd(12, 26, 9)),
    "ind_rsi": _lin(lambda cfg: D.f_rsi(14)),
    "ind_bollinger": _lin(lambda cfg: D.f_bollinger(20, 2.0)),
    "ind_breakout": _lin(lambda cfg: D.f_breakout(20)),
    # --- тех. анализ
    "ta_trend": _lin(lambda cfg: D.f_trend(13)),
    "ta_levels": _lin(lambda cfg: D.f_support_resistance(52, 4), pooled=False),
    # --- ML
    "ridge_direct": _direct("ridge"),
    "lgbm_direct": _direct("lgbm"),
    "lgbm_pool": _direct("lgbm", pool=True),
    # --- внешние данные (колонки x_* появляются в панели, если есть файлы в data/external)
    "catch_up_spot": _lin(lambda cfg: D.f_catch_up(_group(cfg, "china_external")), pooled=False),
    "big_players": _lin(lambda cfg: D.combine(D.f_columns(_group(cfg, "positions")),
                                              D.f_columns(_group(cfg, "positions"), "chg4")), pooled=False),
    "lgbm_ext": _direct("lgbm", external=True),
    "news": _lin(lambda cfg: D.f_news(cfg.get("news_niches", [])), pooled=False),
    # --- структурные модели ступенчатой цены (цепочка «фьючерс → спот Китай → Достык»)
    "catch_up_asym": _lin(lambda cfg: D.f_catch_up_asym(_group(cfg, "china_external")), pooled=False),
    "pressure": _pressure("flat"),
    "pressure_fut": _pressure("futures"),
    "pressure_med": _pressure("flat", point="median"),
    "pressure_fut_med": _pressure("futures", point="median"),
    "analogs": _analogs,
    # --- найдено в лаборатории идей: важны только крупные движения (docs/IDEAS_LOG.md)
    "cost_shock": _lin(lambda cfg: D.f_big_moves(_group(cfg, "costs"), ks=(4,)), pooled=False),
    "catch_up_china_big": _lin(lambda cfg: D.combine(D.f_catch_up_asym(_group(cfg, "china_external")),
                                                     D.f_big_moves(_group(cfg, "china_external"))), pooled=False),
    "big_gaps": _lin(lambda cfg: D.f_big_gaps(_group(cfg, "china_external")), pooled=False),
    "catch_up_smooth": _lin(lambda cfg: D.f_smooth_catch_up(_group(cfg, "china_external")), pooled=False),
    "pressure_plus": _pressure_plus,
    "band_tar": _band_tar,
    "horizon_dyn": lambda cfg: HorizonBlendDyn("naive", ["big_gaps", "pressure_plus"], builder=lambda n: build_model(n, cfg)),
    "week1_strong": _week1,
    "horizon_blend": lambda cfg: HorizonBlend("week1_strong", ["big_gaps", "pressure_plus"], builder=lambda n: build_model(n, cfg)),
    "horizon_blend_naive": lambda cfg: HorizonBlend("naive", ["big_gaps", "pressure_plus"], builder=lambda n: build_model(n, cfg)),
    "blend_gaps_pressure": lambda cfg: Ensemble(["big_gaps", "pressure_plus"], builder=lambda n: build_model(n, cfg),
                                                name="blend_gaps_pressure"),
    "catch_up_china_oil_big": _lin(lambda cfg: D.combine(D.f_catch_up_asym(_group(cfg, "china_external")),
                                                         D.f_big_moves(_group(cfg, "china_external")),
                                                         D.f_big_moves(_group(cfg, "oil"), ks=(4,))), pooled=False),
    "futures_drift": _futures,
    # --- модели Кирилла (ветка kirill-dev): naive + ridge-поправка от доходностей главного контракта DCE за 1/2/4 недели
    "driver_ridge": lambda cfg: DriverRidge(drivers=["x_fut_V0_close"], ret_lags=(1, 2, 4), alpha=3.0),
    "drv_dce_a1": lambda cfg: DriverRidge(drivers=["x_fut_V0_close"], ret_lags=(1, 2, 4), alpha=1.0),
    # --- модель команды: неделя 1 — week1_strong, к 4-й неделе — среднее разрыва к Китаю и импульса DCE
    "team_blend": lambda cfg: HorizonBlend("week1_strong", ["catch_up_china_oil_big", "driver_ridge"],
                                           builder=lambda n: build_model(n, cfg), name="team_blend"),
    # --- комбинации
    "comb": lambda cfg: Ensemble(["naive", "holt_damped", "theta"], builder=lambda n: build_model(n, cfg), name="comb"),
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
