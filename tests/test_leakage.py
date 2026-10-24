"""Главные тесты проекта: будущее не должно влиять на прогноз. Утечка = дисквалификация."""
import numpy as np
import pandas as pd
import pytest

from pvh.backtest import run_backtest
from pvh.data import history_until, weekly_panel

ORIGIN = pd.Timestamp("2024-03-04")
FAST_MODELS = ["naive", "drift", "snaive", "ses", "holt", "holt_damped", "theta", "comb", "ridge_direct", "lgbm_direct",
               "driver_ridge"]


def test_panel_slice_equals_point_in_time_cut(long_df):
    """Срез панели по origin == панель, собранная только из данных по origin + 6 дней."""
    cutoff = ORIGIN + pd.Timedelta(days=6)
    full = weekly_panel(long_df).loc[:ORIGIN]
    pit = weekly_panel(long_df[long_df["date"] <= cutoff])
    pd.testing.assert_frame_equal(full, pit.reindex(index=full.index, columns=full.columns), check_freq=False)


def test_history_until_has_no_future(panel):
    assert history_until(panel, ORIGIN).index.max() == ORIGIN


@pytest.mark.parametrize("model", FAST_MODELS)
def test_future_does_not_change_forecast(panel, cfg, model):
    """Портим все данные после отсечки — прогнозы обязаны остаться теми же."""
    rng = np.random.default_rng(0)
    spoiled = panel.copy()
    future = spoiled.index > ORIGIN
    spoiled.loc[future] = spoiled.loc[future] * rng.uniform(0.5, 2.0, size=spoiled.loc[future].shape)

    a = run_backtest(panel, "S019", [model], cfg, [ORIGIN], 52, verbose=False)
    b = run_backtest(spoiled, "S019", [model], cfg, [ORIGIN], 52, verbose=False)
    np.testing.assert_allclose(a["forecast"], b["forecast"])
    assert np.isfinite(a["forecast"]).all()


def test_chronos_future_does_not_change_forecast(panel, cfg):
    """То же для Chronos-2 (опциональная модель: без torch/chronos тест пропускается)."""
    pytest.importorskip("chronos")
    cfg["models"]["chronos"] = {"chronos2": {"covariates": ["S010"]}}
    rng = np.random.default_rng(0)
    spoiled = panel.copy()
    future = spoiled.index > ORIGIN
    spoiled.loc[future] = spoiled.loc[future] * rng.uniform(0.5, 2.0, size=spoiled.loc[future].shape)

    a = run_backtest(panel, "S019", ["chronos2"], cfg, [ORIGIN], 52, verbose=False)
    b = run_backtest(spoiled, "S019", ["chronos2"], cfg, [ORIGIN], 52, verbose=False)
    np.testing.assert_allclose(a["forecast"], b["forecast"], rtol=1e-6)
    assert np.isfinite(a["forecast"]).all()
