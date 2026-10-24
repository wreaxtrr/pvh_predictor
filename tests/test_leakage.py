"""Главные тесты проекта: будущее не должно влиять на прогноз. Утечка = дисквалификация."""
import numpy as np
import pandas as pd
import pytest

from pvh.backtest import run_backtest
from pvh.data import history_until, weekly_panel

ORIGIN = pd.Timestamp("2024-03-04")
FAST_MODELS = ["naive", "drift", "snaive", "ses", "holt", "holt_damped", "theta", "comb", "ridge_direct", "lgbm_direct"]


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


NEW_MODELS = ["ar_x", "arima", "mean_revert", "post_shock", "catch_up_china", "cost_spread", "ind_mom4", "ind_mom13",
              "ind_ma_cross", "ind_macd", "ind_rsi", "ind_bollinger", "ind_breakout", "ta_trend", "ta_levels",
              "lgbm_pool", "catch_up_asym", "pressure", "analogs", "cost_shock", "catch_up_china_big", "catch_up_china_oil_big", "big_gaps", "catch_up_smooth", "pressure_plus", "band_tar", "horizon_blend", "week1_strong"]


@pytest.mark.parametrize("model", NEW_MODELS)
def test_future_does_not_change_new_models(panel, cfg, model):
    """То же для моделей из реестра: драйверы и пул задаём рядами синтетики."""
    cfg["group_ids"] = {"china": ["S010"], "costs": ["S001", "S007"], "arx": ["S010", "S001"],
                        "china_external": ["S010"], "oil": ["S001"]}
    cfg["models"]["pool"] = ["S010", "S030"]
    rng = np.random.default_rng(1)
    spoiled = panel.copy()
    future = spoiled.index > ORIGIN
    spoiled.loc[future] = spoiled.loc[future] * rng.uniform(0.5, 2.0, size=spoiled.loc[future].shape)
    a = run_backtest(panel, "S019", [model], cfg, [ORIGIN], 13, verbose=False, n_jobs=1)
    b = run_backtest(spoiled, "S019", [model], cfg, [ORIGIN], 13, verbose=False, n_jobs=1)
    np.testing.assert_allclose(a["forecast"], b["forecast"])
    assert np.isfinite(a["forecast"]).all()


def test_stack_weights_use_only_finished_paths():
    """Веса ансамбля на дате o не зависят от прогнозов, чей путь ещё не закончился к o."""
    from pvh.stack import _errors, weights_as_of

    rng = np.random.default_rng(0)
    origins = pd.date_range("2020-01-06", periods=80, freq="2W-MON")
    rows = []
    for o in origins:
        for m in ("a", "b", "c"):
            for h in range(1, 14):
                rows.append({"model": m, "origin": o, "h": h, "forecast": 1 + rng.normal(0, 0.05), "actual": 1.0})
    rec = pd.DataFrame(rows)
    as_of = origins[60]
    w1 = weights_as_of(_errors(rec), ["a", "b", "c"], as_of, 13, method="inv")
    late = rec["origin"] + pd.Timedelta(weeks=13) > as_of
    rec.loc[late & (rec["model"] == "a"), "forecast"] = 100.0      # «будущее» модели a ужасно
    w2 = weights_as_of(_errors(rec), ["a", "b", "c"], as_of, 13, method="inv")
    pd.testing.assert_frame_equal(w1, w2)


def test_external_cut_by_data_cutoff(tmp_path, cfg):
    """Внешние файлы с датами позже отсечки не попадают в панель."""
    from pvh.pipeline import add_external

    ext = pd.DataFrame({"date": pd.to_datetime(["2024-02-26", "2024-03-08", "2024-03-15"]),
                        "series": "fut_X_close", "value": [1.0, 2.0, 999.0]})
    ext.to_csv(tmp_path / "x.csv", index=False)
    cfg["external"] = {"dir": str(tmp_path)}
    cfg["origin"] = pd.Timestamp("2024-03-04")          # отсечка = конец недели 2024-03-10
    idx = pd.date_range("2024-02-19", periods=6, freq="W-MON")
    panel = add_external(pd.DataFrame({"S": 1.0}, index=idx), cfg)
    assert panel["x_fut_X_close"].max() == 2.0


def test_regimes_use_only_past(panel):
    """Режим рынка на дату o не зависит от данных после o."""
    from pvh.stack import origin_regimes

    origins = list(pd.date_range("2021-01-04", ORIGIN, freq="8W-MON"))
    spoiled = panel.copy()
    spoiled.loc[spoiled.index > ORIGIN] *= 3.0
    a = origin_regimes(panel, "S019", origins)
    b = origin_regimes(spoiled, "S019", origins)
    pd.testing.assert_series_equal(a, b)
