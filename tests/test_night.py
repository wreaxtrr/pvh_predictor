"""Признаки второй ночи и сигналы для закупщика не заглядывают в будущее."""
import numpy as np
import pandas as pd
import pytest

from pvh.alerts import compute_signals, episodes
from pvh.autolab import causality_check
from pvh.night_groups import batch2_groups

PRICES = ["T", "x_spot_V_usd", "x_fut_V0_usd", "oil", "naphtha", "x_fut_V0_close", "x_fut_SH0_close", "x_fut_J0_close",
          "x_fut_JM0_close", "x_fut_PP0_close", "x_fut_RB0_close", "x_fut_FG0_close", "x_fut_SA0_close", "x_frt_BDI",
          "x_frt_WCI", "x_w_VIXCLS", "x_w_DTWEXBGS", "x_w_DHHNGSP"]
LEVELS = ["x_wx_almaty_temp", "x_wx_alashankou_temp", "x_wx_urumqi_temp", "x_wx_almaty_precip", "x_wx_alashankou_precip",
          "x_wx_urumqi_precip", "x_w_DGS10", "x_w_T10Y2Y", "x_w_ONI"]
STEO = ["x_steo_brent_chg1m", "x_steo_brent_chg3m", "x_steo_brent_chg6m", "x_steo_brent_now"]
GROUPS = {"china_external": ["x_spot_V_usd", "x_fut_V0_usd"], "oil": ["oil"], "costs": ["naphtha"]}
CUTS = [pd.Timestamp("2019-06-03"), pd.Timestamp("2022-09-05"), pd.Timestamp("2025-02-03")]


@pytest.fixture(scope="module")
def ext_panel():
    idx = pd.date_range("2014-01-06", "2026-06-29", freq="W-MON")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx)))) for c in PRICES}, index=idx)
    for c in LEVELS:
        df[c] = rng.normal(0, 10, len(idx))
    monthly = idx.day.isin(range(8, 15))            # STEO: одна неделя в месяц (выпуск ~14-го)
    for c in STEO:
        df[c] = np.where(monthly, np.abs(rng.normal(0.1, 0.1, len(idx))) + 0.01, np.nan)
    return df


def test_batch2_groups_are_causal(ext_panel):
    cfg = {"group_ids": GROUPS}
    for name, fn in batch2_groups(cfg, "T").items():
        if name.startswith("placebo_noise"):
            continue
        X = fn(ext_panel, "T")
        assert X.shape[1] > 0, name
        assert causality_check(fn, ext_panel, "T", CUTS), name


def test_alert_signals_are_causal(ext_panel):
    def fn(panel, sid):
        s = compute_signals(panel, sid, GROUPS)
        s.columns = [f"{a}|{b}" for a, b in s.columns]
        return s
    assert causality_check(fn, ext_panel, "T", CUTS)


def test_episodes_keep_first_firing_only():
    d = pd.Series([0, 1, 1, 1, 0, 0, 0, 1, -1, -1, 0], dtype=float)
    assert episodes(d).tolist() == [0, 1, 0, 0, 0, 0, 0, 1, -1, 0, 0]


def test_scaled_quantiles_follow_current_volatility():
    from pvh.intervals import scaled_quantiles

    rng = np.random.default_rng(3)
    origins = pd.date_range("2017-01-02", periods=200, freq="W-MON")
    scale = pd.Series(rng.uniform(0.01, 0.03, len(origins)), index=origins)
    rows = [{"model": "m", "origin": o, "h": h, "forecast": 1.0, "actual": float(np.exp(scale[o] * rng.normal() * np.sqrt(h)))}
            for o in origins for h in range(1, 14)]
    rec = pd.DataFrame(rows)
    q1 = scaled_quantiles(rec, "m", scale, 0.01)
    q2 = scaled_quantiles(rec, "m", scale, 0.02)
    np.testing.assert_allclose(q2.to_numpy(), 2 * q1.to_numpy())          # ширина пропорциональна текущей волатильности
    assert (q1["hi_80"].diff().dropna() >= 0).all() and (q1["lo_80"].diff().dropna() <= 0).all()
    assert scaled_quantiles(rec.head(50), "m", scale, 0.01) is None       # мало данных — без масштаба
