"""Модель на драйверах, стек с весами из бэктеста и внешние ряды фьючерсов."""
import numpy as np
import pandas as pd
import pytest

from pvh.backtest import run_backtest
from pvh.external.futures import curve_drift_weekly, weekly_series
from pvh.models import build_model
from pvh.models.base import Context
from pvh.models.drivers import DriverRidge
from pvh.stacking import apply_weights, fit_weights, oos_stack_records

WEEKS = pd.date_range("2016-01-04", periods=400, freq="W-MON")


def _lead_panel(seed=0, lead=1):
    """Цель повторяет доходности драйвера с задержкой lead недель."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.02, len(WEEKS))
    d = np.exp(np.cumsum(r))
    y = np.exp(np.cumsum(np.concatenate([np.zeros(lead), r[:-lead]])))
    return pd.DataFrame({"Y": y, "D": d}, index=WEEKS)


def test_driver_ridge_without_signal_is_naive():
    p = _lead_panel()
    p["D"] = 1.0  # драйвер стоит на месте — поправки нет
    ctx = Context(p, "Y", WEEKS[-1], 13)
    f = DriverRidge(drivers=["D"]).predict(ctx)
    np.testing.assert_allclose(f, p["Y"].iloc[-1])


def test_driver_ridge_follows_leader():
    p = _lead_panel()
    o = WEEKS[-14]
    jump = p.copy()
    jump.loc[o, "D"] *= 1.10  # на неделе отсечки драйвер вырос на 10%
    f = DriverRidge(drivers=["D"], ret_lags=[1], alpha=0.01).predict(Context(jump.loc[:o], "Y", o, 13))
    assert f[0] > jump.loc[o, "Y"] * 1.05  # цель должна догнать драйвер через неделю


def test_driver_model_with_missing_series_is_skipped(panel, cfg):
    cfg["models"]["driver_variants"] = {"drv_missing": {"drivers": ["NO_SUCH_SERIES"]}}
    with pytest.warns(UserWarning, match="нет рядов"):
        rec = run_backtest(panel, "S019", ["naive", "drv_missing"], cfg, [pd.Timestamp("2024-03-04")], 13, verbose=False)
    assert set(rec["model"]) == {"naive"}


def _records(n_origins=80, H=4, seed=0):
    """Бэктест-записи: член good угадывает половину движения, член noise — случайный шум."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_origins):
        o = WEEKS[i]
        last = 1.0
        moves = rng.normal(0, 0.05, H)
        actual = last * np.exp(moves)
        for name, f in {"naive": np.full(H, last), "good": last * np.exp(0.5 * moves),
                        "noise": last * np.exp(rng.normal(0, 0.05, H))}.items():
            rows.append(pd.DataFrame({"model": name, "origin": o, "h": np.arange(1, H + 1),
                                      "week_start": [o + pd.Timedelta(weeks=h) for h in range(1, H + 1)],
                                      "forecast": f, "actual": actual, "last_value": last}))
    return pd.concat(rows, ignore_index=True)


def test_stack_weights_bounded_and_ignore_noise():
    w = fit_weights(_records(), ["good", "noise"], [(1, 4)])
    assert 0.5 < w.loc[0, "good"] <= 1.0 and w.loc[0, "noise"] < 0.1
    assert w[["good", "noise"]].sum(axis=1).iloc[0] <= 1.0 + 1e-9


def test_stack_oos_uses_only_past_origins():
    """Портим факт у поздних отсечек — прогнозы стека на ранних отсечках не должны измениться."""
    rec = _records()
    origins = sorted(rec["origin"].unique())
    cut = origins[60]
    spoiled = rec.copy()
    late = spoiled["origin"] > cut
    spoiled.loc[late, "actual"] *= 3.0
    a, _ = oos_stack_records(rec, ["good", "noise"], [(1, 4)], 4, min_past=20)
    b, _ = oos_stack_records(spoiled, ["good", "noise"], [(1, 4)], 4, min_past=20)
    early_a = a[a["origin"] <= cut].sort_values(["origin", "h"])["forecast"].to_numpy()
    early_b = b[b["origin"] <= cut].sort_values(["origin", "h"])["forecast"].to_numpy()
    np.testing.assert_allclose(early_a, early_b)


def test_stack_model_reads_weights_file(panel, cfg, tmp_path):
    path = tmp_path / "stack_weights.csv"
    pd.DataFrame({"h_from": [1], "h_to": [52], "theta": [0.0]}).to_csv(path, index=False)
    cfg["stack"] = {"weights_file": str(path)}
    o = pd.Timestamp("2024-03-04")
    f = build_model("stack", cfg).predict(Context(panel.loc[:o], "S019", o, 13))
    naive = build_model("naive", cfg).predict(Context(panel.loc[:o], "S019", o, 13))
    np.testing.assert_allclose(f, naive)
    np.testing.assert_allclose(apply_weights(pd.read_csv(path), naive, {"theta": naive * 2}), naive)


def test_futures_weekly_value_ignores_later_trades(tmp_path):
    days = pd.bdate_range("2024-01-01", "2024-03-29")
    main = pd.DataFrame({"date": days, "close": np.arange(len(days), dtype=float) + 100, "volume": 1, "hold": 1})
    p1, p2 = tmp_path / "a.csv", tmp_path / "b.csv"
    main.to_csv(p1, index=False)
    later = main.copy()
    later.loc[later["date"] > "2024-02-09", "close"] *= 5  # всё после пятницы 2024-02-09 испорчено
    later.to_csv(p2, index=False)
    weeks = pd.date_range("2024-01-01", "2024-03-25", freq="W-MON")
    a, b = weekly_series(p1, None, weeks), weekly_series(p2, None, weeks)
    pd.testing.assert_series_equal(a["DCE_V"].loc[:"2024-02-05"], b["DCE_V"].loc[:"2024-02-05"])
    assert a.loc["2024-02-05", "DCE_V"] == main.loc[main["date"] == "2024-02-09", "close"].iloc[0]  # пятница той недели


def test_curve_drift_uses_only_snapshot_of_week():
    days = pd.bdate_range("2024-01-01", "2024-06-28")
    rows = [{"date": d, "contract": c, "close": 6000 + 100 * k}
            for d in days for k, c in enumerate(["V2405", "V2409", "V2501"])]
    curve = pd.DataFrame(rows)
    curve["maturity"] = curve["contract"].map(lambda c: pd.Timestamp(2000 + int(c[1:3]), int(c[3:]), 15))
    weeks = pd.DatetimeIndex([pd.Timestamp("2024-02-05")])
    a = curve_drift_weekly(curve, weeks)
    spoiled = curve.copy()
    spoiled.loc[spoiled["date"] > "2024-02-11", "close"] *= 2
    pd.testing.assert_series_equal(a, curve_drift_weekly(spoiled, weeks))
    assert a.iloc[0] > 0  # контанго: дальние контракты дороже — ожидается рост


def test_switch_picks_best_per_bucket_and_uses_only_past():
    """good лучше на всех h — переключатель берёт его; порча поздних отсечек не меняет ранние решения."""
    from pvh.stacking import oos_select_records, select_best

    rec = _records()
    choice = select_best(rec, ["naive", "good", "noise"], [(1, 2), (3, 4)])
    assert list(choice["model"]) == ["good", "good"]

    origins = sorted(rec["origin"].unique())
    cut = origins[60]
    spoiled = rec.copy()
    spoiled.loc[spoiled["origin"] > cut, "actual"] *= 3.0
    a, _ = oos_select_records(rec, ["naive", "good", "noise"], [(1, 4)], 4, min_past=20)
    b, _ = oos_select_records(spoiled, ["naive", "good", "noise"], [(1, 4)], 4, min_past=20)
    pick = lambda r: r[r["origin"] <= cut].sort_values(["origin", "h"])["forecast"].to_numpy()  # noqa: E731
    np.testing.assert_allclose(pick(a), pick(b))


def test_switch_model_assembles_buckets(panel, cfg, tmp_path):
    path = tmp_path / "switch_choice.csv"
    pd.DataFrame({"h_from": [1, 5], "h_to": [4, 13], "model": ["naive", "theta"]}).to_csv(path, index=False)
    cfg["switch"] = {"choice_file": str(path)}
    o = pd.Timestamp("2024-03-04")
    ctx = lambda: Context(panel.loc[:o], "S019", o, 13)  # noqa: E731
    f = build_model("switch", cfg).predict(ctx())
    np.testing.assert_allclose(f[:4], build_model("naive", cfg).predict(ctx())[:4])
    np.testing.assert_allclose(f[4:], build_model("theta", cfg).predict(ctx())[4:])
