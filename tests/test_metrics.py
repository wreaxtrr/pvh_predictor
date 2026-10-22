import numpy as np
import pytest

from pvh.metrics import pnl_report, smape, smape_at
from pvh.strategy import positions_from_forecast


def test_smape_known_value():
    assert smape([100], [110]) == pytest.approx(200 * 10 / 210)


def test_smape_skips_nan_and_zero():
    assert smape([1.0, np.nan], [1.0, 5.0]) == 0.0
    assert smape([0.0], [0.0]) == 0.0
    assert np.isnan(smape([np.nan], [1.0]))


def test_smape_at_horizons():
    a = np.arange(1, 53, dtype=float)
    out = smape_at(a, a * 1.1)
    assert set(out) == {"smape_h1", "smape_h4", "smape_h13"}
    assert out["smape_h4"] == pytest.approx(smape([4.0], [4.4]))


def test_pnl_buy_hold_and_oracle():
    last, actual = 10.0, [11.0, 12.0, 11.0]          # изменения: +1, +1, -1
    p = pnl_report([1, 1, -1], actual, last)
    assert p["pnl"] == pytest.approx(3.0)
    assert p["pnl_buy_hold"] == pytest.approx(1.0)
    assert p["pnl_oracle"] == pytest.approx(3.0)
    assert p["pnl_pct"] == pytest.approx(30.0)


def test_positions_step_and_deadband():
    assert positions_from_forecast([11, 12, 11.5], 10).tolist() == [1, 1, -1]
    assert positions_from_forecast([10.01, 12], 10, deadband=0.005).tolist() == [0, 1]
    assert positions_from_forecast([9, 11], 10, mode="level").tolist() == [-1, 1]
