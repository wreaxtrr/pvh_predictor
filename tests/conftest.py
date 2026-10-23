import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pvh.config import load_config  # noqa: E402
from pvh.data import normalize_long, weekly_panel  # noqa: E402
from pvh.synthetic import make_synthetic_long  # noqa: E402


@pytest.fixture(scope="session")
def long_df():
    return normalize_long(make_synthetic_long())


@pytest.fixture(scope="session")
def panel(long_df):
    return weekly_panel(long_df)


@pytest.fixture()
def cfg(tmp_path):
    c = load_config()
    # шаблоны оргов и outputs — во временную папку, чтобы тесты не трогали рабочие файлы
    c["paths"]["forecast_template"] = str(tmp_path / "forecast_template.csv")
    c["paths"]["strategy_template"] = str(tmp_path / "strategy_template.csv")
    c["paths"]["outputs"] = str(tmp_path / "outputs")
    # синтетика устроена по выдаче 2025 года — не зависим от боевых target/origin/horizon/drivers
    c.update(target="S019", origin=pd.Timestamp("2025-07-28"), horizon=52)
    c["models"]["drivers"] = ["S001", "S002", "S003", "S007", "S030"]
    c["models"]["driver_model"] = {"drivers": ["S010"]}   # в синтетике внутренний китайский ПВХ ведёт S019
    c["models"]["ml_train_horizons"] = [1, 2, 3, 4, 6, 8, 10, 13, 17, 21, 26, 30, 35, 39, 45, 52]
    return c
