import sys
from pathlib import Path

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
    return c
