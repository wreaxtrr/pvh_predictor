import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pvh.backtest import leaderboard, make_origins, per_origin_metrics, run_backtest
from pvh.data import check_target, horizon_weeks, normalize_long
from pvh.external.futures import implied_log_drift
from pvh.intervals import residual_quantiles
from pvh.leadlag import lead_lag_table
from pvh.pipeline import make_forecast, write_submission

ORIGIN = pd.Timestamp("2025-07-28")


def test_excel_serial_dates_and_series_ids(long_df):
    raw = long_df.drop(columns=["series_id", "report_date_iso", "date"])
    norm = normalize_long(raw)
    assert norm["date"].min() == pd.Timestamp("2011-01-03")
    # S001/S002 — самые длинные ряды, им достаются первые номера
    assert set(norm.loc[norm["series_id"].isin(["S001", "S002"]), "prod_version"]) == {
        "Naphtha FOB Rotterdam", "Naphtha CIF NWE"}


def test_orgs_raw_format():
    """Текущий формат файла оргов: цена в k, служебная «выборка», дата уже datetime."""
    raw = pd.DataFrame({
        "report_date": pd.to_datetime(["2026-06-26", "2026-07-03", "2026-07-03"]),
        "scenario": "факт", "frequency": "еженедельно",
        "prod_version": ["A", "A", "B"], "k": [1.0, 1.1, 0.9], "выборка": "обучающая",
    })
    norm = normalize_long(raw)
    assert norm["series_id"].nunique() == 2 and norm["price"].tolist() == [1.0, 1.1, 0.9]
    check_target(norm, "S001", "A")
    with pytest.raises(ValueError):
        check_target(norm, "S002", "A")


def test_backtest_and_leaderboard(panel, cfg):
    hist = panel.loc[:ORIGIN]
    origins = make_origins(hist, "S019", 52, step_weeks=26)
    assert origins and origins[-1] + pd.Timedelta(weeks=52) <= hist["S019"].last_valid_index()
    rec = run_backtest(hist, "S019", ["naive", "holt_damped", "comb"], cfg, origins, 52, verbose=False)
    lb = leaderboard(per_origin_metrics(rec))
    assert {"naive", "holt_damped", "comb"} == set(lb.index)
    assert lb.loc["naive", "pnl_pct"] == 0  # naive не двигается — позиции нулевые
    q = residual_quantiles(rec, "naive")
    assert (q["hi_95"] >= q["hi_80"]).all() and q["hi_95"].is_monotonic_increasing


def test_forecast_and_submission_with_templates(panel, cfg):
    H = cfg["horizon"]
    # шаблоны в формате оргов: пятницы недель прогноза, разделитель «;», пустые колонки интервала
    weeks = (horizon_weeks(ORIGIN, H) + pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    pd.DataFrame({"week_start": weeks, "horizon": range(1, H + 1), "forecast": np.nan, "forecast_lower": np.nan,
                  "forecast_upper": np.nan}).to_csv(cfg["paths"]["forecast_template"], index=False, sep=";")
    pd.DataFrame({"week_start": weeks, "position": np.nan}).to_csv(cfg["paths"]["strategy_template"], index=False, sep=";")

    cfg = {**cfg, "strategy": {**cfg["strategy"], "model": None}}   # стратегия по той же модели: в синтетике нет рядов DCE
    df, last = make_forecast(panel, cfg, "comb", ORIGIN, "S019")
    assert len(df) == H and (df["forecast"] > 0).all()
    assert (df["lo_95"] <= df["forecast"]).all() and (df["forecast"] <= df["hi_95"]).all()
    assert {"m_naive", "m_holt_damped", "m_theta"} <= set(df.columns)

    with warnings.catch_warnings():
        warnings.simplefilter("error")          # даты и колонки обязаны совпасть с шаблоном
        fc_path, st_path = write_submission(df, cfg, Path(cfg["paths"]["outputs"]))
    fc, st = pd.read_csv(fc_path, sep=";"), pd.read_csv(st_path, sep=";")
    assert list(fc.columns) == ["week_start", "horizon", "forecast", "forecast_lower", "forecast_upper"]
    assert fc.notna().all().all() and (fc["forecast_lower"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["forecast_upper"]).all()
    assert list(fc["week_start"]) == list(weeks) and list(st["week_start"]) == list(weeks)
    assert list(st.columns) == ["week_start", "position"] and set(st["position"]) <= {-1, 0, 1}


def test_leadlag_finds_planted_leader(panel):
    tbl = lead_lag_table(panel.loc[:ORIGIN], "S019")
    top = tbl.iloc[0]
    assert top["series_id"] == "S010" and top["best_lag"] == 1  # в синтетике S010 опережает цель на неделю


def test_futures_drift_uses_only_past_snapshot():
    curve = pd.DataFrame({
        "date": pd.to_datetime(["2025-07-30"] * 2 + ["2025-09-01"] * 2),
        "contract": ["V2509", "V2601"] * 2,
        "close": [5000.0, 5250.0, 1.0, 99999.0],   # строки после отсечки — мусор, их нельзя видеть
    })
    curve["maturity"] = pd.to_datetime(["2025-09-15", "2026-01-15"] * 2)
    d = implied_log_drift(curve, ORIGIN, 52)
    assert d[0] == 0 and np.isclose(d.max(), np.log(5250 / 5000))
