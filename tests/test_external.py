"""Внешние ряды (макро, валюты, сырьё): в недельную панель попадает только то, что опубликовано к концу недели."""
import numpy as np
import pandas as pd

from pvh.external.markets import weekly_external

WEEKS = pd.date_range("2024-01-01", "2024-06-24", freq="W-MON")


def _write(tmp_path, df, name="ext.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def test_macro_appears_only_after_release(tmp_path):
    """PMI за январь опубликован 2024-01-31 (среда) — виден с недели 2024-01-29, не раньше."""
    df = pd.DataFrame({"series": "PMI_NBS", "date": pd.to_datetime(["2023-12-31", "2024-01-31"]),
                       "available": pd.to_datetime(["2023-12-31", "2024-01-31"]), "value": [49.0, 50.5]})
    w = weekly_external(_write(tmp_path, df), WEEKS)["X_PMI_NBS"]
    assert w.loc["2024-01-22"] == 49.0
    assert w.loc["2024-01-29"] == 50.5


def test_monthly_lag_respected(tmp_path):
    """Помесячный ряд без даты релиза: значение за январь известно только с available = конец месяца + лаг."""
    df = pd.DataFrame({"series": "RE_CLIMATE", "date": pd.to_datetime(["2024-01-31"]),
                       "available": pd.to_datetime(["2024-02-25"]), "value": [93.0]})
    w = weekly_external(_write(tmp_path, df), WEEKS)["X_RE_CLIMATE"]
    assert np.isnan(w.loc["2024-02-12"])
    assert w.loc["2024-02-19"] == 93.0   # неделя 19–25 февраля включает день публикации


def test_later_data_does_not_change_past_weeks(tmp_path):
    """Портим всё, что опубликовано после пятницы 2024-02-09: недели до 2024-02-05 обязаны не измениться."""
    days = pd.bdate_range("2024-01-01", "2024-06-28")
    df = pd.DataFrame({"series": "USDCNY", "date": days, "available": days, "value": np.linspace(7.0, 7.3, len(days))})
    spoiled = df.copy()
    spoiled.loc[spoiled["available"] > "2024-02-09", "value"] *= 3
    a = weekly_external(_write(tmp_path, df, "a.csv"), WEEKS)["X_USDCNY"]
    b = weekly_external(_write(tmp_path, spoiled, "b.csv"), WEEKS)["X_USDCNY"]
    pd.testing.assert_series_equal(a.loc[:"2024-02-05"], b.loc[:"2024-02-05"])
    assert a.loc["2024-02-05"] == df.loc[df["date"] == "2024-02-09", "value"].iloc[0]


def test_stale_series_is_dropped(tmp_path):
    """Ряд оборвался: через 14 дней (цены) значение больше не протягивается."""
    days = pd.bdate_range("2024-01-01", "2024-01-31")
    df = pd.DataFrame({"series": "BRENT", "date": days, "available": days, "value": 80.0})
    w = weekly_external(_write(tmp_path, df), WEEKS)["X_BRENT"]
    assert w.loc["2024-01-29"] == 80.0
    assert np.isnan(w.loc["2024-03-04"])


def test_missing_file_gives_empty_frame():
    assert weekly_external(None, WEEKS).shape == (len(WEEKS), 0)


def test_nbs_months_parses_columns():
    """Столбцы NBS «2026年6月» → начало месяца, по возрастанию."""
    from pvh.external.markets import nbs_months

    t = pd.DataFrame({"2024年3月": [3.0], "2024年2月": [2.0]}, index=["x_累计值"])
    m = nbs_months(t)
    assert list(m.index) == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01")]
    assert m["x_累计值"].tolist() == [2.0, 3.0]


def test_cum_to_yoy_handles_january_february():
    """Февраль — сумма янв+фев (январь отдельно не публикуется); март — разница накопленных; рост — к тому же месяцу."""
    from pvh.external.markets import cum_to_yoy

    idx = pd.to_datetime(["2023-02-01", "2023-03-01", "2024-02-01", "2024-03-01"])
    cum = pd.Series([20.0, 30.0, 22.0, 34.0], index=idx)   # 2023: янв+фев 20, март 10; 2024: 22 и 12
    y = cum_to_yoy(cum)
    assert np.isnan(y.loc["2023-02-01"]) and np.isnan(y.loc["2023-03-01"])
    assert np.isclose(y.loc["2024-02-01"], 10.0)            # 22 / 20 − 1
    assert np.isclose(y.loc["2024-03-01"], 20.0)            # 12 / 10 − 1


def test_cum_to_yoy_skips_mismatched_coverage():
    """Если в одном году есть январь, а в другом нет — февраль не сравниваем (разное число месяцев)."""
    from pvh.external.markets import cum_to_yoy

    idx = pd.to_datetime(["2023-01-01", "2023-02-01", "2024-02-01"])
    y = cum_to_yoy(pd.Series([10.0, 20.0, 22.0], index=idx))
    assert np.isnan(y.loc["2024-02-01"])
