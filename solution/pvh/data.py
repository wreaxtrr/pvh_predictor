"""Данные: файл оргов (.xlsb) → недельная панель + внешние ряды Китая.

Панель — DataFrame: индекс week_start (понедельник недели), колонки — series_id (S001…) и внешние ряды x_*.
Неделя отсечки известна целиком, поэтому срез panel.loc[:origin] — честная отсечка по времени.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

EXCEL_EPOCH = pd.Timestamp("1899-12-30")
# В файле оргов цена лежит в колонке k, «выборка» — служебная пометка
NON_KEY_COLS = {"report_date", "report_date_iso", "price", "k", "date", "series_id", "выборка"}


def week_start(dates):
    """Понедельник недели, в которую попадает дата."""
    if isinstance(dates, pd.Series):
        d = pd.to_datetime(dates).dt.normalize()
        return d - pd.to_timedelta(d.dt.day_of_week, unit="D")
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    return d - pd.to_timedelta(d.day_of_week, unit="D")


def read_xlsb(path: str | Path) -> pd.DataFrame:
    try:
        import python_calamine  # noqa: F401  — быстрее pyxlsb

        return pd.read_excel(path, engine="calamine")
    except ImportError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.read_excel(path, engine="pyxlsb")


def normalize_long(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "price" not in df.columns and "k" in df.columns:
        df = df.rename(columns={"k": "price"})
    rd = df["report_date"]
    df["date"] = (EXCEL_EPOCH + pd.to_timedelta(pd.to_numeric(rd), unit="D")) if pd.api.types.is_numeric_dtype(rd) \
        else pd.to_datetime(rd)
    df["date"] = df["date"].astype("datetime64[ns]")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["series_id"] = assign_series_ids(df)
    df = df.dropna(subset=["date", "price"])
    return df.sort_values(["series_id", "date"]).reset_index(drop=True)


def assign_series_ids(df: pd.DataFrame) -> pd.Series:
    """Как у оргов: серия = все колонки, кроме даты и цены; S001.. по убыванию числа наблюдений."""
    keys = [c for c in df.columns if c not in NON_KEY_COLS]
    key = df[keys].astype(str).agg(" | ".join, axis=1)
    counts = key.value_counts().rename("n").reset_index()
    counts.columns = ["key", "n"]
    counts = counts.sort_values(["n", "key"], ascending=[False, True])
    ids = {k: f"S{i + 1:03d}" for i, k in enumerate(counts["key"])}
    return key.map(ids)


def select_series(long: pd.DataFrame, exclude: dict | None = None) -> pd.DataFrame:
    """Убираем ряды по мета-колонкам. Месячные ряды датированы 1-м числом месяца — чтобы не рисковать
    заглядыванием вперёд, их не берём."""
    keep = pd.Series(True, index=long.index)
    for col, values in (exclude or {}).items():
        if col in long.columns:
            keep &= ~long[col].isin(values)
    return long[keep]


def check_target(long: pd.DataFrame, target: str, expected_name: str) -> None:
    names = long.loc[long["series_id"] == target, "prod_version"].unique()
    if expected_name not in names:
        found = long.loc[long["prod_version"] == expected_name, "series_id"].unique()
        raise ValueError(f"Цель {target} = {list(names)}, а ожидали «{expected_name}» (он сейчас: {list(found)}). "
                         "Поправьте target в config.yaml.")


def resolve_names(long: pd.DataFrame, names) -> list[str]:
    """Имена рядов (prod_version) → series_id; колонки x_* (внешние ряды) — как есть."""
    meta = long.groupby("series_id").agg(name=("prod_version", "first"), n=("price", "size"),
                                         freq=("frequency", "first"))
    meta = meta[meta["freq"] != "ежемесячно"]
    out = []
    for nm in names:
        if nm in meta.index or str(nm).startswith("x_"):
            out.append(nm)
            continue
        m = meta[meta["name"] == nm].sort_values("n", ascending=False)
        if m.empty:
            warnings.warn(f"Ряд «{nm}» не найден в данных")
        else:
            out.append(m.index[0])
    return out


def weekly_panel(long: pd.DataFrame, agg: str = "last") -> pd.DataFrame:
    df = long[["series_id", "date", "price"]].sort_values("date").copy()
    df["week"] = week_start(df["date"])
    wide = df.groupby(["week", "series_id"])["price"].agg(agg).unstack("series_id")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="W-MON"))
    wide.index.name = "week_start"
    wide.columns.name = None
    return wide


def load_external(paths, cutoff) -> pd.DataFrame:
    """Внешние файлы (date, series, value) в один длинный DataFrame; всё позже cutoff отбрасывается."""
    df = pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in paths], ignore_index=True)
    return df[df["date"] <= pd.Timestamp(cutoff)].reset_index(drop=True)


def external_weekly(ext: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Недельная сетка как у панели: значение, известное к концу недели (последнее за неделю)."""
    df = ext.assign(week=week_start(ext["date"])).sort_values("date")
    return df.groupby(["week", "series"])["value"].last().unstack("series").reindex(weeks)


def load_data(cfg: dict, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Файл оргов + внешние ряды → (длинная таблица, недельная панель). Заполняет cfg["origin"] и cfg["group_ids"]."""
    files = sorted((root / "data").glob("*.xlsb"))
    if not files:
        raise FileNotFoundError("Положите файл оргов (.xlsb) в папку data/")
    long = normalize_long(read_xlsb(files[-1]))
    check_target(long, cfg["target"], cfg["target_name"])
    panel = weekly_panel(select_series(long, cfg["data"]["exclude"]), cfg["weekly"]["agg"])
    # Отсечка = неделя последнего известного значения цели; данные допустимы до конца этой недели
    cfg["origin"] = panel[cfg["target"]].last_valid_index()
    cutoff = cfg["origin"] + pd.Timedelta(days=6)
    cfg["group_ids"] = {g: resolve_names(long, names) for g, names in cfg["groups"].items()}

    ext = load_external(sorted((root / "data" / "external").glob("*.csv")), cutoff)
    wide = external_weekly(ext, panel.index).add_prefix("x_")
    # Спот и фьючерс ПВХ Китая в долларах — сопоставимо с Достыком (DAP, USD)
    fx = wide["x_fx_DEXCHUS"].ffill(limit=2)
    wide["x_spot_V_usd"] = wide["x_spot_V_spot"] / fx
    wide["x_fut_V0_usd"] = wide["x_fut_V0_close"] / fx
    return long, panel.join(wide)


def history_until(panel: pd.DataFrame, origin) -> pd.DataFrame:
    """Всё, что известно на дату отсечки (включая неделю origin). Модели видят только это."""
    return panel.loc[: pd.Timestamp(origin)]


def horizon_weeks(origin, horizon: int) -> pd.DatetimeIndex:
    o = pd.Timestamp(origin)
    return pd.DatetimeIndex([o + pd.Timedelta(weeks=h) for h in range(1, horizon + 1)], name="week_start")


def actuals_after(panel: pd.DataFrame, target: str, origin, horizon: int) -> np.ndarray:
    return panel[target].reindex(horizon_weeks(origin, horizon)).to_numpy(dtype=float)
