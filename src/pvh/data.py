"""Загрузка длинной таблицы оргов и сборка недельной панели.

Панель — DataFrame: индекс week_start (понедельник), колонки — series_id, значения — цена за неделю.
Неделя origin считается полностью известной (данные выданы по origin + 6 дней), поэтому
срез panel.loc[:origin] эквивалентен честной point-in-time отсечке (это проверяет тест).
"""
from __future__ import annotations

import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

EXCEL_EPOCH = pd.Timestamp("1899-12-30")
# В файле оргов цена лежит в колонке k, а «выборка» — служебная пометка (в текущей версии файла везде «обучающая»).
NON_KEY_COLS = {"report_date", "report_date_iso", "price", "k", "date", "series_id", "выборка"}


def excel_serial_to_date(x: pd.Series) -> pd.Series:
    return EXCEL_EPOCH + pd.to_timedelta(pd.to_numeric(x), unit="D")


def week_start(dates) -> pd.DatetimeIndex | pd.Series:
    """Понедельник недели, в которую попадает дата."""
    if isinstance(dates, pd.Series):
        d = pd.to_datetime(dates).dt.normalize()
        return d - pd.to_timedelta(d.dt.day_of_week, unit="D")
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    return d - pd.to_timedelta(d.day_of_week, unit="D")


def snap_origin(origin) -> pd.Timestamp:
    o = pd.Timestamp(origin).normalize()
    snapped = o - pd.Timedelta(days=o.weekday())
    if snapped != o:
        warnings.warn(f"origin {o.date()} — не понедельник, использую начало недели {snapped.date()}")
    return snapped


def read_long(csv_path: str | Path | None = None, xlsb_glob: str | None = None) -> pd.DataFrame:
    """Длинная таблица с колонками series_id, date, price (+ мета-колонки оргов как есть)."""
    if csv_path is not None and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
    elif xlsb_glob and (files := sorted(glob.glob(str(xlsb_glob)))):
        df = read_xlsb(files[-1])
    else:
        raise FileNotFoundError(
            f"Нет данных: ни {csv_path}, ни {xlsb_glob}. Положите файлы оргов в data/ "
            "или запустите `python run.py demo-data` и добавляйте флаг --synthetic."
        )
    return normalize_long(df)


def read_xlsb(path: str | Path) -> pd.DataFrame:
    try:
        import python_calamine  # noqa: F401  — в разы быстрее, pyxlsb в pandas 3 объявлен устаревшим

        return pd.read_excel(path, engine="calamine")
    except ImportError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.read_excel(path, engine="pyxlsb")


def normalize_long(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "price" not in df.columns and "k" in df.columns:
        df = df.rename(columns={"k": "price"})
    if "report_date_iso" in df.columns:
        df["date"] = pd.to_datetime(df["report_date_iso"])
    elif "report_date" in df.columns:
        rd = df["report_date"]
        df["date"] = excel_serial_to_date(rd) if pd.api.types.is_numeric_dtype(rd) else pd.to_datetime(rd)
        df["date"] = df["date"].astype("datetime64[ns]")
    else:
        raise KeyError("Нет колонки с датой (report_date_iso / report_date)")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    if "series_id" not in df.columns:
        df["series_id"] = assign_series_ids(df)
    df = df.dropna(subset=["date", "price"])
    return df.sort_values(["series_id", "date"]).reset_index(drop=True)


def assign_series_ids(df: pd.DataFrame) -> pd.Series:
    """Как у оргов: серия = все колонки, кроме даты и цены; S001.. по убыванию числа наблюдений.

    При равном числе наблюдений порядок может не совпасть с оргами — сверяйте с series_catalog.csv.
    """
    keys = [c for c in df.columns if c not in NON_KEY_COLS]
    key = df[keys].astype(str).agg(" | ".join, axis=1)
    counts = key.value_counts().rename("n").reset_index()
    counts.columns = ["key", "n"]
    counts = counts.sort_values(["n", "key"], ascending=[False, True])
    ids = {k: f"S{i + 1:03d}" for i, k in enumerate(counts["key"])}
    return key.map(ids)


def build_catalog(long: pd.DataFrame) -> pd.DataFrame:
    name_cols = [c for c in ("prod_version", "basis") if c in long.columns]
    g = long.groupby("series_id")
    cat = pd.DataFrame({"start": g["date"].min(), "end": g["date"].max(), "n_obs": g.size()})
    for c in ("frequency", "scenario", "nomenclature_ru", "currency"):
        if c in long.columns:
            cat[c] = g[c].first()
    if name_cols:
        cat["name"] = g[name_cols].first().astype(str).agg(" | ".join, axis=1)
    else:
        cat["name"] = cat.index
    return cat.reset_index()


def select_series(long: pd.DataFrame, exclude: dict | None = None) -> pd.DataFrame:
    """Убираем ряды по значениям мета-колонок, например {"frequency": ["ежемесячно"]}.

    Месячные ряды датированы 1-м числом месяца, и неясно, известно ли значение в этот день
    или это среднее за месяц вперёд — чтобы не рисковать утечкой, по умолчанию их не берём.
    """
    keep = pd.Series(True, index=long.index)
    for col, values in (exclude or {}).items():
        if col in long.columns:
            keep &= ~long[col].isin(values)
    return long[keep]


def check_target(long: pd.DataFrame, target: str, expected_name: str | None) -> None:
    """series_id назначаются по числу наблюдений — при новой версии файла цель может «переехать»."""
    if not expected_name or "prod_version" not in long.columns:
        return
    names = long.loc[long["series_id"] == target, "prod_version"].unique()
    if expected_name not in names:
        found = long.loc[long["prod_version"] == expected_name, "series_id"].unique()
        raise ValueError(f"Цель {target} = {list(names)}, а ожидали «{expected_name}» (он сейчас: {list(found)}). "
                         "Поправьте target в config.yaml.")


def resolve_names(long: pd.DataFrame, names) -> list[str]:
    """Имена рядов (prod_version) → series_id. Месячные версии того же индикатора не берём."""
    if "prod_version" not in long.columns:
        return [n for n in names if n in set(long["series_id"])]
    meta = long.groupby("series_id").agg(name=("prod_version", "first"), n=("price", "size"),
                                         freq=("frequency", "first") if "frequency" in long.columns else ("price", "size"))
    if "frequency" in long.columns:
        meta = meta[meta["freq"] != "ежемесячно"]
    out = []
    for nm in names:
        if nm in meta.index or str(nm).startswith("x_"):   # series_id или внешняя колонка панели
            out.append(nm)
            continue
        m = meta[meta["name"] == nm].sort_values("n", ascending=False)
        if m.empty:
            warnings.warn(f"Ряд «{nm}» не найден в данных")
        else:
            out.append(m.index[0])
    return out


def pvc_pool(long: pd.DataFrame, target: str, min_obs: int = 250) -> list[str]:
    """Недельные ряды ПВХ (кроме цели) с длинной историей — дополнительные данные для обучения."""
    if "nomenclature_ru" not in long.columns:
        return []
    meta = long.groupby("series_id").agg(nom=("nomenclature_ru", "first"), n=("price", "size"),
                                         freq=("frequency", "first") if "frequency" in long.columns else ("price", "size"))
    is_pvc = meta["nom"].astype(str).str.contains("ПВХ|PVC", case=False, regex=True)
    weekly = meta["freq"].astype(str).eq("еженедельно") if "frequency" in long.columns else True
    ids = meta.index[is_pvc & weekly & (meta["n"] >= min_obs)]
    return sorted(i for i in ids if i != target)


def weekly_panel(long: pd.DataFrame, agg: str = "last") -> pd.DataFrame:
    df = long[["series_id", "date", "price"]].sort_values("date").copy()
    df["week"] = week_start(df["date"])
    wide = df.groupby(["week", "series_id"])["price"].agg(agg).unstack("series_id")
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="W-MON")
    wide = wide.reindex(full)
    wide.index.name = "week_start"
    wide.columns.name = None
    return wide


def history_until(panel: pd.DataFrame, origin) -> pd.DataFrame:
    """Всё, что известно на дату отсечки (включая неделю origin). Модели видят только это."""
    return panel.loc[: pd.Timestamp(origin)]


def horizon_weeks(origin, horizon: int) -> pd.DatetimeIndex:
    o = pd.Timestamp(origin)
    return pd.DatetimeIndex([o + pd.Timedelta(weeks=h) for h in range(1, horizon + 1)], name="week_start")


def actuals_after(panel: pd.DataFrame, target: str, origin, horizon: int) -> np.ndarray:
    return panel[target].reindex(horizon_weeks(origin, horizon)).to_numpy(dtype=float)
