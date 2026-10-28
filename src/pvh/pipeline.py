"""Сквозные шаги: данные → прогноз → файлы для сдачи. Используется CLI и дашбордом."""
from __future__ import annotations

import hashlib
import json
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, resolve
from .data import (check_target, history_until, horizon_weeks, pvc_pool, read_long, resolve_names, select_series,
                   weekly_panel)
from .intervals import apply_intervals, random_walk_quantiles
from .models import Context, build_model
from .strategy import positions_from_forecast


def data_file(cfg: dict, synthetic: bool) -> Path:
    return resolve(cfg["paths"]["synthetic_csv" if synthetic else "long_csv"])


def has_real_data(cfg: dict) -> bool:
    """Есть ли данные оргов: CSV или исходный .xlsb (как ищет read_long)."""
    import glob

    return data_file(cfg, False).exists() or bool(glob.glob(str(resolve(cfg["paths"]["xlsb_glob"]))))


def load_data(cfg: dict, synthetic: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if synthetic:
        path = data_file(cfg, True)
        if not path.exists():
            from .synthetic import make_synthetic_long

            path.parent.mkdir(parents=True, exist_ok=True)
            make_synthetic_long().to_csv(path, index=False)
        long = read_long(path)
    else:
        long = read_long(data_file(cfg, False), str(resolve(cfg["paths"]["xlsb_glob"])))
        check_target(long, cfg["target"], cfg.get("target_name"))
    panel_long = select_series(long, cfg.get("data", {}).get("exclude"))
    panel = weekly_panel(panel_long, cfg["weekly"]["agg"])
    if str(cfg.get("origin", "auto")).lower() == "auto":
        # Отсечка = неделя последнего известного значения цели. Жюри может дать файл с другой
        # датой отсечки — код подстроится сам, ничего не правя руками.
        cfg["origin"] = panel[cfg["target"]].last_valid_index()
    if cfg.get("models", {}).get("pool") == "auto":
        cfg["models"]["pool"] = pvc_pool(long, cfg["target"])
    # Группы рядов в конфиге заданы именами — номера S0xx зависят от версии файла
    cfg["group_ids"] = {g: resolve_names(long, names) for g, names in cfg.get("groups", {}).items()}
    if not synthetic:
        panel = add_external(panel, cfg)
    return long, panel


def add_external(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Внешние ряды (data/external/*.csv) как колонки панели с префиксом x_.

    Повторная обрезка по отсечке — страховка: даже если в файлах окажутся поздние даты
    (или жюри даст данные с более ранней отсечкой), в панель они не попадут.
    """
    from .external.sources import external_weekly, load_external

    ext_dir = resolve(cfg.get("external", {}).get("dir", "data/external"))
    files = sorted(p for p in ext_dir.glob("*.csv") if p.name not in {"dominant_contracts.csv"})
    files = [p for p in files if p.name != Path(cfg["models"].get("futures_curve", "")).name]
    ext = load_external(files, cutoff=data_cutoff(cfg))
    if ext.empty:
        return panel
    wide = external_weekly(ext, panel.index).add_prefix("x_")
    # Китайский спот ПВХ в долларах — сопоставимо с Достыком (DAP, USD)
    if {"x_spot_V_spot", "x_fx_DEXCHUS"} <= set(wide.columns):
        wide["x_spot_V_usd"] = wide["x_spot_V_spot"] / wide["x_fx_DEXCHUS"].ffill(limit=2)
    if {"x_fut_V0_close", "x_fx_DEXCHUS"} <= set(wide.columns):
        wide["x_fut_V0_usd"] = wide["x_fut_V0_close"] / wide["x_fx_DEXCHUS"].ffill(limit=2)
    curve = resolve(cfg["models"].get("futures_curve", ""))
    if curve.is_file() and "x_fx_DEXCHUS" in wide.columns:
        from .external.futures import far_contract_series, load_curve

        c = load_curve(str(curve))
        c = c[c["date"] <= data_cutoff(cfg)]
        wide["x_fut_far_usd"] = far_contract_series(c, panel.index) / wide["x_fx_DEXCHUS"].ffill(limit=2)
    return panel.join(wide)


def data_cutoff(cfg: dict) -> pd.Timestamp:
    """Последний день, информация о котором допустима: конец недели отсечки."""
    return pd.Timestamp(cfg["origin"]) + pd.Timedelta(days=6)


def output_dir(cfg: dict, synthetic: bool) -> Path:
    d = resolve(cfg["paths"]["outputs"])
    if synthetic:  # чтобы прогноз по синтетике случайно не уехал в сдачу
        d = d / "synthetic"
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_stacks(records: pd.DataFrame, cfg: dict, panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Добавить в записи бэктеста ансамбли ens_<method> (веса на каждой дате — только по прошлому)."""
    from .stack import origin_regimes, stack_backtest

    st = cfg.get("stack")
    if not st:
        return records
    members = [m for m in st["candidates"] if m in set(records["model"])]
    regimes = origin_regimes(panel, cfg["target"], sorted(records["origin"].unique())) if panel is not None else None
    parts = [records]
    for method in st["methods"]:
        parts.append(stack_backtest(records, f"ens_{method}", members, cfg["horizon"], method=method, regimes=regimes,
                                    groups=[tuple(g) for g in st["groups"]], min_origins=st["min_origins"]))
    return pd.concat(parts, ignore_index=True)


def stack_forecast(ctx: Context, cfg: dict, method: str, records: pd.DataFrame) -> np.ndarray:
    """Боевой прогноз ансамбля: члены считаются на дате отсечки, веса — по бэктесту до неё."""
    from .stack import _errors, combine, origin_regimes, weights_as_of

    st = cfg["stack"]
    members = [m for m in st["candidates"] if m in set(records["model"])]
    for m in members:
        if m not in ctx.cache:
            ctx.cache[m] = np.asarray(build_model(m, cfg).predict(ctx), dtype=float)
    groups = [tuple(g) for g in st["groups"]]
    origins = sorted(set(records["origin"].unique()) | {ctx.origin})
    regimes = origin_regimes(ctx.history, ctx.target, origins)
    w = weights_as_of(_errors(records), members, ctx.origin, ctx.horizon, method=method, groups=groups,
                      min_origins=st["min_origins"], regimes=regimes, current=regimes.get(ctx.origin))
    ctx.cache["_weights"] = w
    return combine({m: ctx.cache[m] for m in members}, w, groups)


def make_forecast(panel: pd.DataFrame, cfg: dict, model_name: str, origin, target: str,
                  qtable: pd.DataFrame | None = None, records: pd.DataFrame | None = None) -> tuple[pd.DataFrame, float]:
    H = cfg["horizon"]
    origin = pd.Timestamp(origin)
    ctx = Context(history_until(panel, origin), target, origin, H)
    if model_name.startswith("ens_") and model_name[4:] in cfg.get("stack", {}).get("methods", []):
        if records is None:
            raise ValueError(f"{model_name}: нужны записи бэктеста (сначала python run.py backtest)")
        f = stack_forecast(ctx, cfg, model_name[4:], records)
    else:
        f = np.asarray(build_model(model_name, cfg).predict(ctx), dtype=float)
    y = ctx.y()
    last = float(y.iloc[-1])

    q = qtable if qtable is not None else random_walk_quantiles(y, H, cfg["forecast"]["interval_levels"])
    if cfg["forecast"].get("interval_scale") == "china_vol" and records is not None:
        from .intervals import china_vol, scaled_quantiles

        vol = china_vol(panel.loc[:origin], cfg.get("group_ids", {}).get("china_external", []))
        qs = scaled_quantiles(records, model_name, vol, float(vol.loc[:origin].iloc[-1]), cfg["forecast"]["interval_levels"])
        q = qs if qs is not None else q
    iv = apply_intervals(f, q)
    df = pd.DataFrame({"week_start": horizon_weeks(origin, H), "horizon": np.arange(1, H + 1), "forecast": f})
    for c in iv.columns:
        df[c] = iv[c].to_numpy()
    st = cfg["strategy"]
    # Стратегию можно строить по другой модели, чем точечный прогноз (см. config.yaml: strategy.model)
    sm = st.get("model") or model_name
    if sm == model_name:
        fs = f
    else:
        if sm not in ctx.cache:
            ctx.cache[sm] = np.asarray(build_model(sm, cfg).predict(ctx), dtype=float)
        fs = ctx.cache[sm]
    df["position"] = positions_from_forecast(fs, last, st["deadband"], st["mode"])
    df["strategy_model"] = sm
    for name, mf in ctx.cache.items():  # прогнозы членов ансамбля — для графиков и отчёта
        if name != model_name and not name.startswith("_"):
            df[f"m_{name}"] = mf
    return df, last


SUBMISSION_SEP = ";"            # формат шаблонов оргов
OBS_WEEKDAY_SHIFT = 4           # цена цели публикуется по пятницам: метка недели = понедельник + 4 дня


def write_submission(df: pd.DataFrame, cfg: dict, out: Path) -> tuple[Path, Path]:
    """Файлы для сдачи в формате оргов: week_start;horizon;forecast;forecast_lower;forecast_upper и week_start;position.

    week_start — пятница недели прогноза (день публикации цены). Если шаблоны оргов лежат по путям из конфига,
    даты берём из них и сверяем со своими. Интервал — уровень forecast.submission_interval (по умолчанию 80%).
    """
    sub = out / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    by_h = df.set_index("horizon")
    level = int(round(100 * cfg["forecast"].get("submission_interval", 0.8)))
    ours = (pd.to_datetime(by_h["week_start"]) + pd.Timedelta(days=OBS_WEEKDAY_SHIFT)).dt.strftime("%Y-%m-%d")
    fc = pd.DataFrame({"week_start": ours.to_numpy(), "horizon": by_h.index.to_numpy(),
                       "forecast": by_h["forecast"].to_numpy(),
                       "forecast_lower": by_h[f"lo_{level}"].to_numpy(), "forecast_upper": by_h[f"hi_{level}"].to_numpy()})
    stg = pd.DataFrame({"week_start": ours.to_numpy(), "position": by_h["position"].astype(int).to_numpy()})

    for path, ours_df in ((cfg["paths"]["forecast_template"], fc), (cfg["paths"]["strategy_template"], stg)):
        tpl_path = resolve(path)
        if tpl_path.exists():
            tpl = pd.read_csv(tpl_path, sep=None, engine="python", encoding="utf-8-sig")  # шаблоны оргов — с BOM
            if list(tpl["week_start"].astype(str)) != list(ours_df["week_start"]):
                warnings.warn(f"Даты в шаблоне {tpl_path.name} не совпадают с нашими — проверьте дату отсечки")
            missing = set(tpl.columns) - set(ours_df.columns)
            if missing:
                warnings.warn(f"В шаблоне {tpl_path.name} есть колонки, которых мы не заполняем: {sorted(missing)}")

    fc_path, st_out = sub / "forecast.csv", sub / "strategy.csv"
    fc.round(6).to_csv(fc_path, index=False, sep=SUBMISSION_SEP)
    stg.to_csv(st_out, index=False, sep=SUBMISSION_SEP)
    return fc_path, st_out


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def _md5(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_run_meta(cfg: dict, out: Path, synthetic: bool, **extra) -> Path:
    """Что, чем и на каких данных посчитано — для воспроизводимости."""
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "data_file": str(data_file(cfg, synthetic)),
        "data_md5": _md5(data_file(cfg, synthetic)),
        "config": cfg,
        **extra,
    }
    path = out / "run_meta.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path
