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
from .data import history_until, horizon_weeks, read_long, weekly_panel
from .intervals import apply_intervals, random_walk_quantiles
from .models import Context, build_model
from .strategy import positions_from_forecast


def data_file(cfg: dict, synthetic: bool) -> Path:
    return resolve(cfg["paths"]["synthetic_csv" if synthetic else "long_csv"])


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
    panel = weekly_panel(long, cfg["weekly"]["agg"])
    if not synthetic:  # внешние ряды (фьючерсы DCE, макро, валюты) — колонками панели, той же недельной сеткой
        from .external.futures import weekly_series
        from .external.markets import weekly_external

        m = cfg.get("models", {})
        paths = [resolve(m[k]) if m.get(k) else None for k in ("futures_main", "futures_curve")]
        for ext in (weekly_series(*paths, panel.index),
                    weekly_external(resolve(m["external"]) if m.get("external") else None, panel.index)):
            panel = panel.join(ext[[c for c in ext.columns if c not in panel.columns]])
    return long, panel


def output_dir(cfg: dict, synthetic: bool) -> Path:
    d = resolve(cfg["paths"]["outputs"])
    if synthetic:  # чтобы прогноз по синтетике случайно не уехал в сдачу
        d = d / "synthetic"
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_forecast(panel: pd.DataFrame, cfg: dict, model_name: str, origin, target: str,
                  qtable: pd.DataFrame | None = None) -> tuple[pd.DataFrame, float]:
    H = cfg["horizon"]
    origin = pd.Timestamp(origin)
    ctx = Context(history_until(panel, origin), target, origin, H)
    f = np.asarray(build_model(model_name, cfg).predict(ctx), dtype=float)
    y = ctx.y()
    last = float(y.iloc[-1])

    q = qtable if qtable is not None else random_walk_quantiles(y, H, cfg["forecast"]["interval_levels"])
    iv = apply_intervals(f, q)
    df = pd.DataFrame({"week_start": horizon_weeks(origin, H), "horizon": np.arange(1, H + 1), "forecast": f})
    for c in iv.columns:
        df[c] = iv[c].to_numpy()
    st = cfg["strategy"]
    df["position"] = positions_from_forecast(f, last, st["deadband"], st["mode"])
    for name, mf in ctx.cache.items():  # прогнозы членов ансамбля — для графиков и отчёта
        if name != model_name:
            df[f"m_{name}"] = mf
    return df, last


def _fmt_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def write_submission(df: pd.DataFrame, cfg: dict, out: Path) -> tuple[Path, Path]:
    """Файлы для сдачи. Если есть шаблоны оргов — заполняем их (даты и горизонты берём из шаблона)."""
    sub = out / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    by_h = df.set_index("horizon")

    tpl_path = resolve(cfg["paths"]["forecast_template"])
    if tpl_path.exists():
        fc = pd.read_csv(tpl_path)
        fc["forecast"] = by_h["forecast"].reindex(fc["horizon"]).to_numpy()
        ours = by_h["week_start"].reindex(fc["horizon"]).to_numpy()
        if not np.array_equal(pd.to_datetime(fc["week_start"]).to_numpy(), ours):
            warnings.warn("week_start в шаблоне не совпадает с origin + 7·h — проверьте, что такое origin у оргов!")
        if fc["forecast"].isna().any():
            warnings.warn("В шаблоне есть горизонты, для которых нет прогноза")
    else:
        fc = df[["week_start", "horizon", "forecast"]].copy()
        fc["week_start"] = _fmt_dates(fc["week_start"])

    st_path = resolve(cfg["paths"]["strategy_template"])
    if st_path.exists():
        stg = pd.read_csv(st_path)
        pos = df.set_index("week_start")["position"]
        stg["position"] = pos.reindex(pd.to_datetime(stg["week_start"])).to_numpy()
        if stg["position"].isna().any():
            warnings.warn("Даты шаблона стратегии не совпали с прогнозом — заполняю по порядку")
            stg["position"] = df["position"].to_numpy()[: len(stg)]
        stg["position"] = stg["position"].astype(int)
    else:
        stg = df[["week_start", "position"]].copy()
        stg["week_start"] = _fmt_dates(stg["week_start"])

    fc_path, st_out = sub / "forecast.csv", sub / "strategy.csv"
    fc.to_csv(fc_path, index=False)
    stg.to_csv(st_out, index=False)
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
