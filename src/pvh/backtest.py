"""Бэктест со скользящей датой отсечки (rolling origin).

Оценка у оргов — одна траектория с одной даты, это лотерея. Модель выбираем по среднему
на десятках дат отсечки, а не по одной.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from .data import actuals_after, history_until, horizon_weeks
from .metrics import pnl_report, smape, smape_at
from .models import Context, build_model
from .strategy import positions_from_forecast


def make_origins(panel: pd.DataFrame, target: str, horizon: int, first_origin=None, step_weeks: int = 4,
                 min_history_weeks: int = 52, last_origin=None) -> list[pd.Timestamp]:
    """Даты отсечки, для которых известен весь горизонт. Шагаем назад от самой свежей."""
    s = panel[target]
    start = s.first_valid_index() + pd.Timedelta(weeks=min_history_weeks)
    if first_origin is not None:
        start = max(start, pd.Timestamp(first_origin))
    end = s.last_valid_index() - pd.Timedelta(weeks=horizon)
    if last_origin is not None:
        end = min(end, pd.Timestamp(last_origin))
    origins = []
    o = end
    while o >= start:
        origins.append(o)
        o -= pd.Timedelta(weeks=step_weeks)
    return origins[::-1]


def _one_origin(panel, target, models, o, horizon) -> list[pd.DataFrame]:
    ctx = Context(history_until(panel, o), target, o, horizon)
    actual = actuals_after(panel, target, o, horizon)
    weeks = horizon_weeks(o, horizon)
    last = float(ctx.y().iloc[-1])
    out = []
    for name, model in models.items():
        try:
            f = np.asarray(model.predict(ctx), dtype=float)
        except Exception as e:
            warnings.warn(f"{name} упала на {o.date()}: {e}")
            f = np.full(horizon, np.nan)
        ctx.cache[name] = f
        out.append(pd.DataFrame({
            "model": name, "origin": o, "h": np.arange(1, horizon + 1), "week_start": weeks,
            "forecast": f, "actual": actual, "last_value": last,
        }))
    return out


def run_backtest(panel: pd.DataFrame, target: str, model_names: list[str], cfg: dict, origins, horizon: int,
                 verbose: bool = True, n_jobs: int | None = None) -> pd.DataFrame:
    """Длинная таблица: model, origin, h, week_start, forecast, actual, last_value.

    Даты отсечки независимы друг от друга, поэтому считаются параллельно (n_jobs из config.backtest).
    """
    models = {}
    for name in model_names:
        try:
            models[name] = build_model(name, cfg)
        except Exception as e:  # например, нет файла с фьючерсами
            warnings.warn(f"Пропускаю модель {name}: {e}")

    n_jobs = n_jobs if n_jobs is not None else cfg.get("backtest", {}).get("n_jobs", 1)
    t0 = time.time()
    if n_jobs == 1 or len(origins) < 4:
        records = []
        for i, o in enumerate(origins, 1):
            records += _one_origin(panel, target, models, o, horizon)
            if verbose:
                print(f"  [{i}/{len(origins)}] origin {o.date()}  ({time.time() - t0:.0f} c)", flush=True)
    else:
        from joblib import Parallel, delayed, parallel_config

        # По одному потоку внутри процесса: иначе LightGBM/BLAS в каждом процессе занимают все ядра,
        # потоки толкаются и бэктест идёт в разы медленнее.
        with parallel_config(backend="loky", inner_max_num_threads=1):
            parts = Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
                delayed(_one_origin)(panel, target, models, o, horizon) for o in origins)
        records = [r for part in parts for r in part]
        if verbose:
            print(f"  {len(origins)} дат отсечки за {time.time() - t0:.0f} c", flush=True)
    return pd.concat(records, ignore_index=True)


def per_origin_metrics(records: pd.DataFrame, deadband: float = 0.0, mode: str = "step") -> pd.DataFrame:
    rows = []
    for (model, origin), g in records.groupby(["model", "origin"], sort=False):
        g = g.sort_values("h")
        f, a, last = g["forecast"].to_numpy(), g["actual"].to_numpy(), float(g["last_value"].iloc[0])
        row = {"model": model, "origin": origin, "smape": smape(a, f), **smape_at(a, f)}
        if np.all(np.isfinite(f)):
            row.update(pnl_report(positions_from_forecast(f, last, deadband, mode), a, last))
        rows.append(row)
    return pd.DataFrame(rows)


def leaderboard(per_origin: pd.DataFrame, baseline: str = "naive", recent_share: float = 0.25) -> pd.DataFrame:
    po = per_origin.copy()
    cols = ["smape", "smape_h1", "smape_h4", "smape_h13", "pnl_pct", "pnl_buy_hold_pct", "pnl_oracle_pct"]
    cols = [c for c in cols if c in po.columns]
    lb = po.groupby("model")[cols].mean()
    lb["smape_median"] = po.groupby("model")["smape"].median()
    lb["smape_std"] = po.groupby("model")["smape"].std()

    origins = sorted(po["origin"].unique())
    recent = origins[-max(1, int(len(origins) * recent_share)):]
    lb["smape_recent"] = po[po["origin"].isin(recent)].groupby("model")["smape"].mean()

    if baseline in set(po["model"]):
        base = po[po["model"] == baseline].set_index("origin")["smape"]
        po["beats_base"] = po["smape"].to_numpy() < base.reindex(po["origin"]).to_numpy()
        lb[f"beats_{baseline}_share"] = po.groupby("model")["beats_base"].mean()
    lb["n_origins"] = po.groupby("model")["smape"].count()
    return lb.sort_values("smape").round(3)
