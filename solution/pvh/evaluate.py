"""Бэктест со скользящей датой прогноза, метрики, стратегия, интервалы и файлы сдачи."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from .data import actuals_after, history_until, horizon_weeks
from .models import Context, build_model


# ------------------------------------------------------------------ метрики и стратегия

def smape(actual, forecast) -> float:
    """sMAPE в процентах (как в ТЗ); пропуски в факте пропускаем."""
    a, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    m = ~(np.isnan(a) | np.isnan(f))
    a, f = a[m], f[m]
    if a.size == 0:
        return float("nan")
    return float(100.0 * np.mean(2.0 * np.abs(f - a) / (np.abs(a) + np.abs(f))))


def positions_from_forecast(forecast, last_value: float) -> np.ndarray:
    """Позиция на неделю t = знак шага прогноза: f[t] выше f[t−1] → +1, ниже → −1 (f[0] — последняя цена)."""
    f = np.asarray(forecast, dtype=float)
    ref = np.concatenate([[last_value], f[:-1]])
    return np.sign(f / ref - 1.0).astype(int)


def pnl_and_drawdown(positions, actual, last_value: float) -> tuple[float, float]:
    """P&L = Σ позиция × (цена_t − цена_{t−1}) и максимальная просадка, обе — в % от последней цены."""
    a = pd.Series(np.asarray(actual, dtype=float)).ffill().fillna(last_value).to_numpy()
    prev = np.concatenate([[last_value], a[:-1]])
    pnl = np.cumsum(np.asarray(positions, dtype=float) * (a - prev))
    peak = np.maximum.accumulate(np.concatenate([[0.0], pnl]))[1:]
    return float(100.0 * pnl[-1] / last_value), float(100.0 * np.max(peak - pnl) / last_value)


# ------------------------------------------------------------------ бэктест

def make_origins(panel: pd.DataFrame, target: str, horizon: int, first_origin, step_weeks: int,
                 min_history_weeks: int) -> list[pd.Timestamp]:
    """Даты прогноза, для которых известен весь горизонт. Шагаем назад от самой свежей."""
    s = panel[target]
    start = max(s.first_valid_index() + pd.Timedelta(weeks=min_history_weeks), pd.Timestamp(first_origin))
    o, origins = s.last_valid_index() - pd.Timedelta(weeks=horizon), []
    while o >= start:
        origins.append(o)
        o -= pd.Timedelta(weeks=step_weeks)
    return origins[::-1]


def _one_origin(panel, target, models, o, horizon) -> list[pd.DataFrame]:
    ctx = Context(history_until(panel, o), target, o, horizon)
    actual = actuals_after(panel, target, o, horizon)
    weeks, last = horizon_weeks(o, horizon), float(ctx.y().iloc[-1])
    out = []
    for name, model in models.items():
        f = np.asarray(model.predict(ctx), dtype=float)
        ctx.cache[name] = f
        out.append(pd.DataFrame({"model": name, "origin": o, "h": np.arange(1, horizon + 1), "week_start": weeks,
                                 "forecast": f, "actual": actual, "last_value": last}))
    return out


def run_backtest(panel: pd.DataFrame, target: str, model_names, cfg: dict, origins, horizon: int,
                 n_jobs: int = 4) -> pd.DataFrame:
    """Длинная таблица model, origin, h, week_start, forecast, actual, last_value. Даты независимы — параллельно."""
    from joblib import Parallel, delayed, parallel_config

    models = {name: build_model(name, cfg) for name in model_names}
    t0 = time.time()
    with warnings.catch_warnings(), parallel_config(backend="loky", inner_max_num_threads=1):
        warnings.simplefilter("ignore")
        parts = Parallel(n_jobs=n_jobs)(delayed(_one_origin)(panel, target, models, o, horizon) for o in origins)
    print(f"  {len(origins)} дат прогноза за {time.time() - t0:.0f} c", flush=True)
    return pd.concat([r for part in parts for r in part], ignore_index=True)


def summary(records: pd.DataFrame, split: str = "2024-01-01") -> pd.DataFrame:
    """Сводка по моделям: sMAPE (весь период и по периодам), отрыв от naive, P&L и просадка против buy & hold."""
    rows = []
    for (model, origin), g in records.groupby(["model", "origin"], sort=False):
        g = g.sort_values("h")
        f, a, last = g["forecast"].to_numpy(), g["actual"].to_numpy(), float(g["last_value"].iloc[0])
        pnl, dd = pnl_and_drawdown(positions_from_forecast(f, last), a, last)
        bh, bh_dd = pnl_and_drawdown(np.ones(len(a)), a, last)
        rows.append({"model": model, "origin": origin, "smape": smape(a, f), "smape_h1": smape(a[:1], f[:1]),
                     "smape_h4": smape(a[3:4], f[3:4]), "smape_h13": smape(a[12:13], f[12:13]),
                     "pnl": pnl, "dd": dd, "bh": bh, "bh_dd": bh_dd})
    po = pd.DataFrame(rows)
    po["gap"] = po["origin"].map(po[po["model"] == "naive"].set_index("origin")["smape"]) - po["smape"]
    po["period"] = np.where(po["origin"] < pd.Timestamp(split), "2017–2023", "2024–2026")

    def agg(g):
        return pd.Series({"sMAPE, %": g["smape"].mean(), "h1": g["smape_h1"].mean(), "h4": g["smape_h4"].mean(),
                          "h13": g["smape_h13"].mean(), "отрыв от naive, п.п.": g["gap"].mean(),
                          "лучше naive, % дат": 100 * (g["gap"] > 0).mean(), "P&L, %": g["pnl"].mean(),
                          "просадка, %": g["dd"].mean(), "buy&hold P&L, %": g["bh"].mean(),
                          "buy&hold просадка, %": g["bh_dd"].mean(), "дат": len(g)})
    out = pd.concat({"2017–2026": po.groupby("model").apply(agg),
                     **{p: g.groupby("model").apply(agg) for p, g in po.groupby("period")}})
    return out.rename_axis(["период", "модель"])


# ------------------------------------------------------------------ интервалы

def china_vol(panel: pd.DataFrame, leaders, window: int = 13) -> pd.Series:
    """Волатильность Китая: std недельных лог-изменений индекса Китая за window недель (только прошлое)."""
    c = pd.concat([np.log(panel[x].where(panel[x] > 0)).ffill(limit=2) for x in leaders], axis=1).mean(axis=1, skipna=False)
    return c.diff().rolling(window, min_periods=window // 2 + 1).std()


def interval_quantiles(records: pd.DataFrame, model: str, scale: pd.Series, scale_now: float, levels=(0.8, 0.95)):
    """Квантили лог-ошибок бэктеста по горизонтам, нормированных на волатильность Китая на дату прогноза,
    × текущая волатильность: в спокойном рынке интервал уже, в турбулентном — шире."""
    r = records[records["model"] == model].dropna(subset=["actual", "forecast"])
    r = r[(r["actual"] > 0) & (r["forecast"] > 0)]
    s = scale.reindex(pd.to_datetime(r["origin"])).to_numpy()
    ok = np.isfinite(s) & (s > 0)
    r = r[ok]
    z = np.log(r["actual"] / r["forecast"]).to_numpy() / s[ok]
    out = {}
    for lv in levels:
        p = int(round(lv * 100))
        q = pd.Series(z).groupby(r["h"].to_numpy()).quantile([(1 - lv) / 2, (1 + lv) / 2]).unstack()
        out[f"lo_{p}"] = (q.iloc[:, 0] * scale_now).cummin()      # ширина не сужается с горизонтом
        out[f"hi_{p}"] = (q.iloc[:, 1] * scale_now).cummax()
    return pd.DataFrame(out).rename_axis("h")


# ------------------------------------------------------------------ файлы сдачи

def write_submission(df: pd.DataFrame, out_dir, level: int = 80, weekday_shift: int = 4):
    """Формат оргов: week_start;horizon;forecast;forecast_lower;forecast_upper и week_start;position.
    week_start — пятница недели прогноза (цена Достыка публикуется по пятницам): понедельник + 4 дня."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weeks = (pd.to_datetime(df["week_start"]) + pd.Timedelta(days=weekday_shift)).dt.strftime("%Y-%m-%d")
    fc = pd.DataFrame({"week_start": weeks, "horizon": df["horizon"], "forecast": df["forecast"],
                       "forecast_lower": df[f"lo_{level}"], "forecast_upper": df[f"hi_{level}"]})
    st = pd.DataFrame({"week_start": weeks, "position": df["position"].astype(int)})
    fc.round(6).to_csv(out_dir / "forecast.csv", index=False, sep=";")
    st.to_csv(out_dir / "strategy.csv", index=False, sep=";")
    return out_dir / "forecast.csv", out_dir / "strategy.csv"
