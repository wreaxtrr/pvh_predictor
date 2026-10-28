"""Сравнение прогнозов с тем, что произошло после отсечки (косвенно).

Факта по Достыку после отсечки нет, поэтому сравниваем с «оценкой Достыка»: связь Достыка с китайским фьючерсом ПВХ
(лаг 1 неделя) и разрывом к нему оценена ТОЛЬКО на данных до отсечки и применена к реальному пути фьючерса после неё.
Данные после отсечки лежат в research/after_cutoff/data и в обучение моделей не попадают — только в сравнение.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import week_start


def weekly_after(path_dir, symbol_file="futures_V0.csv", series="fut_V0_close", fx_file="fx.csv") -> pd.Series:
    """Фьючерс ПВХ в долларах по неделям (понедельник недели, последнее значение недели)."""
    f = pd.read_csv(f"{path_dir}/{symbol_file}", parse_dates=["date"])
    f = f[f["series"] == series].set_index("date")["value"]
    fx = pd.read_csv(f"{path_dir}/{fx_file}", parse_dates=["date"]).set_index("date")["value"]
    usd = (f / fx.reindex(f.index).ffill()).dropna()
    return usd.groupby(week_start(usd.index.to_series())).last()


def weekly_brent(path_dir) -> pd.Series:
    b = pd.read_csv(f"{path_dir}/brent.csv", parse_dates=["date"]).set_index("date")["value"]
    return b.groupby(week_start(b.index.to_series())).mean()


def _design(d, c, t, h, with_gap, gap_dev, oil=None):
    """Признаки оценки: изменение Китая за h−1 недель (Достык идёт за ним с лагом неделю) [+ разрыв на t]
    [+ изменение нефти за h−1 недель]."""
    x = [c[t + h - 1] - c[t]] if h > 1 else [0.0]
    if with_gap:
        x.append(gap_dev[t])
    if oil is not None:
        x.append(oil[t + h - 1] - oil[t] if h > 1 else 0.0)
    return x


def _gap_dev(dv, cv, window):
    gap = pd.Series(dv - cv)
    return (gap - gap.rolling(window, min_periods=window // 2).mean()).to_numpy()


def fit_proxy(d: pd.Series, c: pd.Series, H: int = 13, with_gap: bool = True, until: int | None = None, window: int = 52,
              oil: pd.Series | None = None):
    """Коэффициенты связи «изменение Достыка за h ← изменение Китая за h−1 [+ разрыв] [+ нефть]» по строкам t + h ≤ until."""
    dv, cv = d.to_numpy(), c.to_numpy()
    ov = None if oil is None else oil.to_numpy()
    gdev = _gap_dev(dv, cv, window)
    n = len(dv) if until is None else until + 1
    betas = {}
    for h in range(1, H + 1):
        X, Y = [], []
        for t in range(n - h):
            x = _design(dv, cv, t, h, with_gap, gdev, ov)
            y = dv[t + h] - dv[t]
            if np.isfinite(x).all() and np.isfinite(y):
                X.append(x)
                Y.append(y)
        k = 1 + with_gap + (oil is not None)
        X, Y = np.array(X).reshape(-1, k), np.array(Y)
        betas[h] = np.linalg.lstsq(X, Y, rcond=None)[0] if len(Y) > 30 else np.zeros(k)
    return betas, gdev


def proxy_path(d: pd.Series, c: pd.Series, t0: int, betas: dict, gdev, with_gap: bool = True, H: int = 13,
               oil: pd.Series | None = None) -> np.ndarray:
    dv, cv = d.to_numpy(), c.to_numpy()
    ov = None if oil is None else oil.to_numpy()
    out = np.full(H, np.nan)
    for h in range(1, H + 1):
        j = t0 + h - 1
        if j < len(cv) and np.isfinite(cv[j]) and (ov is None or np.isfinite(ov[j])):
            x = np.array(_design(dv, cv, t0, h, with_gap, gdev, ov))
            out[h - 1] = np.exp(dv[t0] + float(x @ betas[h]))
    return out


def smape(a, f) -> float:
    a, f = np.asarray(a, float), np.asarray(f, float)
    m = np.isfinite(a) & np.isfinite(f)
    return float(np.mean(200 * np.abs(f[m] - a[m]) / (np.abs(f[m]) + np.abs(a[m]))))


def china_index_after(path_dir) -> pd.Series:
    """Индекс Китая как в моделях: среднее логарифмов спота 100ppi и фьючерса DCE в долларах, по неделям."""
    fx = pd.read_csv(f"{path_dir}/fx.csv", parse_dates=["date"]).set_index("date")["value"]
    parts = []
    for file, series in (("futures_V0.csv", "fut_V0_close"), ("spot_100ppi.csv", "spot_V_spot")):
        s = pd.read_csv(f"{path_dir}/{file}", parse_dates=["date"])
        s = s[s["series"] == series].set_index("date")["value"]
        usd = (s / fx.reindex(s.index).ffill()).dropna()
        parts.append(np.log(usd.groupby(week_start(usd.index.to_series())).last()))
    return pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def brent_after(path_dir) -> pd.Series:
    """Лог Brent по неделям (FRED, среднее за неделю)."""
    return np.log(weekly_brent(path_dir))


def build_inputs(cfg: dict, hist: pd.DataFrame, after_dir) -> dict:
    """Ряды до и после отсечки на одной недельной сетке: лог Достыка (только до отсечки), индекс Китая и нефть.
    После отсечки уровни сшиты по неделе отсечки (свежие данные дают только изменения)."""
    T, origin = cfg["target"], pd.Timestamp(cfg["origin"])
    ext, oil_col = cfg["group_ids"]["china_external"], cfg["group_ids"]["oil"][0]
    c_before = pd.concat([np.log(hist[x].where(hist[x] > 0)) for x in ext], axis=1).mean(axis=1, skipna=False).ffill(limit=2)
    o_before = np.log(hist[oil_col].where(hist[oil_col] > 0)).ffill(limit=2)
    c_after, o_after = china_index_after(after_dir), brent_after(after_dir)
    after_idx = c_after.index[c_after.index > origin]
    idx = hist.index.union(after_idx)
    c = c_before.reindex(idx)
    c.loc[after_idx] = c_after.loc[after_idx] + (c_before.loc[origin] - c_after.loc[origin])
    o = o_before.reindex(idx)
    o_ref = o_after.reindex(hist.index).loc[:origin].dropna().iloc[-8:]
    shift_o = float((o_before.reindex(o_ref.index) - o_ref).mean())
    o.loc[after_idx] = o_after.reindex(after_idx).ffill(limit=2) + shift_o
    d = np.log(hist[T].where(hist[T] > 0)).interpolate(limit_area="inside", limit=4).reindex(idx)
    t0 = idx.get_loc(hist[T].last_valid_index())
    return {"idx": idx, "d": d, "c": c, "o": o, "t0": t0, "c_before": c_before, "o_before": o_before,
            "c_after": c_after, "o_after": o_after}


VARIANTS = {"только Китай": dict(with_gap=False, oil=False), "Китай + разрыв (основная)": dict(with_gap=True, oil=False),
            "Китай + разрыв + нефть": dict(with_gap=True, oil=True)}


def proxies_now(inp: dict, H: int = 13) -> dict:
    out = {}
    for name, v in VARIANTS.items():
        oil = inp["o"] if v["oil"] else None
        b, g = fit_proxy(inp["d"], inp["c"], H, v["with_gap"], until=inp["t0"], oil=oil)
        out[name] = (proxy_path(inp["d"], inp["c"], inp["t0"], b, g, v["with_gap"], H, oil), b)
    return out


def proxy_backtest(hist: pd.DataFrame, target: str, origins, c_before: pd.Series, o_before: pd.Series, H: int = 13) -> dict:
    """Та же оценка на истории: на каждой дате бэктеста связь — по прошлому, путь Китая (и нефти) — фактический."""
    from .autolab import DirectEngine

    eng = DirectEngine(hist, target, origins, H)
    cb, ob = c_before.reindex(hist.index), o_before.reindex(hist.index)
    out = {}
    for name, v in VARIANTS.items():
        P = np.full((len(eng.origins), H), np.nan)
        oil = ob if v["oil"] else None
        for i, t0 in enumerate(eng.t0):
            if eng.gap[i] == 0:
                b, g = fit_proxy(eng.d, cb, H, v["with_gap"], until=t0, oil=oil)
                P[i] = proxy_path(eng.d, cb, t0, b, g, v["with_gap"], H, oil)
        out[name] = P
    return out


def model_forecasts(panel: pd.DataFrame, cfg: dict, records: pd.DataFrame, models) -> dict:
    """Прогнозы моделей на дату отсечки — только данные до отсечки (как в сдаче)."""
    from .data import history_until
    from .models import Context, build_model
    from .pipeline import make_forecast

    hist = history_until(panel, cfg["origin"])
    ctx = Context(hist, cfg["target"], cfg["origin"], cfg["horizon"])
    out = {}
    for m in models:
        try:
            if m.startswith("ens_") or m == cfg["forecast"]["model"]:
                df, _ = make_forecast(panel, cfg, m, cfg["origin"], cfg["target"], None, records)
                out[m] = df["forecast"].to_numpy()
            else:
                out[m] = np.asarray(build_model(m, cfg).predict(ctx), dtype=float)
        except Exception as e:  # noqa: BLE001 — одна модель не должна ронять сравнение
            print(f"{m}: {e}")
    return out


def strategy_pnl(positions, path, last) -> tuple[float, float]:
    """P&L (%) и максимальная просадка (%) позиций по пути цены."""
    r = np.diff(np.log(np.concatenate([[last], np.asarray(path, float)])))
    eq = np.exp(np.cumsum(np.asarray(positions) * r))
    dd = float((eq / np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:] - 1).min())
    return 100 * (eq[-1] - 1), 100 * min(dd, 0.0)
