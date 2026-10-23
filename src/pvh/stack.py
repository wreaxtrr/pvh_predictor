"""Ансамбли с весами по группам горизонтов — подбор только на прошлом.

На дате отсечки o веса считаются по прошлым датам o', для которых к моменту o уже известен
весь путь (o' + horizon недель <= o). Так в бэктесте мы видим качество самой процедуры
подбора, а не уже выбранного задним числом ансамбля. Для боевого прогноза — те же правила:
веса по всем датам бэктеста.

Методы:
  equal  — все члены с равным весом (контроль: часто обыгрывает «умные» веса);
  topk   — в каждой группе горизонтов k лучших по прошлому sMAPE, поровну;
  inv    — веса ∝ 1 / sMAPE², наполовину стянутые к равным (иначе шум прошлого = уверенность);
  regime — как inv, но по прошлым датам с тем же режимом рынка (штиль / турбулентность).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_GROUPS = ((1, 2), (3, 4, 5, 6), (7, 8, 9, 10, 11, 12, 13))


def _group_of(h: int, groups) -> int:
    for i, g in enumerate(groups):
        if h in g:
            return i
    return len(groups) - 1


def origin_regimes(panel: pd.DataFrame, target: str, origins, window: int = 13, q: float = 0.7) -> pd.Series:
    """Режим на каждую дату отсечки: «turbulent», если волатильность цели за window недель выше
    q-квантиля её же истории до этой даты, иначе «calm». Только прошлое."""
    lp = np.log(panel[target].where(panel[target] > 0)).ffill(limit=4)
    vol = lp.diff().rolling(window, min_periods=window // 2).std()
    out = {}
    for o in origins:
        v = vol.loc[:o].dropna()
        if len(v) < 52:
            out[o] = "calm"
            continue
        out[pd.Timestamp(o)] = "turbulent" if v.iloc[-1] > v.quantile(q) else "calm"
    return pd.Series(out)


def _errors(records: pd.DataFrame) -> pd.DataFrame:
    r = records.dropna(subset=["forecast", "actual"])
    e = 200.0 * (r["forecast"] - r["actual"]).abs() / (r["forecast"].abs() + r["actual"].abs())
    return r[["model", "origin", "h"]].assign(err=e.to_numpy())


def weights_as_of(errors: pd.DataFrame, members, as_of, horizon: int, method: str = "inv", groups=DEFAULT_GROUPS,
                  k: int = 3, shrink: float = 0.5, min_origins: int = 26, lookback_weeks: int | None = None,
                  regimes: pd.Series | None = None, current: str | None = None) -> pd.DataFrame:
    """Таблица весов: индекс — группа горизонтов, колонки — члены. Сумма по строке = 1."""
    members = list(members)
    eq = pd.DataFrame(1.0 / len(members), index=range(len(groups)), columns=members)
    if method == "equal":
        return eq
    known = errors["origin"] + pd.Timedelta(weeks=horizon) <= pd.Timestamp(as_of)
    if lookback_weeks:
        known &= errors["origin"] >= pd.Timestamp(as_of) - pd.Timedelta(weeks=lookback_weeks)
    past = errors[known & errors["model"].isin(members)]
    # честное сравнение — только по датам, где посчитались все члены
    full = past.groupby("origin")["model"].nunique()
    past = past[past["origin"].isin(full.index[full == len(members)])]
    if past["origin"].nunique() < min_origins:
        return eq
    if method == "regime" and regimes is not None and current is not None:
        same = past[past["origin"].map(regimes) == current]
        if same["origin"].nunique() >= max(8, min_origins // 2):     # мало похожих дат — берём всю историю
            past = same
    past = past.assign(g=past["h"].map(lambda h: _group_of(h, groups)))
    score = past.groupby(["g", "model"])["err"].mean().unstack("model").reindex(columns=members)
    w = eq.copy()
    for g in score.index:
        s = score.loc[g]
        if method == "topk":
            best = s.nsmallest(min(k, len(members))).index
            w.loc[g] = 0.0
            w.loc[g, best] = 1.0 / len(best)
        elif method in ("inv", "regime"):
            raw = 1.0 / s ** 2
            raw = raw / raw.sum()
            w.loc[g] = (1 - shrink) * raw + shrink * eq.loc[g]
        else:
            raise ValueError(f"Неизвестный метод: {method}")
    return w


def combine(forecasts: dict[str, np.ndarray], weights: pd.DataFrame, groups=DEFAULT_GROUPS) -> np.ndarray:
    """Взвешенное геометрическое среднее; веса между соседними группами не прыгают — сглаживаем по h."""
    members = [m for m in weights.columns if m in forecasts and np.all(np.isfinite(forecasts[m]))
               and np.all(forecasts[m] > 0)]
    H = len(next(iter(forecasts.values())))
    W = np.array([[weights.loc[_group_of(h, groups), m] for m in members] for h in range(1, H + 1)])
    # скользящее среднее весов по горизонтам (окно 3) — иначе на границе групп прогноз «ступенькой»
    # дёргается, а стратегия читает это как сигнал
    if H >= 3:
        Wp = np.vstack([W[:1], W, W[-1:]])
        W = (Wp[:-2] + Wp[1:-1] + Wp[2:]) / 3
    W = W / W.sum(axis=1, keepdims=True)
    L = np.vstack([np.log(forecasts[m]) for m in members]).T
    return np.exp((L * W).sum(axis=1))


def stack_backtest(records: pd.DataFrame, name: str, members, horizon: int, regimes: pd.Series | None = None,
                   **kw) -> pd.DataFrame:
    """Записи ансамбля для каждой даты бэктеста (веса — только по прошлому этой даты)."""
    errs = _errors(records)
    rec = records[records["model"].isin(members)]
    out = []
    for o, g in rec.groupby("origin"):
        fc = {m: gm.sort_values("h")["forecast"].to_numpy() for m, gm in g.groupby("model")}
        if len(fc) < len(members):
            continue
        cur = regimes.get(pd.Timestamp(o)) if regimes is not None else None
        w = weights_as_of(errs, members, o, horizon, regimes=regimes, current=cur, **kw)
        base = g[g["model"] == members[0]].sort_values("h")
        out.append(base.assign(model=name, forecast=combine(fc, w)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=records.columns)
