"""Direct-модели «признаки на дату t → лог-изменение цены через h недель».

Одна схема покрывает индикаторы трейдинга, тех. анализ, догоняние Китая, себестоимость,
откат после шока и AR-X: меняется только функция признаков. На каждый горизонт h — своя
Ridge-регрессия без свободного члена (свободный член = средний исторический дрейф, его
переносить в будущее опасно). Признаки стандартизуются, сила регуляризации пропорциональна
числу строк, поэтому слабый признак даёт коэффициент около нуля и модель сама сводится к naive.

Обучение строго на прошлом: строка t попадает в выборку, только если t + h <= origin.
pool — дополнительные ряды ПВХ для обучения (только для признаков, считаемых по самому ряду):
шоков и разворотов на одном Достыке мало, на 40 рядах — десятки.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .base import Context, Forecaster

FeatureFn = Callable[[pd.DataFrame, str], pd.DataFrame]


def log_price(panel: pd.DataFrame, sid: str) -> pd.Series:
    """Лог-цена, известная на каждую неделю (пропуски — последнее известное значение)."""
    s = panel[sid]
    return np.log(s.where(s > 0)).ffill(limit=4)


class DirectLinear(Forecaster):
    def __init__(self, features: FeatureFn, name: str, pool=(), shrink: float = 0.05, winsor: float = 0.01,
                 min_rows: int = 40, halflife: float | None = None, loss: str = "l2", bags: int = 0, seed: int = 0,
                 smooth_h: bool = False):
        self.smooth_h = smooth_h        # сгладить прогноз по горизонтам (скользящее среднее по 3 соседним h)
        self.halflife = halflife        # недель: вес строки = 0.5^(возраст / halflife); None — все равны
        self.loss = loss                # "l2" — Ridge; "huber" — устойчивая к выбросам (IRLS)
        self.bags = bags                # >0: бэггинг по блокам по 26 недель, прогноз — среднее
        self.seed = seed
        self.features = features
        self.name = name
        self.pool = list(pool)
        self.shrink = shrink
        self.winsor = winsor
        self.min_rows = min_rows

    def _series(self, ctx: Context) -> list[str]:
        """pool имеет смысл только для признаков, которые считаются по самому ряду (индикаторы, шоки)."""
        return [ctx.target] + [s for s in self.pool if s in ctx.history.columns and s != ctx.target]

    def coefficients(self, ctx: Context) -> pd.DataFrame:
        """Коэффициенты по горизонтам (в стандартизованных единицах) — для отчёта и SHAP-подобных графиков."""
        return self._fit(ctx)[1]

    def _fit(self, ctx: Context):
        hist = ctx.history
        y_t = ctx.y()
        t_last = y_t.index[-1]
        feats = {sid: self.features(hist, sid) for sid in self._series(ctx)}
        x_now = feats[ctx.target].reindex([t_last])
        cols = list(x_now.columns)
        preds, coefs = {}, {}
        for h in range(1, ctx.horizon + ctx.gap() + 1):
            Xs, ys, ages = [], [], []
            for sid, F in feats.items():
                ly = np.log(hist[sid].where(hist[sid] > 0)).interpolate(limit_area="inside", limit=4)
                y = ly.shift(-h) - ly
                ok = (F.index + pd.Timedelta(weeks=h) <= t_last) & y.notna().to_numpy() & F.notna().all(axis=1).to_numpy()
                if ok.any():
                    Xs.append(F[ok].to_numpy(dtype=float))
                    ys.append(y[ok].to_numpy(dtype=float))
                    ages.append(((t_last - F.index[ok]).days / 7.0).to_numpy())
            if not Xs or x_now.isna().any(axis=None):
                preds[h], coefs[h] = 0.0, np.zeros(len(cols))
                continue
            X, Y = np.vstack(Xs), np.concatenate(ys)
            if len(Y) < self.min_rows:
                preds[h], coefs[h] = 0.0, np.zeros(len(cols))
                continue
            if self.winsor:
                lo, hi = np.quantile(Y, [self.winsor, 1 - self.winsor])
                Y = np.clip(Y, lo, hi)          # шоки не должны в одиночку задавать коэффициенты
            mu, sd = X.mean(axis=0), X.std(axis=0)
            sd[sd == 0] = 1.0
            Z = (X - mu) / sd
            # Ridge без свободного члена: (Z'WZ + λI)^-1 Z'Wy, λ = shrink · (сумма весов)
            age = np.concatenate(ages)
            w = 0.5 ** (age / self.halflife) if self.halflife else np.ones(len(Y))
            z_now = (x_now.to_numpy(dtype=float)[0] - mu) / sd
            if self.bags:
                rng = np.random.default_rng(self.seed + h)
                blocks = (age // 26).astype(int)
                ub = np.unique(blocks)
                bs = []
                for _ in range(self.bags):
                    pick = rng.choice(ub, size=len(ub), replace=True)
                    cnt = np.bincount(np.searchsorted(ub, pick), minlength=len(ub))
                    wb = w * cnt[np.searchsorted(ub, blocks)]
                    bs.append(self._solve(Z, Y, wb))
                beta = np.mean(bs, axis=0)
            else:
                beta = self._solve(Z, Y, w)
            preds[h], coefs[h] = float(z_now @ beta), beta
        return preds, pd.DataFrame(coefs, index=cols).T.rename_axis("h")

    def _solve(self, Z, Y, w) -> np.ndarray:
        """Взвешенный Ridge без свободного члена; loss="huber" — несколько итераций IRLS."""
        lam = self.shrink * w.sum()
        ww = w.copy()
        for _ in range(4 if self.loss == "huber" else 1):
            Zw = Z * ww[:, None]
            beta = np.linalg.solve(Z.T @ Zw + lam * np.eye(Z.shape[1]), Zw.T @ Y)
            if self.loss != "huber":
                break
            r = Y - Z @ beta
            c = 1.345 * (np.median(np.abs(r - np.median(r))) / 0.6745 + 1e-12)
            ww = w * np.minimum(1.0, c / np.maximum(np.abs(r), 1e-12))
        return beta

    def predict(self, ctx: Context) -> np.ndarray:
        y = ctx.y()
        preds, _ = self._fit(ctx)
        gap = ctx.gap()
        path = np.array([preds[h] for h in range(1, ctx.horizon + gap + 1)])
        if self.smooth_h and len(path) >= 3:
            pp = np.concatenate([[0.0], path, [path[-1]]])      # слева — «нулевой горизонт» (изменение 0)
            path = (pp[:-2] + pp[1:-1] + pp[2:]) / 3
        path = path[gap:]
        return float(y.iloc[-1]) * np.exp(path)


# ---------------------------------------------------------------- признаки: индикаторы трейдинга
# Параметры — стандартные учебные значения, заданы заранее и не подбираются по бэктесту.

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def f_momentum(k: int) -> FeatureFn:
    """Импульс: изменение цены за k недель (time-series momentum)."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        return pd.DataFrame({f"mom_{k}": lp - lp.shift(k)})
    return f


def f_ma_cross(fast: int = 4, slow: int = 13) -> FeatureFn:
    def f(panel, sid):
        lp = log_price(panel, sid)
        return pd.DataFrame({"ma_cross": lp.rolling(fast).mean() - lp.rolling(slow).mean()})
    return f


def f_macd(fast: int = 12, slow: int = 26, signal: int = 9) -> FeatureFn:
    def f(panel, sid):
        lp = log_price(panel, sid)
        macd = _ema(lp, fast) - _ema(lp, slow)
        return pd.DataFrame({"macd_hist": macd - _ema(macd, signal)})
    return f


def f_rsi(n: int = 14) -> FeatureFn:
    """RSI по Уайлдеру, центрированный: (RSI − 50) / 50. Классически — сигнал перекупленности (откат)."""
    def f(panel, sid):
        d = log_price(panel, sid).diff()
        up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
        rs = up / dn.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        rsi = rsi.where(dn > 0, 100.0).where(up > 0, rsi.where(dn > 0, 50.0))
        return pd.DataFrame({"rsi_c": (rsi - 50) / 50})
    return f


def f_bollinger(n: int = 20, k: float = 2.0) -> FeatureFn:
    """%b полос Боллинджера, центрированный: 0 — на средней, ±1 — на границах."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        ma, sd = lp.rolling(n).mean(), lp.rolling(n).std()
        return pd.DataFrame({"boll_b": (lp - ma) / (k * sd.replace(0, np.nan))}).fillna({"boll_b": 0.0})
    return f


def f_breakout(n: int = 20) -> FeatureFn:
    """Пробой канала Дончиана: +1 — новый максимум за n недель, −1 — новый минимум, иначе 0."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        hi, lo = lp.shift(1).rolling(n).max(), lp.shift(1).rolling(n).min()
        sig = np.where(lp > hi, 1.0, np.where(lp < lo, -1.0, 0.0))
        return pd.DataFrame({"breakout": pd.Series(sig, index=lp.index).where(hi.notna())})
    return f


# ---------------------------------------------------------------- тех. анализ: тренд и уровни

def f_trend(n: int = 13) -> FeatureFn:
    """Направление и качество тренда: наклон регрессии лог-цены за n недель × R² (× n — изменение за окно)."""
    t = np.arange(n, dtype=float)
    t = t - t.mean()

    def f(panel, sid):
        lp = log_price(panel, sid)
        v = lp.to_numpy(dtype=float)
        out = np.full(len(v), np.nan)
        if len(v) >= n:
            W = np.lib.stride_tricks.sliding_window_view(v, n)
            Wc = W - W.mean(axis=1, keepdims=True)
            b = (Wc @ t) / (t @ t)
            ss = (Wc ** 2).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                r2 = np.where(ss > 0, b ** 2 * (t @ t) / ss, 0.0)
            out[n - 1:] = b * r2 * n
        return pd.DataFrame({"trend_slope_r2": out}, index=lp.index)
    return f


def f_support_resistance(n: int = 52, w: int = 4) -> FeatureFn:
    """Уровни по истории цены (круглые уровни не ищем — цены анонимизированы).

    Уровень = локальный экстремум (максимум/минимум в окне ±w недель), подтверждённый через w недель.
    Признаки: расстояние до ближайшей поддержки снизу и сопротивления сверху (в логах) за n недель.
    """
    def f(panel, sid):
        lp = log_price(panel, sid)
        v = lp.to_numpy()
        m = len(v)
        sup = np.full(m, np.nan)
        res = np.full(m, np.nan)
        peaks, troughs = [], []          # (индекс подтверждения, уровень)
        for i in range(m):
            j = i - w                      # экстремум в j подтверждается только к неделе i = j + w
            if j - w >= 0 and not np.isnan(v[j - w:i + 1]).any():
                win = v[j - w:i + 1]
                if v[j] == win.max():
                    peaks.append((i, v[j]))
                if v[j] == win.min():
                    troughs.append((i, v[j]))
            if np.isnan(v[i]):
                continue
            lv = [x for k, x in peaks + troughs if i - n <= k <= i]
            below = [x for x in lv if x < v[i]]
            above = [x for x in lv if x > v[i]]
            sup[i] = v[i] - max(below) if below else np.nan
            res[i] = min(above) - v[i] if above else np.nan
        # нет уровня в окне — расстояние «далеко» (кап 0.3 = ~35%)
        return pd.DataFrame({"dist_support": np.nan_to_num(np.minimum(sup, 0.3), nan=0.3),
                             "dist_resist": np.nan_to_num(np.minimum(res, 0.3), nan=0.3)},
                            index=lp.index).where(lp.notna())
    return f


# ---------------------------------------------------------------- откат к среднему и шоки

def f_mean_revert(windows=(13, 26)) -> FeatureFn:
    def f(panel, sid):
        lp = log_price(panel, sid)
        return pd.DataFrame({f"dev_ma_{n}": lp - lp.rolling(n, min_periods=n // 2).mean() for n in windows})
    return f


def shock_state(lp: pd.Series, k: float = 4.0, min_move: float = 0.06, memory: int = 39,
                vol_window: int = 52) -> pd.DataFrame:
    """Состояние «после шока» на каждую неделю, только по прошлому.

    Шок — недельное изменение больше k σ (σ — за предыдущие vol_window недель) и больше min_move.
    shock_dev — насколько цена сейчас выше/ниже уровня до шока; age — недель с начала шока.
    """
    r = lp.diff()
    sigma = r.shift(1).rolling(vol_window, min_periods=26).std()
    is_shock = (r.abs() > k * sigma) & (r.abs() > min_move)
    dev = np.full(len(lp), 0.0)
    age = np.full(len(lp), float(memory))
    pre_level, start = np.nan, None
    v, flags = lp.to_numpy(), is_shock.to_numpy()
    for i in range(len(v)):
        if flags[i] and (start is None or i - start > memory):
            start, pre_level = i, v[i - 1]
        if start is not None and i - start <= memory and not np.isnan(v[i]) and not np.isnan(pre_level):
            dev[i], age[i] = v[i] - pre_level, i - start
        elif start is not None and i - start > memory:
            start = None
    out = pd.DataFrame({"shock_dev": dev, "shock_age": age}, index=lp.index)
    return out.where(lp.notna())


def f_post_shock() -> FeatureFn:
    """Откат после шока: отклонение от доударного уровня и как оно затухает с возрастом шока."""
    def f(panel, sid):
        st = shock_state(log_price(panel, sid))
        return pd.DataFrame({"shock_dev": st["shock_dev"],
                             "shock_dev_x_fresh": st["shock_dev"] * np.exp(-st["shock_age"] / 13)})
    return f


# ---------------------------------------------------------------- драйверы

def f_catch_up(leaders, window: int = 52) -> FeatureFn:
    """«Достык догоняет Китай»: разрыв к индексу лидеров (от его среднего за год) и их свежие изменения."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        cols = [c for c in leaders if c in panel.columns and c != sid]
        if not cols:
            return pd.DataFrame(index=panel.index)
        idx = pd.concat([log_price(panel, c) for c in cols], axis=1).mean(axis=1, skipna=False)
        gap = lp - idx
        return pd.DataFrame({
            "gap_dev": gap - gap.rolling(window, min_periods=window // 2).mean(),
            "lead_ret_1": idx - idx.shift(1),
            "lead_ret_4": idx - idx.shift(4),
            "own_ret_1": lp - lp.shift(1),
        })
    return f


def f_catch_up_asym(leaders, window: int = 52) -> FeatureFn:
    """Догоняние с асимметрией: разрыв вверх и вниз — отдельные признаки (вниз Достык закрывает медленнее)."""
    base = f_catch_up(leaders, window)

    def f(panel, sid):
        F = base(panel, sid)
        if "gap_dev" not in F:
            return F
        g = F.pop("gap_dev")
        F.insert(0, "gap_above", g.clip(lower=0))
        F.insert(1, "gap_below", g.clip(upper=0))
        return F
    return f


def f_big_moves(cols, k: float = 2.0, window: int = 52, ks=(1, 4)) -> FeatureFn:
    """Только крупные движения ряда: изменение за n недель, если оно больше k σ (σ — за прошлый год), иначе 0.
    Найдено в лаборатории идей (docs/IDEAS_LOG.md): мелкие движения Китая и сырья — шум, крупные — сигнал."""
    def f(panel, sid):
        out = {}
        for c in [c for c in cols if c in panel.columns]:
            lp = log_price(panel, c)
            for n in ks:
                r = lp.diff(n)
                sd = r.rolling(window, min_periods=window // 2).std()
                out[f"{c}_big{n}"] = r.where(r.abs() > k * sd, 0.0)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_big_gaps(leaders, k: float = 1.5, window: int = 52) -> FeatureFn:
    """Только крупные разрывы с Китаем: часть разрыва сверх k σ (σ разрыва за год), отдельно вверх и вниз."""
    base = f_catch_up(leaders, window)

    def f(panel, sid):
        F = base(panel, sid)
        if "gap_dev" not in F:
            return pd.DataFrame(index=panel.index)
        g = F["gap_dev"]
        sd = g.rolling(window, min_periods=window // 2).std()
        return pd.DataFrame({"gap_big_above": (g - k * sd).clip(lower=0), "gap_big_below": (g + k * sd).clip(upper=0),
                             "lead_ret_1": F["lead_ret_1"]}, index=panel.index)
    return f


def f_big_gap_levels(leaders, k: float = 1.5, window: int = 52) -> FeatureFn:
    """Только колонки крупного разрыва (для доп. признаков модели pressure)."""
    base = f_big_gaps(leaders, k, window)

    def f(panel, sid):
        F = base(panel, sid)
        return F[[c for c in ("gap_big_above", "gap_big_below") if c in F]]
    return f


def f_smooth_catch_up(leaders, span: int = 3) -> FeatureFn:
    """Догоняние к сглаженному Китаю (EMA span недель) — меньше недельного шума."""
    def f(panel, sid):
        p2 = panel.copy()
        for c in leaders:
            if c in p2:
                p2[c] = np.exp(log_price(p2, c).ewm(span=span, min_periods=span).mean())
        return f_catch_up_asym(leaders)(p2, sid)
    return f


def f_cost(costs, window: int = 52) -> FeatureFn:
    """Себестоимость: изменения сырья и отклонение спреда «ПВХ − сырьё» от нормы."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        out = {}
        for c in [c for c in costs if c in panel.columns]:
            lc = log_price(panel, c)
            spread = lp - lc
            out[f"{c}_ret_4"] = lc - lc.shift(4)
            out[f"{c}_ret_13"] = lc - lc.shift(13)
            out[f"{c}_spread_dev"] = spread - spread.rolling(window, min_periods=window // 2).mean()
        return pd.DataFrame(out, index=panel.index)
    return f


def f_arx(drivers, lags=(1, 2, 4)) -> FeatureFn:
    """AR + экзогенные: прошлые недельные доходности цели и драйверов (бенчмарк оргов)."""
    def f(panel, sid):
        out = {}
        for c in [sid] + [d for d in drivers if d in panel.columns and d != sid]:
            r = log_price(panel, c).diff()
            for k in lags:
                out[f"{c}_r_l{k}"] = r.shift(k - 1)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_columns(cols, transform: str = "level") -> FeatureFn:
    """Готовые внешние колонки панели как признаки (например, чистая позиция топ-20 брокеров)."""
    def f(panel, sid):
        out = {}
        for c in [c for c in cols if c in panel.columns]:
            s = panel[c].ffill(limit=4)
            if transform == "level":
                out[c] = s
            elif transform == "chg4":
                out[f"{c}_chg4"] = s - s.shift(4)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_news(niches, window: int = 52) -> FeatureFn:
    """Новостной фон: всплеск упоминаний ниши (z-score к году) и тон за 4 недели (тоже к году)."""
    def f(panel, sid):
        out = {}
        for n in niches:
            for kind in ("vol", "tone"):
                c = f"x_news_{n}_{kind}"
                if c not in panel.columns:
                    continue
                s = panel[c].ffill(limit=2)
                s4 = s.rolling(4, min_periods=2).mean()
                mu = s.rolling(window, min_periods=window // 2).mean()
                sd = s.rolling(window, min_periods=window // 2).std()
                out[f"{n}_{kind}_z"] = (s4 - mu) / sd.replace(0, np.nan)
        return pd.DataFrame(out, index=panel.index)
    return f


def combine(*fns: FeatureFn) -> FeatureFn:
    def f(panel, sid):
        return pd.concat([fn(panel, sid) for fn in fns], axis=1)
    return f


class DirectTree(DirectLinear):
    """Как DirectLinear, но на каждом горизонте — маленький LightGBM (нелинейности и пороги ищет сам).
    Только для коротких отобранных наборов признаков: на 40 признаках деревья переобучаются."""

    def __init__(self, features: FeatureFn, name: str, pool=(), min_rows: int = 80, **lgbm):
        super().__init__(features, name, pool=pool, min_rows=min_rows)
        self.lgbm = {"n_estimators": 150, "learning_rate": 0.03, "num_leaves": 4, "min_child_samples": 40,
                     "subsample": 0.8, "subsample_freq": 1, "reg_lambda": 5.0, "random_state": 0, "verbose": -1,
                     "n_jobs": 1, **lgbm}

    def _solve_tree(self, X, Y, x_now):
        from lightgbm import LGBMRegressor

        m = LGBMRegressor(**self.lgbm).fit(X, Y)
        return float(m.predict(x_now.reshape(1, -1))[0])

    def _fit(self, ctx: Context):
        hist = ctx.history
        t_last = ctx.y().index[-1]
        feats = {sid: self.features(hist, sid) for sid in self._series(ctx)}
        x_now = feats[ctx.target].reindex([t_last])
        preds = {}
        for h in range(1, ctx.horizon + ctx.gap() + 1):
            Xs, ys = [], []
            for sid, F in feats.items():
                ly = np.log(hist[sid].where(hist[sid] > 0)).interpolate(limit_area="inside", limit=4)
                y = ly.shift(-h) - ly
                ok = (F.index + pd.Timedelta(weeks=h) <= t_last) & y.notna().to_numpy() & F.notna().all(axis=1).to_numpy()
                if ok.any():
                    Xs.append(F[ok].to_numpy(dtype=float))
                    ys.append(y[ok].to_numpy(dtype=float))
            if not Xs or x_now.isna().any(axis=None) or sum(len(v) for v in ys) < self.min_rows:
                preds[h] = 0.0
                continue
            X, Y = np.vstack(Xs), np.concatenate(ys)
            lo, hi = np.quantile(Y, [0.01, 0.99])
            preds[h] = self._solve_tree(X, np.clip(Y, lo, hi), x_now.to_numpy(dtype=float)[0])
        return preds, pd.DataFrame()
