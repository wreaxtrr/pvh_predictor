"""Модель team_blend и её части.

    неделя 1         — week1_strong: классификатор «куда шагнёт цена» (стоим / вверх / вниз);
    недели 2–3       — плавный переход;
    недели 4–13      — среднее (в логарифмах) двух моделей:
                       catch_up_china_oil_big — Достык догоняет Китай: разрыв к Китаю + крупные движения Китая и нефти;
                       driver_ridge           — naive + сжатая поправка от движения фьючерса ПВХ на бирже DCE.

Каждая модель на каждой дате обучается заново и видит только Context.history — данные до даты прогноза.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame, str], pd.DataFrame]


@dataclass
class Context:
    """Всё, что модель знает на дату прогноза. history уже обрезана — будущего в ней нет."""

    history: pd.DataFrame
    target: str
    origin: pd.Timestamp
    horizon: int
    cache: dict = field(default_factory=dict)   # прогнозы частей на этой дате — чтобы не считать дважды

    def y(self) -> pd.Series:
        """Целевой ряд от первого до последнего известного значения, внутренние пропуски интерполированы."""
        s = self.history[self.target]
        return s.loc[s.first_valid_index(): s.last_valid_index()].interpolate(limit_area="inside")

    def gap(self) -> int:
        """Сколько недель между последним известным значением цели и датой прогноза."""
        return int((self.origin - self.y().index[-1]).days // 7)


class Forecaster:
    name = "base"

    def predict(self, ctx: Context) -> np.ndarray:
        """Точечный прогноз цели на недели origin+1 … origin+horizon."""
        raise NotImplementedError


class Naive(Forecaster):
    """Бейзлайн оргов: последняя известная цена на все недели."""

    name = "naive"

    def predict(self, ctx: Context) -> np.ndarray:
        return np.repeat(float(ctx.y().iloc[-1]), ctx.horizon)


def log_price(panel: pd.DataFrame, sid: str) -> pd.Series:
    """Лог-цена на каждую неделю (пропуски — последнее известное значение, не дольше 4 недель)."""
    s = panel[sid]
    return np.log(s.where(s > 0)).ffill(limit=4)


# ------------------------------------------------------------------ признаки

def f_catch_up(leaders, window: int = 52) -> FeatureFn:
    """«Достык догоняет Китай»: разрыв к индексу Китая (от его среднего за год) и свежие изменения."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        cols = [c for c in leaders if c in panel.columns and c != sid]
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
    """Разрыв вверх и вниз — отдельные признаки: вниз Достык закрывает разрыв медленнее, чем вверх."""
    base = f_catch_up(leaders, window)

    def f(panel, sid):
        F = base(panel, sid)
        g = F.pop("gap_dev")
        F.insert(0, "gap_above", g.clip(lower=0))
        F.insert(1, "gap_below", g.clip(upper=0))
        return F
    return f


def f_big_moves(cols, k: float = 2.0, window: int = 52, ks=(1, 4)) -> FeatureFn:
    """Только крупные движения: изменение за n недель, если оно больше k σ (σ — за прошлый год), иначе 0.
    Мелкие движения Китая и сырья часто разворачиваются, крупные доходят до Достыка."""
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
    """Только крупные разрывы с Китаем: часть разрыва сверх k σ, отдельно вверх и вниз."""
    base = f_catch_up(leaders, window)

    def f(panel, sid):
        F = base(panel, sid)
        g = F["gap_dev"]
        sd = g.rolling(window, min_periods=window // 2).std()
        return pd.DataFrame({"gap_big_above": (g - k * sd).clip(lower=0), "gap_big_below": (g + k * sd).clip(upper=0),
                             "lead_ret_1": F["lead_ret_1"]}, index=panel.index)
    return f


def f_stale():
    """Сколько недель цена не менялась и куда был последний шаг."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        moved = (lp.diff().abs() > 1e-9).astype(float).where(lp.notna())
        stale = moved.groupby(moved.cumsum()).cumcount().astype(float)
        last_dir = np.sign(lp.diff().where(moved > 0)).ffill()
        return pd.DataFrame({"stale": stale.where(lp.notna()), "stale_x_dir": stale * last_dir}, index=panel.index)
    return f


def combine(*fns: FeatureFn) -> FeatureFn:
    def f(panel, sid):
        return pd.concat([fn(panel, sid) for fn in fns], axis=1)
    return f


# ------------------------------------------------------------------ catch_up_china_oil_big

class DirectLinear(Forecaster):
    """«Признаки на неделю t → лог-изменение цены через h недель»: своя Ridge-регрессия на каждый h.

    Без свободного члена (средний дрейф прошлого в будущее не переносим), признаки стандартизованы,
    штраф λ = shrink · число строк: слабый признак получает коэффициент ≈ 0, и модель сводится к naive.
    Строка t попадает в обучение, только если t + h ≤ последней известной неделе.
    """

    def __init__(self, features: FeatureFn, name: str, shrink: float = 0.05, winsor: float = 0.01, min_rows: int = 40):
        self.features, self.name, self.shrink, self.winsor, self.min_rows = features, name, shrink, winsor, min_rows

    def _fit(self, ctx: Context):
        hist = ctx.history
        t_last = ctx.y().index[-1]
        F = self.features(hist, ctx.target)
        x_now = F.reindex([t_last])
        ly = np.log(hist[ctx.target].where(hist[ctx.target] > 0)).interpolate(limit_area="inside", limit=4)
        preds, coefs = {}, {}
        for h in range(1, ctx.horizon + ctx.gap() + 1):
            y = ly.shift(-h) - ly
            ok = (F.index + pd.Timedelta(weeks=h) <= t_last) & y.notna().to_numpy() & F.notna().all(axis=1).to_numpy()
            if not ok.any() or x_now.isna().any(axis=None) or ok.sum() < self.min_rows:
                preds[h], coefs[h] = 0.0, np.zeros(F.shape[1])
                continue
            X, Y = F[ok].to_numpy(dtype=float), y[ok].to_numpy(dtype=float)
            lo, hi = np.quantile(Y, [self.winsor, 1 - self.winsor])
            Y = np.clip(Y, lo, hi)                     # один шок не должен задавать коэффициенты
            mu, sd = X.mean(axis=0), X.std(axis=0)
            sd[sd == 0] = 1.0
            Z = (X - mu) / sd
            w = np.ones(len(Y))
            Zw = Z * w[:, None]
            beta = np.linalg.solve(Z.T @ Zw + self.shrink * w.sum() * np.eye(Z.shape[1]), Zw.T @ Y)
            preds[h] = float(((x_now.to_numpy(dtype=float)[0] - mu) / sd) @ beta)
            coefs[h] = beta
        return preds, pd.DataFrame(coefs, index=F.columns).T.rename_axis("h")

    def coefficients(self, ctx: Context) -> pd.DataFrame:
        """Коэффициенты по горизонтам (в стандартизованных единицах) — для объяснения прогноза."""
        return self._fit(ctx)[1]

    def predict(self, ctx: Context) -> np.ndarray:
        preds, _ = self._fit(ctx)
        gap = ctx.gap()
        path = np.array([preds[h] for h in range(1, ctx.horizon + gap + 1)])[gap:]
        return float(ctx.y().iloc[-1]) * np.exp(path)


# ------------------------------------------------------------------ driver_ridge

class DriverRidge(Forecaster):
    """Naive + сжатая поправка от драйверов: прогноз = последняя цена × exp(Σ β_h · x_t),
    x_t — лог-доходности драйвера (фьючерс DCE) за 1/2/4 недели. Своя ridge на каждый h, без свободного члена:
    фьючерс не двигался — прогноз = naive. alpha — сила сжатия (в долях от числа наблюдений)."""

    def __init__(self, drivers=(), ret_lags=(1, 2, 4), alpha: float = 3.0, min_rows: int = 52):
        self.drivers, self.ret_lags, self.alpha, self.min_rows = list(drivers), list(ret_lags), alpha, min_rows

    def features(self, hist: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for d in self.drivers:
            ld = np.log(hist[d].where(hist[d] > 0)).ffill(limit=2)
            for k in self.ret_lags:
                cols[f"{d}_r{k}"] = ld - ld.shift(k)
        return pd.DataFrame(cols, index=hist.index)

    def predict(self, ctx: Context) -> np.ndarray:
        y = ctx.y()
        ly = np.log(y)
        F = self.features(ctx.history.loc[y.index])
        gap, t_last = ctx.gap(), y.index[-1]
        x0 = np.nan_to_num(F.loc[t_last].to_numpy(dtype=float))
        X_all = np.nan_to_num(F.to_numpy(dtype=float))
        out, coefs = [], {}
        for h in range(1, ctx.horizon + gap + 1):
            target = (ly.shift(-h) - ly).to_numpy()
            ok = np.isfinite(target) & (np.abs(X_all).sum(axis=1) > 0)
            if ok.sum() < self.min_rows:
                out.append(0.0)
                continue
            X, b = X_all[ok], target[ok]
            sd = X.std(axis=0)
            sd[sd == 0] = 1.0
            Xs = X / sd
            w = np.ones(len(b))
            A = Xs.T @ (Xs * w[:, None]) + self.alpha * w.sum() * np.eye(X.shape[1])
            beta = np.linalg.solve(A, Xs.T @ (w * b))
            out.append(float((x0 / sd) @ beta))
            coefs[h - gap] = beta / sd
        self.coef_ = pd.DataFrame(coefs, index=F.columns).T.rename_axis("h")   # % цели на 1% драйвера
        self.x_last_ = pd.Series(x0, index=F.columns)
        return np.exp(ly.iloc[-1] + np.array(out))[gap:]


# ------------------------------------------------------------------ week1_strong

STEP = 1e-3


class Week1Classifier(Forecaster):
    """Специалист по 1-й неделе: логистическая регрессия «вверх / вниз / стоим».

    Цена Достыка меняется примерно в половине недель, а для абсолютной ошибки (sMAPE) лучший прогноз — медиана:
    сдвигаемся, только если шаг в одну сторону вероятнее 50% (порог следует из метрики, а не подобран).
    Размер шага — медиана шагов в эту сторону за 2 года. Дальше 1-й недели прогноз держит уровень.
    """

    name = "week1_strong"

    def __init__(self, features, threshold: float = 0.5, min_rows: int = 104, size_window: int = 104):
        self.features, self.threshold, self.min_rows, self.size_window = features, threshold, min_rows, size_window

    def probabilities(self, ctx: Context):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        hist, y = ctx.history, ctx.y()
        t_last = y.index[-1]
        d = np.log(hist[ctx.target].where(hist[ctx.target] > 0)).interpolate(limit_area="inside", limit=4)
        nxt = d.shift(-1) - d
        F = self.features(hist, ctx.target)
        ok = (F.index < t_last) & F.notna().all(axis=1).to_numpy() & nxt.notna().to_numpy()
        x_now = F.reindex([t_last])
        if ok.sum() < self.min_rows or x_now.isna().any(axis=None):
            return None
        X, r = F[ok].to_numpy(dtype=float), nxt[ok].to_numpy()
        cls = np.where(r > STEP, 1, np.where(r < -STEP, -1, 0))
        if len(np.unique(cls)) < 2:
            return None
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(X, cls)
        p = dict(zip(m.classes_, m.predict_proba(x_now.to_numpy(dtype=float))[0]))
        recent = r[-self.size_window:]
        up = np.median(recent[recent > STEP]) if (recent > STEP).any() else 0.0
        dn = np.median(recent[recent < -STEP]) if (recent < -STEP).any() else 0.0
        return p, up, dn

    def predict(self, ctx: Context) -> np.ndarray:
        last = float(ctx.y().iloc[-1])
        res = self.probabilities(ctx)
        step = 0.0
        if res is not None:
            p, up, dn = res
            if p.get(1, 0.0) > self.threshold:
                step = up
            elif p.get(-1, 0.0) > self.threshold:
                step = dn
        return np.full(ctx.horizon, last * np.exp(step))


def f_strong_signals(leaders):
    """Сильные сигналы для 1-й недели: крупные движения Китая за 1–2 недели, крупные разрывы с Китаем,
    сколько недель цена стоит и куда был последний шаг."""
    def f(panel, sid):
        bg = f_big_gaps(leaders)(panel, sid)[["gap_big_above", "gap_big_below"]]
        return pd.concat([f_big_moves(leaders, ks=(1, 2))(panel, sid), bg, f_stale()(panel, sid)], axis=1)
    return f


# ------------------------------------------------------------------ team_blend

class HorizonBlend(Forecaster):
    """На 1-й неделе — опорная модель, к неделе ramp_weeks + 1 вес плавно переходит к среднему основных
    моделей (в логарифмах): w = min(1, (h − 1) / ramp_weeks)."""

    def __init__(self, anchor: str, members, builder: Callable[[str], Forecaster], ramp_weeks: int = 3,
                 name: str = "team_blend"):
        self.anchor, self.members, self.ramp_weeks, self.name = anchor, list(members), ramp_weeks, name
        self._builder, self._models = builder, {}

    def _f(self, m: str, ctx: Context) -> np.ndarray:
        if m not in ctx.cache:
            if m not in self._models:
                self._models[m] = self._builder(m)
            ctx.cache[m] = self._models[m].predict(ctx)
        return np.asarray(ctx.cache[m], dtype=float)

    def predict(self, ctx: Context) -> np.ndarray:
        h = np.arange(1, ctx.horizon + 1)
        w = np.clip((h - 1) / self.ramp_weeks, 0.0, 1.0)
        core = np.exp(np.mean([np.log(self._f(m, ctx)) for m in self.members], axis=0))
        return np.exp((1 - w) * np.log(self._f(self.anchor, ctx)) + w * np.log(core))


def build_model(name: str, cfg: dict) -> Forecaster:
    g = cfg["group_ids"]
    china, oil = g["china_external"], g["oil"]
    factories = {
        "naive": lambda: Naive(),
        "week1_strong": lambda: Week1Classifier(f_strong_signals(china)),
        "catch_up_china_oil_big": lambda: DirectLinear(
            combine(f_catch_up_asym(china), f_big_moves(china), f_big_moves(oil, ks=(4,))), name="catch_up_china_oil_big"),
        "driver_ridge": lambda: DriverRidge(drivers=["x_fut_V0_close"], ret_lags=(1, 2, 4), alpha=3.0),
        "team_blend": lambda: HorizonBlend("week1_strong", ["catch_up_china_oil_big", "driver_ridge"],
                                           builder=lambda n: build_model(n, cfg)),
    }
    model = factories[name]()
    model.name = name
    return model
