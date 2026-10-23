"""Модель «накопленного давления» для ступенчатой цены.

Достык меняется шагами: в половине недель цена стоит. Поэтому отдельно предсказываем
  1) вероятности шага вверх / вниз / «стоим» на следующей неделе (мультиномиальная логистическая регрессия),
  2) размер шага вверх и вниз (линейные регрессии; асимметрия «вверх быстро, вниз медленно» —
     у шагов разные модели),
и строим путь рекурсивно: d[t+1] = d[t] + P(вверх)·шаг↑ − P(вниз)·шаг↓ (point="mean"),
либо симулируем n_sims траекторий и берём медиану на каждом горизонте (point="median"):
sMAPE штрафует как медиана, а у ступенчатой цены медиана часто — «цена стоит».

Признаки — цепочка, найденная в данных: фьючерс ПВХ DCE ведёт китайский спот на неделю,
спот ведёт Достык на неделю. Поэтому:
  gap_dev — разрыв Достык − Китай относительно его нормы за год (накопленное давление);
  c1, c2  — изменения Китая за последнюю и предпоследнюю неделю (что Достык ещё не отыграл);
  c4      — изменение Китая за 4 недели; own1 — свой последний шаг.
На горизонтах > 1 путь Китая берётся либо «стоит на месте» (china_path="flat"),
либо из фьючерсной кривой на дату отсечки (china_path="futures") — цепочка «фьючерсы → Китай → Достык».
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Context, Forecaster
from .direct import log_price

STEP = 1e-3        # |изменение| меньше 0.1% считаем «цена стоит»


class Pressure(Forecaster):
    name = "pressure"

    def __init__(self, leaders, china_path: str = "flat", curve_path=None, window: int = 52, min_rows: int = 104,
                 train_weeks: int | None = None, point: str = "mean", n_sims: int = 500, seed: int = 0,
                 halflife: float | None = None, trend_damp: float = 0.8, extra=None, futures_share: float = 1.0,
                 smooth: int | None = None):
        self.smooth = smooth                 # EMA индекса Китая (недель) — меньше недельного шума
        self.futures_share = futures_share   # china_path="futures": какая доля наклона кривой переносится на Китай
        self.extra = extra                # доп. признаки (функция panel, sid -> DataFrame), напр. крупные движения;
                                          # на горизонте затухают за 4 недели (как 4-недельные изменения)
        self.halflife = halflife          # недель: больший вес свежим наблюдениям
        self.trend_damp = trend_damp      # china_path="trend": затухание тренда Китая за неделю
        self.point = point
        self.n_sims = n_sims
        self.seed = seed
        self.leaders = list(leaders)
        self.china_path = china_path
        self.curve_path = curve_path
        self.window = window
        self.min_rows = min_rows
        self.train_weeks = train_weeks

    def _china(self, hist: pd.DataFrame) -> pd.Series:
        cols = [c for c in self.leaders if c in hist.columns]
        if not cols:
            return pd.Series(np.nan, index=hist.index)
        c = pd.concat([log_price(hist, c) for c in cols], axis=1).mean(axis=1, skipna=False)
        return c.ewm(span=self.smooth, min_periods=self.smooth).mean() if self.smooth else c

    @staticmethod
    def _features(gap_dev, c, d, i) -> np.ndarray:
        return np.array([gap_dev, c[i] - c[i - 1], c[i - 1] - c[i - 2], c[i] - c[i - 4], d[i] - d[i - 1]])

    def predict(self, ctx: Context) -> np.ndarray:
        from sklearn.linear_model import LinearRegression, LogisticRegression

        hist = ctx.history
        y = ctx.y()
        last = float(y.iloc[-1])
        H = ctx.horizon + ctx.gap()
        d_s = np.log(hist[ctx.target].where(hist[ctx.target] > 0)).ffill(limit=4)
        c_s = self._china(hist)
        gap = d_s - c_s
        gmean = gap.rolling(self.window, min_periods=self.window // 2).mean()
        df = pd.DataFrame({"d": d_s, "c": c_s, "gap_dev": gap - gmean}).loc[: y.index[-1]]
        if self.train_weeks:
            df = df.iloc[-(self.train_weeks + 5):]
        d, c, g = df["d"].to_numpy(), df["c"].to_numpy(), df["gap_dev"].to_numpy()
        E = (self.extra(hist, ctx.target).reindex(df.index).fillna(0.0).to_numpy(dtype=float)
             if self.extra is not None else np.zeros((len(df), 0)))

        X, nxt = [], []
        for i in range(4, len(df) - 1):
            x = np.concatenate([self._features(g[i], c, d, i), E[i]])
            if np.isfinite(x).all() and np.isfinite(d[i + 1]):
                X.append(x)
                nxt.append(d[i + 1] - d[i])
        if len(X) < self.min_rows or not np.isfinite(g[-1]) or not np.isfinite(c[-5:]).all():
            return np.repeat(last, ctx.horizon)
        X, nxt = np.array(X), np.array(nxt)
        sw = 0.5 ** (np.arange(len(nxt))[::-1] / self.halflife) if self.halflife else None
        cls = np.where(nxt > STEP, 1, np.where(nxt < -STEP, -1, 0))
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        clf = LogisticRegression(C=0.5, max_iter=500).fit(Z, cls, sample_weight=sw)
        classes = list(clf.classes_)

        # Размер шага: отдельно вверх и вниз (асимметрия), от силы давления
        def size_model(mask, sign):
            if mask.sum() < 20:
                return None, float(np.median(np.abs(nxt))) if len(nxt) else 0.0
            A = np.column_stack([np.abs(X[mask, 0]), np.abs(X[mask, 1]), np.abs(X[mask, 3])])
            m = LinearRegression().fit(A, np.abs(nxt[mask]), sample_weight=None if sw is None else sw[mask])
            return m, float(np.median(np.abs(nxt[mask])))
        up_m, up_med = size_model(cls == 1, 1)
        dn_m, dn_med = size_model(cls == -1, -1)

        def size(m, med, x):
            if m is None:
                return med
            v = float(m.predict(np.array([[abs(x[0]), abs(x[1]), abs(x[3])]]))[0])
            return float(np.clip(v, 0.25 * med, 4 * med))

        # Путь Китая на горизонте
        if self.china_path == "futures" and self.curve_path is not None:
            from ..external.futures import implied_log_drift, load_curve

            drift = implied_log_drift(load_curve(str(self.curve_path)), ctx.origin, H) * self.futures_share
        elif self.china_path == "chain":
            # Фьючерс ведёт спот на неделю: прогноз Китая на 1-ю неделю — β · изменение фьючерса за последнюю неделю
            drift = np.zeros(H)
            if "x_fut_V0_usd" in hist.columns:
                f_ = log_price(hist, "x_fut_V0_usd").loc[: y.index[-1]]
                fc = pd.DataFrame({"dc": df["c"].diff().shift(-1), "df": f_.diff()}).dropna()
                if len(fc) > 52 and (fc["df"] ** 2).sum() > 0:
                    beta = float((fc["dc"] * fc["df"]).sum() / (fc["df"] ** 2).sum())
                    last_df = float(f_.diff().iloc[-1]) if np.isfinite(f_.diff().iloc[-1]) else 0.0
                    drift[:] = beta * last_df
        elif self.china_path == "trend":
            # Китай продолжает свой тренд за 4 недели, тренд затухает (trend_damp в неделю)
            slope = (c[-1] - c[-5]) / 4 if np.isfinite(c[-5]) else 0.0
            drift = np.cumsum(slope * self.trend_damp ** np.arange(1, H + 1))
        else:
            drift = np.zeros(H)
        g_norm = float(gmean.loc[: y.index[-1]].iloc[-1])
        c0 = c[-1]
        if self.point == "median" and E.shape[1] == 0:
            return self._simulate(clf, classes, mu, sd, (up_m, up_med), (dn_m, dn_med), size, d, c, g_norm, drift, H)[ctx.gap():]
        c_path = list(c[-5:])
        d_path = list(d[-5:])
        out, pchange = [], []
        for h in range(1, H + 1):
            i = len(d_path) - 1
            gdev = (d_path[i] - c_path[i]) - g_norm
            x = np.concatenate([self._features(gdev, np.array(c_path), np.array(d_path), i),
                                E[-1] * max(0.0, 1 - (h - 1) / 4)])
            p = clf.predict_proba(((x - mu) / sd).reshape(1, -1))[0]
            pu = p[classes.index(1)] if 1 in classes else 0.0
            pd_ = p[classes.index(-1)] if -1 in classes else 0.0
            step = pu * size(up_m, up_med, x) - pd_ * size(dn_m, dn_med, x)
            pchange.append(pu + pd_)
            d_path.append(d_path[i] + step)
            c_path.append(c0 + drift[h - 1])
            out.append(d_path[-1])
        path = np.exp(np.array(out))
        self.last_pchange = np.array(pchange)[ctx.gap():]   # вероятность шага на каждой неделе — для HorizonBlendDyn
        return path[ctx.gap():]

    def _simulate(self, clf, classes, mu, sd, up, dn, size, d, c, g_norm, drift, H) -> np.ndarray:
        """n_sims траекторий: на каждом шаге класс (вверх/вниз/стоим) разыгрывается по вероятностям модели."""
        rng = np.random.default_rng(self.seed)
        S = self.n_sims
        D = np.tile(d[-5:], (S, 1))
        C = np.tile(c[-5:], (S, 1))
        out = np.empty((S, H))
        iu = classes.index(1) if 1 in classes else None
        idn = classes.index(-1) if -1 in classes else None
        for h in range(1, H + 1):
            gdev = (D[:, -1] - C[:, -1]) - g_norm
            X = np.column_stack([gdev, C[:, -1] - C[:, -2], C[:, -2] - C[:, -3], C[:, -1] - C[:, -5], D[:, -1] - D[:, -2]])
            P = clf.predict_proba((X - mu) / sd)
            u = rng.random(S)
            pu = P[:, iu] if iu is not None else 0.0
            pdn = P[:, idn] if idn is not None else 0.0
            go_up, go_dn = u < pu, (u >= pu) & (u < pu + pdn)
            step = np.zeros(S)
            if go_up.any():
                step[go_up] = [size(up[0], up[1], x) for x in X[go_up]]
            if go_dn.any():
                step[go_dn] = [-size(dn[0], dn[1], x) for x in X[go_dn]]
            D = np.column_stack([D[:, 1:], D[:, -1] + step])
            C = np.column_stack([C[:, 1:], np.full(S, c[-1] + drift[h - 1])])
            out[:, h - 1] = D[:, -1]
        return np.exp(np.median(out, axis=0))
