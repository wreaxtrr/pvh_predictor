"""Direct-модели: своя модель на каждый горизонт из train_horizons, между ними — интерполяция.

Таргет: log(y[t+h] / y[t]). Признаки — только из прошлого (см. features.py).
pool — дополнительные ряды (другие марки/рынки ПВХ), на которых модель тоже учится.
Признаки относительные, поэтому ряды с разным масштабом можно смешивать — «глобальная модель»:
данных становится в разы больше, чем ~300 недель одной цели.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import log_level, make_features, target_week_features
from .base import Context, Forecaster

DEFAULT_TRAIN_H = (1, 2, 3, 4, 6, 8, 10, 13, 17, 21, 26, 30, 35, 39, 45, 52)


class DirectML(Forecaster):
    def __init__(self, kind: str = "lgbm", drivers=(), pool=(), train_horizons=DEFAULT_TRAIN_H, min_rows: int = 30):
        self.kind = kind
        self.name = f"{kind}_direct"
        self.drivers = list(drivers)
        self.pool = list(pool)
        self.train_horizons = list(train_horizons)
        self.min_rows = min_rows

    def _estimator(self):
        if self.kind == "ridge":
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        if self.kind == "lgbm":
            try:
                from lightgbm import LGBMRegressor

                return LGBMRegressor(
                    n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=0, verbose=-1, n_jobs=1,
                )
            except ImportError:
                from sklearn.ensemble import HistGradientBoostingRegressor

                return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, random_state=0)
        raise ValueError(f"Неизвестный тип модели: {self.kind}")

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        a = X.to_numpy(dtype=float)
        a[~np.isfinite(a)] = np.nan
        # Ridge не умеет NaN; 0 нейтрален для доходностей и z-score.
        return np.nan_to_num(a, nan=0.0) if self.kind == "ridge" else a

    def predict(self, ctx: Context) -> np.ndarray:
        hist = ctx.history
        drivers = [d for d in self.drivers if d in hist.columns and d != ctx.target]
        series = [ctx.target] + [s for s in self.pool if s in hist.columns and s != ctx.target]
        feats = {sid: make_features(hist, sid, drivers) for sid in series}

        y = ctx.y()
        t_last = y.index[-1]
        gap = ctx.gap()
        steps = ctx.horizon + gap
        x_now = feats[ctx.target].loc[[t_last]]

        hs, preds = [], []
        for h in self.train_horizons:
            X_parts, y_parts = [], []
            for sid in series:
                F = feats[sid]
                ly = log_level(hist[sid])
                target = ly.shift(-h) - ly.ffill()
                mask = target.notna() & F["ret_1"].notna()
                if mask.any():
                    X_parts.append(F[mask].join(target_week_features(F.index[mask], h)))
                    y_parts.append(target[mask])
            if not X_parts:
                continue
            X = pd.concat(X_parts)
            if len(X) < self.min_rows:
                continue
            est = self._estimator()
            est.fit(self._prep(X), pd.concat(y_parts).to_numpy())
            xn = x_now.join(target_week_features(x_now.index, h))[X.columns]
            preds.append(float(est.predict(self._prep(xn))[0]))
            hs.append(h)

        if not hs:  # слишком короткая история — честно откатываемся к naive
            return np.repeat(float(y.iloc[-1]), ctx.horizon)
        ret = np.interp(np.arange(1, steps + 1), hs, preds)
        return np.exp(np.log(y.iloc[-1]) + ret)[gap:]
