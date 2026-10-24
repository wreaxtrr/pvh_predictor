"""Специалист по 1-й неделе: классификатор направления шага цены (вверх / вниз / стоим).

Цена Достыка меняется примерно в половине недель, поэтому при абсолютной ошибке (sMAPE) оптимальный
точечный прогноз — медиана распределения: сдвигаться имеет смысл, только если шаг в одну сторону
вероятнее 50%. Порог 0.5 следует из метрики, а не подобран. Размер шага — медиана шагов в эту сторону
за последние 2 года. Дальше 1-й недели прогноз держит уровень (шаг сохраняется).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Context, Forecaster

STEP = 1e-3


class Week1Classifier(Forecaster):
    name = "week1_clf"

    def __init__(self, features, kind: str = "logit", threshold: float = 0.5, min_rows: int = 104, size_window: int = 104):
        self.features = features
        self.kind = kind
        self.threshold = threshold
        self.min_rows = min_rows
        self.size_window = size_window

    def _clf(self):
        if self.kind == "logit":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=120, learning_rate=0.03, num_leaves=4, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=0, verbose=-1, n_jobs=1)

    def probabilities(self, ctx: Context):
        hist = ctx.history
        y = ctx.y()
        t_last = y.index[-1]
        d = np.log(hist[ctx.target].where(hist[ctx.target] > 0)).interpolate(limit_area="inside", limit=4)
        nxt = (d.shift(-1) - d)
        F = self.features(hist, ctx.target)
        ok = (F.index < t_last) & F.notna().all(axis=1).to_numpy() & nxt.notna().to_numpy()
        x_now = F.reindex([t_last])
        if ok.sum() < self.min_rows or x_now.isna().any(axis=None):
            return None
        X, r = F[ok].to_numpy(dtype=float), nxt[ok].to_numpy()
        cls = np.where(r > STEP, 1, np.where(r < -STEP, -1, 0))
        if len(np.unique(cls)) < 2:
            return None
        m = self._clf().fit(X, cls)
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
    """Только сильные по построению сигналы: крупные движения Китая за 1–2 недели, крупные разрывы с Китаем,
    сколько недель цена стоит и куда был последний шаг (найдено в scripts/week1_lab.py)."""
    from ..ideas import f_stale
    from .direct import f_big_gaps, f_big_moves

    def f(panel, sid):
        bg = f_big_gaps(leaders)(panel, sid)[["gap_big_above", "gap_big_below"]]
        return pd.concat([f_big_moves(leaders, ks=(1, 2))(panel, sid), bg, f_stale()(panel, sid)], axis=1)
    return f
