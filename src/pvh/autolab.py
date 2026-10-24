"""Быстрый движок для массового перебора идей (сотни за ночь).

Признаки считаются один раз на всей истории до боевой отсечки, а не заново на каждой из 242 дат бэктеста.
Это корректно, только если функция признаков использует лишь прошлое, — поэтому каждая группа
проходит проверку причинности (causality_check): значения, посчитанные по усечённой истории, должны
совпасть со значениями по полной истории на всех неделях до даты усечения.

DirectEngine повторяет логику models/direct.DirectLinear (признак на t → изменение лог-цены через h недель,
обучение на строках t + h ≤ последней известной точке, без свободного члена) и умеет:
  loss="l2"  — Ridge (λ = shrink · n), как DirectLinear;
  loss="l1"  — медианная регрессия (IRLS): при абсолютной ошибке оптимален прогноз-медиана, поэтому модель
               сама остаётся на месте, когда не уверена, и сдвигается только при сильном сигнале.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame, str], pd.DataFrame]


def causality_check(fn: FeatureFn, panel: pd.DataFrame, target: str, cut_points, tol: float = 1e-9) -> bool:
    full = fn(panel, target)
    for o in cut_points:
        part = fn(panel.loc[:o], target)
        a = full.loc[:o].reindex(columns=part.columns)
        b = part
        both = a.notna() & b.notna()
        if (a.isna() != b.isna()).to_numpy().any():
            return False
        if both.to_numpy().any() and np.nanmax(np.abs((a - b).where(both).to_numpy())) > tol:
            return False
    return True


class DirectEngine:
    def __init__(self, panel: pd.DataFrame, target: str, origins, horizon: int = 13, max_gap: int = 3,
                 shrink: float = 0.05, winsor: float = 0.01, min_rows: int = 40):
        self.panel = panel
        self.target = target
        self.origins = pd.DatetimeIndex(origins)
        self.H = horizon
        self.shrink, self.winsor, self.min_rows = shrink, winsor, min_rows
        s = panel[target]
        ly = np.log(s.where(s > 0)).interpolate(limit_area="inside", limit=4)
        self.d = ly
        self.idx = panel.index
        self.Y = {h: (ly.shift(-h) - ly).to_numpy() for h in range(1, horizon + max_gap + 1)}
        # последняя известная точка цели на каждую дату отсечки
        lv = s.notna()
        self.t0 = []
        for o in self.origins:
            known = s.loc[:o]
            t0 = known.last_valid_index()
            self.t0.append(self.idx.get_loc(t0))
        self.t0 = np.array(self.t0)
        self.gap = np.array([int((o - self.idx[t]).days // 7) for o, t in zip(self.origins, self.t0)])
        self.d0 = self.d.to_numpy()[self.t0]

    def _solve(self, Z, Y, loss):
        lam = self.shrink * len(Y)
        A = Z.T @ Z + lam * np.eye(Z.shape[1])
        beta = np.linalg.solve(A, Z.T @ Y)
        if loss == "l1":
            for _ in range(8):
                r = np.abs(Y - Z @ beta)
                w = 1.0 / np.maximum(r, 1e-4)
                w = w / w.mean()
                Zw = Z * w[:, None]
                beta = np.linalg.solve(Z.T @ Zw + lam * np.eye(Z.shape[1]), Zw.T @ Y)
        return beta

    def run(self, X: pd.DataFrame, loss: str = "l2") -> np.ndarray:
        """Прогноз лог-изменений к последней известной цене: массив [дата отсечки, h=1..H]."""
        Xv = X.reindex(self.idx).to_numpy(dtype=float)
        ok_x = np.isfinite(Xv).all(axis=1)
        n = len(self.idx)
        tpos = np.arange(n)
        out = np.zeros((len(self.origins), self.H))
        if Xv.shape[1] == 0:
            return out
        for i, (t0, g) in enumerate(zip(self.t0, self.gap)):
            if not ok_x[t0]:
                continue
            x_now = Xv[t0]
            for k in range(1, self.H + 1):
                h = k + g
                Yh = self.Y[h]
                m = ok_x & np.isfinite(Yh) & (tpos + h <= t0)
                if m.sum() < self.min_rows:
                    continue
                Xm, Ym = Xv[m], Yh[m]
                if self.winsor:
                    lo, hi = np.quantile(Ym, [self.winsor, 1 - self.winsor])
                    Ym = np.clip(Ym, lo, hi)
                mu, sd = Xm.mean(axis=0), Xm.std(axis=0)
                sd[sd == 0] = 1.0
                beta = self._solve((Xm - mu) / sd, Ym, loss)
                out[i, k - 1] = float(((x_now - mu) / sd) @ beta)
        return out

    def to_levels(self, changes: np.ndarray) -> np.ndarray:
        return np.exp(self.d0[:, None] + changes)


def smape_matrix(F: np.ndarray, A: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return 200 * np.abs(F - A) / (np.abs(F) + np.abs(A))
