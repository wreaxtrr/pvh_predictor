"""Нелинейные модели на «сильных» признаках: монотонный LightGBM, изотоническая кривая догоняния,
гауссовский процесс, kNN по состоянию рынка, градиентный бустинг с абсолютной ошибкой. Плацебо — те же модели
на признаках, сдвинутых по времени. Оценка — autolab.Scorer (отдельно, вместо big_gaps, третьим членом сдачи).

    python scripts/nonlinear_lab.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import RBF, WhiteKernel  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pvh.autolab import DirectEngine, Scorer  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
OUT = resolve(cfg["paths"]["outputs"])
rec = pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"])
sc = Scorer(rec, cfg["forecast"]["model"], regimes=REGIMES)
g = cfg["group_ids"]
ext, oil = g["china_external"], g["oil"]

cu = D.f_catch_up(ext)(hist, T)
china = pd.concat([D.log_price(hist, c) for c in ext], axis=1).mean(axis=1, skipna=False)
oil_lp = D.log_price(hist, oil[0])
CORE = pd.DataFrame({"gap_dev": cu["gap_dev"], "china_1": china.diff(), "china_4": china.diff(4),
                     "oil_4": oil_lp.diff(4)}, index=hist.index)
GAP = CORE[["gap_dev"]]


class IsoGap:
    """Монотонная (убывающая) зависимость изменения цены от разрыва с Китаем — без выбора порога."""
    def fit(self, X, y, sample_weight=None):
        self.m = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(X[:, 0], y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.m.predict(X[:, 0])


class IsoAdditive:
    """Аддитивная монотонная модель: убывает по разрыву, растёт по движению Китая (backfitting, 5 проходов)."""
    def fit(self, X, y, sample_weight=None):
        self.f = [IsotonicRegression(increasing=inc, out_of_bounds="clip") for inc in (False, True)]
        parts = np.zeros((2, len(y)))
        for _ in range(5):
            for j in range(2):
                r = y - parts.sum(0) + parts[j]
                self.f[j].fit(X[:, j], r, sample_weight=sample_weight)
                parts[j] = self.f[j].predict(X[:, j])
        return self

    def predict(self, X):
        return sum(f.predict(X[:, j]) for j, f in enumerate(self.f))


def lgbm_mono():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=25, subsample=0.8,
                         subsample_freq=1, reg_lambda=5.0, monotone_constraints=[-1, 1, 1, 1], verbose=-1, n_jobs=1,
                         random_state=0)


def gp():
    k = 1.0 * RBF(length_scale=2.0) + WhiteKernel(noise_level=1.0)
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=0))


def knn():
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=25, weights="distance"))


def gbr_l1():
    return GradientBoostingRegressor(loss="absolute_error", n_estimators=150, max_depth=2, learning_rate=0.03,
                                     subsample=0.8, random_state=0)


def shifted(X, seed):
    r = np.random.default_rng(seed)
    return pd.DataFrame(np.roll(X.to_numpy(), int(r.integers(52, 260)), axis=0), index=X.index, columns=X.columns)


IDEAS = {
    "изотоническая: разрыв": (GAP, IsoGap, 1),
    "изотоническая аддитивная: разрыв + Китай 1н": (CORE[["gap_dev", "china_1"]], IsoAdditive, 1),
    "LightGBM монотонный (L2)": (CORE, lgbm_mono, 2),
    "гауссовский процесс": (CORE, gp, 4),
    "kNN-аналоги по состоянию рынка": (CORE, knn, 1),
    "бустинг с абсолютной ошибкой": (CORE, gbr_l1, 2),
    "плацебо: изотоническая на сдвинутом разрыве": (shifted(GAP, 1), IsoGap, 1),
    "плацебо: LightGBM на сдвинутых признаках": (shifted(CORE, 2), lgbm_mono, 2),
    "плацебо: kNN на сдвинутых признаках": (shifted(CORE, 3), knn, 1),
}


def run(name, X, make, every):
    eng = DirectEngine(hist, T, sc.origins, H)
    try:
        return name, eng.to_levels(eng.run_sklearn(X, make, every=every))
    except Exception as e:                      # одна сломанная модель не должна ронять весь прогон
        print(f"{name}: ошибка {e}", flush=True)
        return name, None


res = Parallel(n_jobs=2)(delayed(run)(n, X, m, e) for n, (X, m, e) in IDEAS.items())
rows = []
for name, F in res:
    if F is None:
        continue
    rows.append({"модель": name, **sc.score(F)})
    np.save(OUT / "factory" / f"nl_{abs(hash(name)) % 10**8}.npy", F)
t = pd.DataFrame(rows).set_index("модель")
t.to_csv(OUT / "nonlinear_lab.csv")
pd.set_option("display.width", 250)
cols = ["к naive: sMAPE", "к naive: dev", "к naive: conf", "h1", "вместо bg: dev", "вместо bg: conf", "третьим: dev", "третьим: conf"]
print(t[cols].round(3).to_string())
