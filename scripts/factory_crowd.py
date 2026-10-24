"""«Мудрость толпы» фабрики: среднее многих случайных идей без отбора по качеству.

Отбора нет, поэтому нет и подгонки: берём случайные N реальных идей из журнала и столько же плацебо, усредняем
прогнозы (в логах) и ставим среднее в сдачу третьим членом или вместо big_gaps. Если реальные группы признаков
в сумме что-то добавляют, «толпа» реальных идей будет лучше «толпы» плацебо на обоих периодах.

    python scripts/factory_crowd.py --n 150
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from pvh.autolab import DirectEngine, Scorer  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--jobs", type=int, default=2)
args = ap.parse_args()
cfg = load_config()
OUT = resolve(cfg["paths"]["outputs"]) / "factory"
T, H = cfg["target"], cfg["horizon"]
with open(OUT / "bank.pkl", "rb") as f:
    bank, origins = pickle.load(f)
long, panel = load_data(cfg)
hist = history_until(panel, cfg["origin"])
rec = pd.read_csv(resolve(cfg["paths"]["outputs"]) / "backtest_records.csv", parse_dates=["origin"])
sc = Scorer(rec, cfg["forecast"]["model"], regimes=REGIMES)
L = pd.read_csv(OUT / "ledger.csv")
rng = np.random.default_rng(7)
real = L[~L["плацебо"]].sample(args.n, random_state=1)
plac = L[L["плацебо"]].sample(args.n, random_state=2)


def features(spec):
    parts = []
    for g in spec["groups"]:
        X = bank[g]
        pl = spec["placebo"]
        if pl and g == pl["replace"]:
            r = np.random.default_rng(pl["seed"])
            if pl["kind"] == "noise":
                X = pd.DataFrame(r.normal(size=X.shape), index=X.index, columns=X.columns)
            else:
                X = pd.DataFrame(np.roll(X.to_numpy(), int(r.integers(52, 260)), axis=0), index=X.index, columns=X.columns)
        parts.append(X)
    return pd.concat(parts, axis=1)


def run(specs):
    out = []
    for s in specs:
        eng = DirectEngine(hist, T, origins, H, shrink=s["shrink"], winsor=s["winsor"], halflife=s["halflife"])
        out.append(np.log(eng.to_levels(eng.run(features(s), s["loss"]))))
    return out


def forecasts(df):
    specs = [json.loads(s) for s in df["spec"]]
    parts = Parallel(n_jobs=args.jobs)(delayed(run)(specs[i::args.jobs]) for i in range(args.jobs))
    return np.stack([f for p in parts for f in p])


LR, LP = forecasts(real), forecasts(plac)
rows = []
for name, Lx in (("реальные", LR), ("плацебо", LP)):
    for k in (10, 30, 100, args.n):
        for rep in range(5 if k < args.n else 1):
            idx = rng.choice(len(Lx), k, replace=False)
            F = np.exp(np.mean(Lx[idx], axis=0))
            r = sc.score(F)
            rows.append({"толпа": name, "идей": k, "повтор": rep, "sMAPE": r["к naive: sMAPE"],
                         "вместо bg: dev": r["вместо bg: dev"], "вместо bg: conf": r["вместо bg: conf"],
                         "третьим: dev": r["третьим: dev"], "третьим: conf": r["третьим: conf"]})
res = pd.DataFrame(rows)
res.to_csv(OUT / "crowd.csv", index=False)
pd.set_option("display.width", 200)
print(res.groupby(["толпа", "идей"]).mean(numeric_only=True).drop(columns="повтор").round(4).to_string())
