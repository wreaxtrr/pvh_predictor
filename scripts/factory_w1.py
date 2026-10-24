"""Фабрика для 1-й недели: случайные наборы признаков для классификатора направления (autolab.Week1Engine).

Набор = сильные сигналы S5 (как у week1_strong) + 1–2 группы из банка фабрики, либо 1–3 группы без S5;
сила регуляризации C. Каждый четвёртый набор — плацебо (группа заменена шумом или сдвинута по кругу).
Сравнение — с week1_strong на неделе 1, отдельно 2017–23 и 2024–26. Журнал: outputs/factory/ledger_w1.csv.

    python scripts/factory_w1.py --hours 2 --jobs 2
"""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from pvh.autolab import Scorer, Week1Engine, smape_matrix  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models.week1 import f_strong_signals  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=2.0)
ap.add_argument("--jobs", type=int, default=2)
ap.add_argument("--chunk", type=int, default=24)
ap.add_argument("--seed", type=int, default=None)
args = ap.parse_args()

cfg = load_config()
OUT = resolve(cfg["paths"]["outputs"]) / "factory"
LEDGER = OUT / "ledger_w1.csv"
T = cfg["target"]
with open(OUT / "bank.pkl", "rb") as f:
    bank, origins = pickle.load(f)
long, panel = load_data(cfg)
hist = history_until(panel, cfg["origin"])
bank["S5"] = f_strong_signals(cfg["group_ids"]["china_external"])(hist, T).add_prefix("S5:")
rec = pd.read_csv(resolve(cfg["paths"]["outputs"]) / "backtest_records.csv", parse_dates=["origin"])
sc = Scorer(rec, cfg["forecast"]["model"])
e_w1 = smape_matrix(sc.W1[:, :1], sc.A[:, :1])[:, 0]
e_nv = sc.E_naive[:, 0]
names = sorted(k for k in bank if k != "S5")


def make_spec(rng):
    with_s5 = rng.random() < 0.7
    n_add = int(rng.choice([1, 2], p=[0.7, 0.3])) if with_s5 else int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
    add = [str(x) for x in rng.choice(names, n_add, replace=False)]
    spec = {"groups": (["S5"] if with_s5 else []) + add, "C": float(rng.choice([0.1, 0.3, 1.0])), "placebo": None}
    if rng.random() < 0.25:
        spec["placebo"] = {"kind": str(rng.choice(["noise", "shift"])), "seed": int(rng.integers(1e9)), "replace": add[0]}
    return spec


def key(spec):
    return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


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


def run_chunk(specs):
    eng = Week1Engine(hist, T, origins)
    return [eng.run(features(s), C=s["C"]) for s in specs]


dev = sc.dev
done = set(pd.read_csv(LEDGER)["key"]) if LEDGER.exists() else set()
rng = np.random.default_rng(args.seed if args.seed is not None else int(time.time()))
t_end = time.time() + args.hours * 3600
while time.time() < t_end:
    specs = []
    while len(specs) < args.chunk:
        s = make_spec(rng)
        if key(s) not in done:
            done.add(key(s))
            specs.append(s)
    parts = [specs[i::args.jobs] for i in range(args.jobs)]
    res = Parallel(n_jobs=args.jobs)(delayed(run_chunk)(p) for p in parts)
    rows = []
    for p, r in zip(parts, res):
        for s, f in zip(p, r):
            e = 200 * np.abs(f - sc.A[:, 0]) / (np.abs(f) + np.abs(sc.A[:, 0]))
            moved = np.abs(f / sc.NAIVE[:, 0] - 1) > 1e-6
            rows.append({"key": key(s), "идея": " + ".join(s["groups"]) + f" [C={s['C']}]", "плацебо": s["placebo"] is not None,
                         "spec": json.dumps(s, ensure_ascii=False), "h1": np.nanmean(e),
                         "к S5: dev": np.nanmean((e - e_w1)[dev]), "к S5: conf": np.nanmean((e - e_w1)[~dev]),
                         "к naive: dev": np.nanmean((e - e_nv)[dev]), "к naive: conf": np.nanmean((e - e_nv)[~dev]),
                         "сдвигался, %": 100 * moved.mean()})
    pd.DataFrame(rows).round(5).to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)
    print(f"{time.strftime('%H:%M:%S')} +{len(rows)}, в журнале {len(done)}", flush=True)
