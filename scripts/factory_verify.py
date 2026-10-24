"""Проверка кандидатов фабрики на устойчивость к гиперпараметрам (предрегистрировано).

Для каждого кандидата (и для такого же числа лучших плацебо — калибровка) прогоняются все 48 сочетаний
потеря × усадка × вес свежих данных × винзоризация при тех же группах признаков. Кандидат устойчив, если
вариант сдачи лучше сдачи на 2017–23 и на 2024–26 в ≥ 75% сочетаний. Принимается, только если устойчивых
реальных заметно больше, чем устойчивых плацебо.

    python scripts/factory_verify.py --top 8
"""
import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from pvh.autolab import DirectEngine, Scorer, findings  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--top", type=int, default=8)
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
scorer = Scorer(rec, cfg["forecast"]["model"], regimes=REGIMES)
ledger = pd.read_csv(OUT / "ledger.csv")

GRID = list(itertools.product(["l1", "l2"], [0.01, 0.05, 0.2, 1.0], [None, 104, 260], [0.01, 0.05]))


def features(spec):
    parts = []
    for gname in spec["groups"]:
        X = bank[gname]
        pl = spec["placebo"]
        if pl and gname == pl["replace"]:
            r = np.random.default_rng(pl["seed"])
            if pl["kind"] == "noise":
                X = pd.DataFrame(r.normal(size=X.shape), index=X.index, columns=X.columns)
            else:
                X = pd.DataFrame(np.roll(X.to_numpy(), int(r.integers(52, 260)), axis=0), index=X.index, columns=X.columns)
        parts.append(X)
    return pd.concat(parts, axis=1)


def neighborhood(spec, variant):
    X = features(spec)
    hits = []
    for loss, shrink, hl, w in GRID:
        eng = DirectEngine(hist, T, origins, H, shrink=shrink, winsor=w, halflife=hl)
        r = scorer.score(eng.to_levels(eng.run(X, loss)))
        hits.append((r[f"{variant}dev"] < 0) and (r[f"{variant}conf"] < 0))
    return float(np.mean(hits))


rows = []
for variant in ["отдельно к сдаче: ", "вместо bg: ", "третьим: "]:
    d, c = f"{variant}dev", f"{variant}conf"
    cand = findings(ledger, variant)
    cut = ledger[d].quantile(0.1)
    top = ledger[(ledger[d] <= cut) & (ledger[d] < 0)]
    real = top[~top["плацебо"]].sort_values(c).drop_duplicates("идея").head(args.top)
    plac = top[top["плацебо"]].sort_values(c).head(args.top)
    jobs = [(r, variant, "реальная") for _, r in real.iterrows()] + [(r, variant, "плацебо") for _, r in plac.iterrows()]
    shares = Parallel(n_jobs=args.jobs)(delayed(neighborhood)(json.loads(r["spec"]), v) for r, v, _ in jobs)
    for (r, v, kind), sh in zip(jobs, shares):
        rows.append({"вариант": v.strip(": "), "тип": kind, "идея": r["идея"], "dev": r[d], "conf": r[c],
                     "в кандидатах": r["key"] in set(cand["key"]), "доля соседей лучше сдачи на обоих": sh,
                     "устойчива": sh >= 0.75})
    print(variant, "готово", flush=True)
res = pd.DataFrame(rows)
res.to_csv(OUT / "verify.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
print(res.round(3).to_string())
print(res.groupby(["вариант", "тип"])["устойчива"].agg(["sum", "count"]))
