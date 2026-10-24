"""Фабрика идей: непрерывный случайный перебор на быстром движке с журналом и плацебо.

Идея = набор групп признаков (1–3, часто с «ядром») × потеря (L2/L1) × сила усадки × вес свежих данных × винзоризация.
Каждая четвёртая идея — плацебо: одна из групп заменена шумом или реальной группой, сдвинутой по времени по кругу
(сохраняет распределение и автокорреляцию, но рвёт связь с ценой). Каждая идея оценивается отдельно, вместо big_gaps
и третьим членом сдачи (autolab.Scorer). Журнал дописывается после каждой порции, перезапуск продолжает с места.

Находка (autolab.findings): идея из 10% лучших по 2017–23 должна быть лучше сдачи на 2017–23 и на 2024–26 обогнать
ВСЕ плацебо из тех же 10% лучших — поправка на то, что идей тысячи.

    python scripts/factory.py --hours 2 --jobs 3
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

from pvh.autolab import DirectEngine, Scorer, causality_check  # noqa: E402
from pvh.backtest import make_origins  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.night_groups import batch1_groups, batch2_groups  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=2.0)
ap.add_argument("--jobs", type=int, default=3)
ap.add_argument("--chunk", type=int, default=120)
ap.add_argument("--seed", type=int, default=None)
args = ap.parse_args()

cfg = load_config()
OUT = resolve(cfg["paths"]["outputs"]) / "factory"
OUT.mkdir(parents=True, exist_ok=True)
LEDGER = OUT / "ledger.csv"
T, H = cfg["target"], cfg["horizon"]


def param_groups(cfg):
    """Параметрические варианты «крупных» сигналов: порог, окно σ, длина изменения."""
    g = cfg["group_ids"]
    ext, oil, costs = g["china_external"], g["oil"], g["costs"]
    out = {}
    for k in (1.0, 1.25, 1.5, 2.0, 2.5):
        for w in (26, 52, 104):
            out[f"bigap_k{k}_w{w}"] = D.f_big_gaps(ext, k=k, window=w)
    series = {"china": ext, "spot": ["x_spot_V_usd"], "fut": ["x_fut_V0_usd"], "oil": oil, "naph": costs[:1],
              "eth": costs[1:2], "ma": ["x_fut_MA0_close"], "pp": ["x_fut_PP0_close"], "jm": ["x_fut_JM0_close"]}
    for nm, cols in series.items():
        for k in (1.5, 2.0, 2.5):
            for ks in ((1,), (2,), (4,), (1, 4)):
                out[f"bm_{nm}_k{k}_{'-'.join(map(str, ks))}"] = D.f_big_moves(cols, k=k, ks=ks)
    return out


bank_path = OUT / "bank.pkl"
if bank_path.exists():
    with open(bank_path, "rb") as f:
        bank, origins = pickle.load(f)
    long, panel = load_data(cfg)
    hist = history_until(panel, cfg["origin"])
else:
    long, panel = load_data(cfg)
    hist = history_until(panel, cfg["origin"])
    bt = cfg["backtest"]
    origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
    groups = {**batch1_groups(cfg, T), **batch2_groups(cfg, T), **param_groups(cfg)}
    groups = {k: v for k, v in groups.items() if not k.startswith("placebo")}     # плацебо фабрика делает сама
    cuts = [pd.Timestamp("2019-06-03"), pd.Timestamp("2022-09-05"), pd.Timestamp("2025-02-03")]
    bank = {}
    for name, fn in groups.items():
        try:
            X = fn(hist, T)
            if X.shape[1] and X.notna().sum().max() >= 60 and causality_check(fn, hist, T, cuts):
                bank[name] = X.add_prefix(name + ":")
            else:
                print("отброшена:", name, flush=True)
        except Exception as e:
            print("ошибка:", name, e, flush=True)
    with open(bank_path, "wb") as f:
        pickle.dump((bank, origins), f)
print(f"групп в банке: {len(bank)}", flush=True)

rec = pd.read_csv(resolve(cfg["paths"]["outputs"]) / "backtest_records.csv", parse_dates=["origin"])
scorer = Scorer(rec, cfg["forecast"]["model"], regimes=REGIMES)
assert (scorer.origins == pd.DatetimeIndex(origins)).all()

names = sorted(bank)
CORES = [["big_gaps"], ["catch_up_asym", "china_big"], ["big_gaps", "brent_big"], ["big_gaps", "china_big15"], []]


def make_spec(rng):
    core = CORES[rng.choice(len(CORES), p=[0.3, 0.15, 0.15, 0.15, 0.25])]
    n_add = int(rng.choice([1, 2, 3], p=[0.55, 0.3, 0.15]))
    add = [str(x) for x in rng.choice(names, n_add, replace=False)]
    spec = {"groups": list(dict.fromkeys(core + add)), "loss": str(rng.choice(["l1", "l2"])),
            "shrink": float(rng.choice([0.01, 0.05, 0.2, 1.0])), "halflife": [None, 104, 260][int(rng.integers(3))],
            "winsor": float(rng.choice([0.01, 0.05])), "placebo": None}
    if rng.random() < 0.25:
        kind = str(rng.choice(["noise", "shift"]))
        spec["placebo"] = {"kind": kind, "seed": int(rng.integers(1e9)), "replace": add[0]}
    return spec


def spec_key(spec):
    return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def features(spec, bank):
    parts = []
    for gname in spec["groups"]:
        X = bank[gname]
        pl = spec["placebo"]
        if pl and gname == pl["replace"]:
            r = np.random.default_rng(pl["seed"])
            if pl["kind"] == "noise":
                X = pd.DataFrame(r.normal(size=X.shape), index=X.index, columns=[f"placebo:{c}" for c in X.columns])
            else:                                       # сдвиг по кругу на 1–5 лет: распределение то же, связи нет
                shift = int(r.integers(52, 260))
                X = pd.DataFrame(np.roll(X.to_numpy(), shift, axis=0), index=X.index, columns=[f"placebo:{c}" for c in X.columns])
        parts.append(X)
    return pd.concat(parts, axis=1)


def run_chunk(specs, bank, hist, origins):
    out = []
    engines = {}
    for spec in specs:
        key = (spec["shrink"], spec["halflife"], spec["winsor"])
        if key not in engines:
            engines[key] = DirectEngine(hist, T, origins, H, shrink=spec["shrink"], winsor=spec["winsor"],
                                        halflife=spec["halflife"])
        eng = engines[key]
        out.append(eng.to_levels(eng.run(features(spec, bank), spec["loss"])))
    return out


done = set(pd.read_csv(LEDGER)["key"]) if LEDGER.exists() else set()
rng = np.random.default_rng(args.seed if args.seed is not None else int(time.time()))
t_end = time.time() + args.hours * 3600
n_total = 0
while time.time() < t_end:
    specs = []
    while len(specs) < args.chunk:
        s = make_spec(rng)
        k = spec_key(s)
        if k not in done:
            done.add(k)
            specs.append(s)
    parts = [specs[i::args.jobs] for i in range(args.jobs)]
    res = Parallel(n_jobs=args.jobs)(delayed(run_chunk)(p, bank, hist, origins) for p in parts)
    rows = []
    for p, r in zip(parts, res):
        for spec, F in zip(p, r):
            row = {"key": spec_key(spec), "идея": " + ".join(spec["groups"]) + f" [{spec['loss']}, λ={spec['shrink']}, "
                   f"hl={spec['halflife']}, w={spec['winsor']}]", "плацебо": spec["placebo"] is not None,
                   "spec": json.dumps(spec, ensure_ascii=False)}
            row.update({k: round(float(v), 5) for k, v in scorer.score(F).items()})
            rows.append(row)
    pd.DataFrame(rows).to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)
    n_total += len(rows)
    print(f"{time.strftime('%H:%M:%S')} +{len(rows)} идей, за прогон {n_total}, в журнале {len(done)}", flush=True)
