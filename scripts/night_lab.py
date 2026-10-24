"""Ночной массовый перебор идей на быстром движке (src/pvh/autolab.py).

Протокол (зафиксирован до запуска):
  1. Все идеи считаются одинаково: rolling-origin 242 даты, direct-регрессия L2 (Ridge) или L1 (медианная).
  2. Отбор — только по 2017–2023. Подтверждение — на 2024–2026, который при отборе не используется.
  3. Плацебо (шум, Луна, биткоин, золото, случайные «разрывы») идут через тот же конвейер:
     доля плацебо, прошедших и отбор, и подтверждение, — оценка доли случайных «находок».
Результаты: outputs/night/*.csv, прогнозы — outputs/night/forecasts.npz.

    python scripts/night_lab.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from pvh.autolab import DirectEngine, causality_check, smape_matrix  # noqa: E402
from pvh.backtest import make_origins  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.night_groups import batch1_groups  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

t_start = time.time()
cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
OUT = resolve(cfg["paths"]["outputs"]) / "night"
OUT.mkdir(parents=True, exist_ok=True)


GROUPS = batch1_groups(cfg, T)

# ---- банк признаков с проверкой причинности
cuts = [pd.Timestamp("2019-06-03"), pd.Timestamp("2022-09-05"), pd.Timestamp("2025-02-03")]
bank, dropped = {}, []
for name, fn in GROUPS.items():
    try:
        X = fn(hist, T)
        if X.shape[1] == 0 or X.notna().sum().max() < 60:
            dropped.append((name, "нет данных"))
            continue
        if not name.startswith("placebo_noise") and not causality_check(fn, hist, T, cuts):
            dropped.append((name, "НЕ ПРОШЛА ПРОВЕРКУ ПРИЧИННОСТИ"))
            continue
        bank[name] = X.add_prefix(name + ":")
    except Exception as e:
        dropped.append((name, f"ошибка: {e}"))
print(f"групп признаков: {len(bank)}, отброшено: {dropped}", flush=True)

eng = DirectEngine(hist, T, origins, H)
rec = pd.read_csv(resolve(cfg["paths"]["outputs"]) / "backtest_records.csv", parse_dates=["origin"])
A = rec[rec.model == "naive"].pivot(index="origin", columns="h", values="actual").reindex(eng.origins).to_numpy()
NAIVE = np.repeat(np.exp(eng.d0)[:, None], H, axis=1)
SUB = rec[rec.model == cfg["forecast"]["model"]].pivot(index="origin", columns="h", values="forecast").reindex(eng.origins).to_numpy()

real = [n for n in bank if not n.startswith("placebo")]
plac = [n for n in bank if n.startswith("placebo")]
core_gap, core_cu = ["big_gaps"], ["catch_up_asym", "china_big"]
rng = np.random.default_rng(2026)
IDEAS = []
for loss in ("l2", "l1"):
    for n in real + plac:
        IDEAS.append((f"{n} [{loss}]", [n], loss))
        if n not in core_gap:
            IDEAS.append((f"big_gaps + {n} [{loss}]", core_gap + [n], loss))
        if n not in core_cu:
            IDEAS.append((f"catch_up_big + {n} [{loss}]", core_cu + [n], loss))
    for k in range(40):
        tri = list(rng.choice(real, 3, replace=False))
        IDEAS.append((f"тройка {'+'.join(tri)} [{loss}]", tri, loss))
print(f"идей к прогону: {len(IDEAS)}", flush=True)


def run_chunk(chunk, bank, eng):
    out = []
    for name, groups, loss in chunk:
        X = pd.concat([bank[gname] for gname in groups], axis=1)
        out.append((name, eng.to_levels(eng.run(X, loss))))
    return out


t0 = time.time()
chunks = [IDEAS[i::8] for i in range(8)]           # данные пересылаются в процессы 8 раз, а не на каждую идею
parts = Parallel(n_jobs=4)(delayed(run_chunk)(c, bank, eng) for c in chunks)
by_name = {n: F for part in parts for n, F in part}
res = [(n, by_name[n]) for n, _, _ in IDEAS]
print(f"прогон: {time.time() - t0:.0f} c", flush=True)

dev = eng.origins < pd.Timestamp("2024-01-01")
S_naive, S_sub = np.nanmean(smape_matrix(NAIVE, A), axis=1), np.nanmean(smape_matrix(SUB, A), axis=1)
h1_naive = smape_matrix(NAIVE, A)[:, 0]
reg_masks = [(eng.origins >= a) & (eng.origins <= b) for _, a, b in REGIMES]
rows, store = [], {}
for (name, groups, loss), (_, F) in zip(IDEAS, res):
    E = smape_matrix(F, A)
    s, h1 = np.nanmean(E, axis=1), E[:, 0]
    dn = s - S_naive
    rows.append({"идея": name, "плацебо": any(gg.startswith("placebo") for gg in groups), "loss": loss,
                 "семейство": "одиночная" if len(groups) == 1 else ("тройка" if name.startswith("тройка") else "ядро+группа"),
                 "sMAPE": np.nanmean(s), "dev к naive": np.nanmean(dn[dev]), "conf к naive": np.nanmean(dn[~dev]),
                 "dev к сдаче": np.nanmean((s - S_sub)[dev]), "conf к сдаче": np.nanmean((s - S_sub)[~dev]),
                 "h1": np.nanmean(h1), "dev h1 к naive": np.nanmean((h1 - h1_naive)[dev]),
                 "conf h1 к naive": np.nanmean((h1 - h1_naive)[~dev]),
                 "худший режим": max(np.nanmean(dn[m]) for m in reg_masks)})
    store[name] = F
pd.DataFrame(rows).to_csv(OUT / "ideas.csv", index=False)
np.savez_compressed(OUT / "forecasts.npz", names=np.array(list(store)), F=np.stack(list(store.values())),
                    A=A, origins=eng.origins.astype("datetime64[ns]").to_numpy(), naive=NAIVE, sub=SUB)
print(f"готово за {time.time() - t_start:.0f} c -> {OUT}", flush=True)
