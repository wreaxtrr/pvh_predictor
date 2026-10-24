"""Вторая ночь: новые источники (фрахт, STEO, погода, мировой фон), календарь, структурные идеи —
и проверка каждой идеи не только отдельно, но и в составе сдачи.

Протокол тот же, что в night_lab.py (зафиксирован до запуска): отбор по 2017–2023, подтверждение на 2024–2026,
плацебо идут через все те же семейства. Для каждой идеи F считаются три варианта:
  отдельно               — F сама по себе;
  «вместо big_gaps»       — сдача, где big_gaps заменён на F: HorizonBlend(week1_strong, [F, pressure_plus]);
  «третьим членом»        — HorizonBlend(week1_strong, [big_gaps, pressure_plus, F]).
Идея улучшает сдачу, только если вариант лучше сдачи и на 2017–23, и на 2024–26.

    python scripts/night_lab2.py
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
from pvh.night_groups import batch1_groups, batch2_groups  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

t_start = time.time()
cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
OUT = resolve(cfg["paths"]["outputs"]) / "night2"
OUT.mkdir(parents=True, exist_ok=True)

G1, G2 = batch1_groups(cfg, T), batch2_groups(cfg, T)
GROUPS = {**G1, **G2}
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


def mat(model, col="forecast"):
    return rec[rec.model == model].pivot(index="origin", columns="h", values=col).reindex(eng.origins).to_numpy()


A, SUB = mat("naive", "actual"), mat(cfg["forecast"]["model"])
W1, PP, BG = mat("week1_strong"), mat("pressure_plus"), mat("big_gaps")
NAIVE = np.repeat(np.exp(eng.d0)[:, None], H, axis=1)
W = np.clip(np.arange(H) / 3.0, 0, 1)[None, :]


def hblend(anchor, members):
    return np.exp((1 - W) * np.log(anchor) + W * np.mean([np.log(m) for m in members], axis=0))


assert np.nanmax(np.abs(hblend(W1, [BG, PP]) - SUB)) < 1e-8, "сборка сдачи из записей не совпала"

new_real = [n for n in bank if n in G2 and not n.startswith("placebo")]
new_plac = [n for n in bank if n in G2 and n.startswith("placebo")]
all_real = [n for n in bank if not n.startswith("placebo")]
all_plac = [n for n in bank if n.startswith("placebo")]
rng = np.random.default_rng(2027)
IDEAS = []
for loss in ("l2", "l1"):
    for n in new_real + new_plac:
        IDEAS.append((f"{n} [{loss}]", [n], loss))
        IDEAS.append((f"big_gaps + {n} [{loss}]", ["big_gaps", n], loss))
for n in all_real + all_plac:
    if n not in ("big_gaps", "brent_big"):
        IDEAS.append((f"big_gaps + brent_big + {n} [l1]", ["big_gaps", "brent_big", n], "l1"))
    if n not in ("big_gaps", "china_big15"):
        IDEAS.append((f"big_gaps + china_big15 + {n} [l1]", ["big_gaps", "china_big15", n], "l1"))
for loss in ("l2", "l1"):
    for k in range(40):
        quad = list(rng.choice(all_real, 4, replace=False))
        IDEAS.append((f"четвёрка {'+'.join(quad)} [{loss}]", quad, loss))
print(f"идей к прогону: {len(IDEAS)}", flush=True)


def run_chunk(chunk, bank, eng):
    out = []
    for name, groups, loss in chunk:
        X = pd.concat([bank[gname] for gname in groups], axis=1)
        out.append((name, eng.to_levels(eng.run(X, loss))))
    return out


t0 = time.time()
chunks = [IDEAS[i::8] for i in range(8)]
parts = Parallel(n_jobs=4)(delayed(run_chunk)(c, bank, eng) for c in chunks)
by_name = {n: F for part in parts for n, F in part}
print(f"прогон: {time.time() - t0:.0f} c", flush=True)

dev = eng.origins < pd.Timestamp("2024-01-01")
E_naive, E_sub = smape_matrix(NAIVE, A), smape_matrix(SUB, A)
S_naive, S_sub = np.nanmean(E_naive, axis=1), np.nanmean(E_sub, axis=1)
reg_masks = [(eng.origins >= a) & (eng.origins <= b) for _, a, b in REGIMES]


def scores(F, prefix):
    E = smape_matrix(F, A)
    s = np.nanmean(E, axis=1)
    return {f"{prefix}sMAPE": np.nanmean(s), f"{prefix}dev к сдаче": np.nanmean((s - S_sub)[dev]),
            f"{prefix}conf к сдаче": np.nanmean((s - S_sub)[~dev]),
            f"{prefix}худший режим к сдаче": max(np.nanmean((s - S_sub)[m]) for m in reg_masks)}


rows, store = [], {}
for name, groups, loss in IDEAS:
    F = by_name[name]
    E = smape_matrix(F, A)
    s, h1 = np.nanmean(E, axis=1), E[:, 0]
    row = {"идея": name, "плацебо": any(gg.startswith("placebo") for gg in groups), "loss": loss,
           "новые данные": any(gg in G2 for gg in groups),
           "sMAPE": np.nanmean(s), "dev к naive": np.nanmean((s - S_naive)[dev]), "conf к naive": np.nanmean((s - S_naive)[~dev]),
           "dev к сдаче": np.nanmean((s - S_sub)[dev]), "conf к сдаче": np.nanmean((s - S_sub)[~dev]),
           "h1": np.nanmean(h1), "dev h1 к naive": np.nanmean((h1 - E_naive[:, 0])[dev]),
           "conf h1 к naive": np.nanmean((h1 - E_naive[:, 0])[~dev])}
    row.update(scores(F, ""))
    row.update(scores(hblend(W1, [F, PP]), "вместо bg: "))
    row.update(scores(hblend(W1, [BG, PP, F]), "третьим: "))
    rows.append(row)
    store[name] = F
res = pd.DataFrame(rows)
res.to_csv(OUT / "ideas.csv", index=False)
np.savez_compressed(OUT / "forecasts.npz", names=np.array(list(store)), F=np.stack(list(store.values())),
                    A=A, origins=eng.origins.astype("datetime64[ns]").to_numpy(), naive=NAIVE, sub=SUB)

# ---- сводка: доля прошедших отбор и подтверждение, реальные идеи против плацебо
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
for v in ["", "вместо bg: ", "третьим: "]:
    ok = (res[f"{v}dev к сдаче"] < 0) & (res[f"{v}conf к сдаче"] < 0)
    print(f"\n[{v or 'отдельно: '}] лучше сдачи на обоих периодах: реальные {ok[~res['плацебо']].mean():.1%} "
          f"({ok[~res['плацебо']].sum()}), плацебо {ok[res['плацебо']].mean():.1%} ({ok[res['плацебо']].sum()})")
    top = res[~res["плацебо"]].sort_values(f"{v}dev к сдаче").head(10)
    print(top[["идея", f"{v}sMAPE", f"{v}dev к сдаче", f"{v}conf к сдаче", f"{v}худший режим к сдаче"]].round(4).to_string())
print(f"готово за {time.time() - t_start:.0f} c -> {OUT}", flush=True)
