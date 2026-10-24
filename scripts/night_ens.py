"""Ансамбли из сотен моделей: зарегистрированные модели + идеи обеих ночей (outputs/night*/forecasts.npz).

Протокол (зафиксирован до запуска): состав и веса выбираются только по 2017–2023, итог показываем на 2024–2026.
Все ансамбли строятся как сдача — неделя 1 от week1_strong, дальше плавный переход к среднему членов
(HorizonBlend). Порог «находки»: ансамбль должен быть лучше сдачи на обоих периодах и обогнать 5% лучших
случайных составов той же величины на 2024–26 (иначе это неотличимо от удачного случайного набора).

    python scripts/night_ens.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import smape_matrix  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402

cfg = load_config()
OUT = resolve(cfg["paths"]["outputs"])
H = cfg["horizon"]
rec = pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"])
origins = pd.DatetimeIndex(sorted(rec["origin"].unique()))


def mat(model, col="forecast"):
    return rec[rec.model == model].pivot(index="origin", columns="h", values=col).reindex(origins).to_numpy()


A, SUB, W1 = mat("naive", "actual"), mat(cfg["forecast"]["model"]), mat("week1_strong")
BG, PP = mat("big_gaps"), mat("pressure_plus")
W = np.clip(np.arange(H) / 3.0, 0, 1)[None, :]
dev = origins < pd.Timestamp("2024-01-01")
S_sub = np.nanmean(smape_matrix(SUB, A), axis=1)

# ---- пул кандидатов
pool = {}
skip = {"horizon_blend", "horizon_blend_naive", "week1_strong", "naive"}
for m in rec["model"].unique():
    if m not in skip and not m.startswith("ens_"):
        pool[f"[модель] {m}"] = mat(m)
for night in ("night", "night2"):
    z = np.load(OUT / night / "forecasts.npz", allow_pickle=True)
    assert (pd.DatetimeIndex(z["origins"]) == origins).all()
    ideas = pd.read_csv(OUT / night / "ideas.csv")
    real = set(ideas.loc[~ideas["плацебо"], "идея"])
    for n, F in zip(z["names"], z["F"]):
        if n in real:
            pool[f"[{night}] {n}"] = F
names = list(pool)
L = np.stack([np.log(np.clip(pool[n], 1e-9, None)) for n in names])        # [кандидат, дата, h]
L = np.where(np.isfinite(L), L, np.log(SUB)[None])
print(f"кандидатов в пуле: {len(names)}", flush=True)


def blend_from_log(mean_log):
    return np.exp((1 - W) * np.log(W1) + W * mean_log)


def evaluate(F):
    s = np.nanmean(smape_matrix(F, A), axis=1)
    d = s - S_sub
    return np.nanmean(s), np.nanmean(d[dev]), np.nanmean(d[~dev])


rows = []

# 1) переразвесовка двух членов сдачи: объясняет ли вес big_gaps против pressure_plus весь выигрыш
for a in (0.0, 0.25, 0.33, 0.5, 0.67, 0.75, 1.0):
    s, dd, dc = evaluate(blend_from_log(a * np.log(BG) + (1 - a) * np.log(PP)))
    rows.append({"ансамбль": f"вес big_gaps {a:.2f}, pressure_plus {1 - a:.2f}", "семейство": "переразвесовка",
                 "sMAPE": s, "dev к сдаче": dd, "conf к сдаче": dc})

# 2) top-K по 2017–23 (каждый кандидат — в составе HorizonBlend отдельно)
solo_dev = np.array([np.nanmean((np.nanmean(smape_matrix(blend_from_log(L[i]), A), axis=1) - S_sub)[dev])
                     for i in range(len(names))])
order = np.argsort(solo_dev)
for K in (2, 3, 5, 10, 20, 50, 100):
    idx = order[:K]
    for how in ("среднее", "медиана"):
        ml = L[idx].mean(axis=0) if how == "среднее" else np.median(L[idx], axis=0)
        s, dd, dc = evaluate(blend_from_log(ml))
        rows.append({"ансамбль": f"top-{K} по 2017–23, {how}", "семейство": "top-K", "sMAPE": s,
                     "dev к сдаче": dd, "conf к сдаче": dc, "состав": "; ".join(names[i] for i in idx[:5])})

# 3) жадный отбор с возвращением (Caruana): каждый шаг добавляет кандидата, лучше всего улучшающего 2017–23
for start_members in (["[модель] big_gaps", "[модель] pressure_plus"], []):
    cur = [names.index(n) for n in start_members]
    for step in range(1, 31):
        best, best_v = None, np.inf
        base = L[cur].sum(axis=0) if cur else 0.0
        for i in range(len(names)):
            ml = (base + L[i]) / (len(cur) + 1)
            s = np.nanmean(smape_matrix(blend_from_log(ml), A)[dev], axis=1)
            v = np.nanmean(s)
            if v < best_v:
                best, best_v = i, v
        cur.append(best)
        if step in (1, 2, 3, 5, 10, 20, 30):
            s, dd, dc = evaluate(blend_from_log(L[cur].mean(axis=0)))
            lab = "от сдачи" if start_members else "с нуля"
            rows.append({"ансамбль": f"жадный отбор {lab}, {len(cur)} членов", "семейство": "жадный",
                         "sMAPE": s, "dev к сдаче": dd, "conf к сдаче": dc,
                         "состав": "; ".join(pd.Series([names[i] for i in cur]).value_counts().head(6).index)})

# 4) случайные составы — порог «находки»
rng = np.random.default_rng(99)
rand = {}
for K in (3, 5, 10):
    vals = []
    for _ in range(400):
        idx = rng.choice(len(names), K, replace=False)
        vals.append(evaluate(blend_from_log(L[idx].mean(axis=0)))[1:])
    rand[K] = np.array(vals)
thr_dev = min(np.quantile(v[:, 0], 0.05) for v in rand.values())
thr_conf = min(np.quantile(v[:, 1], 0.05) for v in rand.values())

res = pd.DataFrame(rows)
res["лучше сдачи на обоих"] = (res["dev к сдаче"] < 0) & (res["conf к сдаче"] < 0)
res["находка (сильнее 95% случайных)"] = res["лучше сдачи на обоих"] & (res["conf к сдаче"] < thr_conf)
res.to_csv(OUT / "night2" / "ensembles.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
print(f"порог случайных составов (5% лучших): 2017–23 {thr_dev:+.4f}, 2024–26 {thr_conf:+.4f}")
print(res.drop(columns=["состав"]).round(4).to_string())
print(res.loc[res["семейство"] == "жадный", ["ансамбль", "состав"]].to_string())
