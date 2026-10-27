"""Специалисты по 1-й неделе: классификаторы направления шага (src/pvh/models/week1.py).

Протокол: показываем результат на 2017–23 и 2024–26 отдельно; специалист «работает», если на неделе 1
лучше naive на обоих периодах. Плацебо — тот же классификатор на шуме.
    python scripts/week1_lab.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed, parallel_config  # noqa: E402

from pvh import ideas as I  # noqa: E402
from pvh.backtest import _one_origin, make_origins  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.models.week1 import Week1Classifier  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402

cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
ext, oil = cfg["group_ids"]["china_external"], cfg["group_ids"]["oil"]


def s1(panel, sid):
    sp, fu = D.log_price(panel, "x_spot_V_usd"), D.log_price(panel, "x_fut_V0_usd")
    cu = D.f_catch_up(ext)(panel, sid)
    st = I.f_stale()(panel, sid)
    return pd.DataFrame({"spot_r1": sp.diff(), "fut_r1": fu.diff(), "fut_r2": fu.diff(2), "gap_dev": cu["gap_dev"],
                         "own_r1": cu["own_ret_1"], "stale": st["stale"]}, index=panel.index)


def s2(panel, sid):
    bg = D.f_big_gaps(ext)(panel, sid)[["gap_big_above", "gap_big_below"]]
    return pd.concat([s1(panel, sid), D.f_big_moves(ext)(panel, sid), bg], axis=1)


def s3(panel, sid):
    up = I.f_returns(["x_fut_PP0_close", "x_fut_MA0_close", "x_fut_JM0_close"] + oil, ks=(1,))(panel, sid)
    return pd.concat([s2(panel, sid), up], axis=1)


def s4(panel, sid):
    return pd.concat([s1(panel, sid), D.f_news(["pvc", "chlor_alkali", "kz_china_rail"])(panel, sid)], axis=1)


def s5(panel, sid):
    """Только сигналы, сильные по построению: крупные движения Китая и разрывы, последний шаг и «застой»."""
    bg = D.f_big_gaps(ext)(panel, sid)[["gap_big_above", "gap_big_below"]]
    st = I.f_stale()(panel, sid)
    return pd.concat([D.f_big_moves(ext, ks=(1, 2))(panel, sid), bg, st], axis=1)


def noise(panel, sid):
    rng = np.random.default_rng(31)
    return pd.DataFrame(rng.normal(size=(len(panel), 6)), index=panel.index, columns=[f"n{i}" for i in range(6)])


SETS = {"S1 Китай за неделю + разрыв + шаг": s1, "S2 + крупные движения и разрывы": s2, "S3 + сырьё выше по цепочке": s3,
        "S4 + новости": s4, "S5 только сильные сигналы": s5, "плацебо: шум": noise}
MODELS = {}
for sname, fn in SETS.items():
    for kind in ("logit", "lgbm"):
        m = Week1Classifier(fn, kind=kind)
        m.name = f"{sname} [{kind}]"
        MODELS[m.name] = m

with parallel_config(backend="loky", inner_max_num_threads=1):
    parts = Parallel(n_jobs=4)(delayed(_one_origin)(hist, T, MODELS, o, H) for o in origins)
rec = pd.concat([r for p in parts for r in p], ignore_index=True)
rec.to_csv(resolve(cfg["paths"]["outputs"]) / "week1_records.csv", index=False)

h1 = rec[rec["h"] == 1].copy()
h1["e"] = 200 * (h1["forecast"] - h1["actual"]).abs() / (h1["forecast"].abs() + h1["actual"].abs())
h1["e_naive"] = 200 * (h1["last_value"] - h1["actual"]).abs() / (h1["last_value"].abs() + h1["actual"].abs())
h1["dev"] = h1["origin"] < pd.Timestamp("2024-01-01")
h1["acted"] = (h1["forecast"] / h1["last_value"] - 1).abs() > 1e-6
rows = []
for m, g in h1.groupby("model"):
    d = g["e"] - g["e_naive"]
    act = g[g["acted"]]
    hit = (np.sign(act["forecast"] - act["last_value"]) == np.sign(act["actual"] - act["last_value"])).mean() if len(act) else np.nan
    rows.append({"специалист": m, "неделя 1": g["e"].mean(), "к naive 2017–23": d[g["dev"]].mean(),
                 "к naive 2024–26": d[~g["dev"]].mean(), "сдвигался, % недель": 100 * g["acted"].mean(),
                 "угадал направление, %": 100 * hit,
                 "вердикт": "работает" if d[g["dev"]].mean() < 0 and d[~g["dev"]].mean() < 0 else "нет"})
res = pd.DataFrame(rows).set_index("специалист").sort_values("неделя 1").round(4)
pd.set_option("display.width", 220)
print(f"naive на неделе 1: {h1.groupby('model')['e_naive'].mean().iloc[0]:.4f}")
print(res.to_string())
log = ROOT / "docs" / "IDEAS_LOG.md"
run_no = 1 + (log.read_text(encoding="utf-8").count("## Специалисты по 1-й неделе (классификатор направления), прогон ") if log.exists() else 0)
lines = [f"\n## Специалисты по 1-й неделе (классификатор направления), прогон {run_no}\n",
         "| специалист | неделя 1 | к naive 2017–23 | к naive 2024–26 | сдвигался, % | угадал направление, % | вердикт |",
         "|---|---|---|---|---|---|---|"]
lines += [f"| {k} | {r['неделя 1']:.3f} | {r['к naive 2017–23']:+.4f} | {r['к naive 2024–26']:+.4f} | "
          f"{r['сдвигался, % недель']:.0f} | {r['угадал направление, %']:.0f} | {r['вердикт']} |" for k, r in res.iterrows()]
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
