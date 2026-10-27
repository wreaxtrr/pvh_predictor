"""Специалисты по 1-й неделе, второй круг: календарь (неделя месяца), нефть, сырьё, фрахт поверх S5.

Протокол как в week1_lab.py, но сравниваем с текущим специалистом (S5): вариант принимается, только если
он лучше S5 на неделе 1 и на 2017–23, и на 2024–26. Контроль — S5 + столько же шумовых колонок.
    python scripts/week1_lab2.py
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
from pvh.models.week1 import Week1Classifier, f_strong_signals  # noqa: E402
from pvh import night_groups as NG  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402

cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
ext, oil = cfg["group_ids"]["china_external"], cfg["group_ids"]["oil"]


S5 = f_strong_signals(ext)


def plus(*fns):
    def f(panel, sid):
        return pd.concat([S5(panel, sid)] + [fn(panel, sid) for fn in fns], axis=1)
    return f


def noise(k, seed):
    def f(panel, sid):
        rng = np.random.default_rng(seed)
        return pd.DataFrame(rng.normal(size=(len(panel), k)), index=panel.index, columns=[f"n{i}" for i in range(k)])
    return f


up = ["x_fut_PP0_close", "x_fut_MA0_close", "x_fut_JM0_close", "x_fut_SC0_close"]
SETS = {
    "S5 (текущий)": S5,
    "S5 + неделя месяца цели": plus(NG.f_week_of_month_next()),
    "S5 + неделя месяца": plus(NG.f_week_of_month()),
    "S5 + нефть крупно": plus(D.f_big_moves(oil, ks=(1, 4))),
    "S5 + сырьё крупно": plus(D.f_big_moves(up, ks=(1,))),
    "S5 + фрахт": plus(I.f_returns(["x_frt_BDI", "x_frt_WCI"], ks=(1, 4))),
    "S5 + месяц": plus(I.f_month()),
    "S5 + неделя месяца цели + нефть": plus(NG.f_week_of_month_next(), D.f_big_moves(oil, ks=(1, 4))),
    "S5 + свои крупные шаги": plus(D.f_big_moves([T], ks=(1, 4))),
    "плацебо: S5 + 2 шума": plus(noise(2, 41)),
    "плацебо: S5 + 4 шума": plus(noise(4, 42)),
}
MODELS = {}
for sname, fn in SETS.items():
    for kind in ("logit", "lgbm"):
        m = Week1Classifier(fn, kind=kind)
        m.name = f"{sname} [{kind}]"
        MODELS[m.name] = m

with parallel_config(backend="loky", inner_max_num_threads=1):
    parts = Parallel(n_jobs=4)(delayed(_one_origin)(hist, T, MODELS, o, H) for o in origins)
rec = pd.concat([r for p in parts for r in p], ignore_index=True)
rec.to_csv(resolve(cfg["paths"]["outputs"]) / "week1_records2.csv", index=False)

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
    ref = h1[h1["model"] == "S5 (текущий) [logit]"].set_index("origin")["e"]
    dr = g.set_index("origin")["e"] - ref
    dv = g.set_index("origin")["dev"]
    rows.append({"специалист": m, "неделя 1": g["e"].mean(), "к naive 2017–23": d[g["dev"]].mean(),
                 "к S5 2017–23": dr[dv].mean(), "к S5 2024–26": dr[~dv].mean(),
                 "к naive 2024–26": d[~g["dev"]].mean(), "сдвигался, % недель": 100 * g["acted"].mean(),
                 "угадал направление, %": 100 * hit,
                 "вердикт": "лучше S5" if dr[dv].mean() < 0 and dr[~dv].mean() < 0 else "нет"})
res = pd.DataFrame(rows).set_index("специалист").sort_values("неделя 1").round(4)
pd.set_option("display.width", 220)
print(f"naive на неделе 1: {h1.groupby('model')['e_naive'].mean().iloc[0]:.4f}")
print(res.to_string())
log = ROOT / "docs" / "IDEAS_LOG.md"
run_no = 1 + (log.read_text(encoding="utf-8").count("## Специалисты по 1-й неделе, круг 2 (поверх S5), прогон ") if log.exists() else 0)
lines = [f"\n## Специалисты по 1-й неделе, круг 2 (поверх S5), прогон {run_no}\n",
         "| специалист | неделя 1 | к S5 2017–23 | к S5 2024–26 | сдвигался, % | угадал направление, % | вердикт |",
         "|---|---|---|---|---|---|---|"]
lines += [f"| {k} | {r['неделя 1']:.3f} | {r['к S5 2017–23']:+.4f} | {r['к S5 2024–26']:+.4f} | "
          f"{r['сдвигался, % недель']:.0f} | {r['угадал направление, %']:.0f} | {r['вердикт']} |" for k, r in res.iterrows()]
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
