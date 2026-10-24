"""Развилка режимов: что предсказывают сейчас варианты, по-разному реагирующие на разрыв с Китаем, и как они
отработали на 2017–23 и 2024–26. Результат: outputs/alternatives_now.csv (его показывает итоговый ноутбук).

    python scripts/regime_fork.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import DirectEngine, Scorer  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models import Context, build_model  # noqa: E402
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
ctx = Context(hist, T, cfg["origin"], H)
last = float(ctx.y().iloc[-1])
now = {m: np.asarray(build_model(m, cfg).predict(ctx))
       for m in [cfg["forecast"]["model"], "big_gaps", "pressure_plus", "week1_strong", "naive"]}
W = sc.W[0]


def blend_now(members):
    return np.exp((1 - W) * np.log(now["week1_strong"]) + W * np.mean([np.log(m) for m in members], axis=0))


rows = []


def add(name, F_backtest, f_now):
    r = sc._cmp(F_backtest, sc.s_naive, "")[0]
    rows.append({"вариант": name, "sMAPE": r["sMAPE"], "к naive 2017–23": r["dev"], "к naive 2024–26": r["conf"],
                 **{f"сейчас h{h}, %": 100 * (f_now[h - 1] / last - 1) for h in (1, 4, 13)}})


add("сдача (horizon_blend)", sc.SUB, now[cfg["forecast"]["model"]])
add("big_gaps", sc.BG, now["big_gaps"])
add("pressure_plus", sc.PP, now["pressure_plus"])
cu = D.f_catch_up(cfg["group_ids"]["china_external"])(hist, T)
e_bt, e_now = DirectEngine(hist, T, sc.origins, H), DirectEngine(hist, T, [cfg["origin"]], H)
for name, X in {"разрыв + Китай 1н, L2": cu[["gap_dev", "lead_ret_1"]], "разрыв целиком, L2": cu[["gap_dev"]]}.items():
    F_bt, f_now = e_bt.to_levels(e_bt.run(X, "l2")), e_now.to_levels(e_now.run(X, "l2"))[0]
    add(name, F_bt, f_now)
    add(f"сдача с «{name}» вместо big_gaps", sc.blend([F_bt, sc.PP]), blend_now([f_now, now["pressure_plus"]]))
chg, chg_now = np.log(sc.SUB) - np.log(sc.NAIVE), np.log(now[cfg["forecast"]["model"]] / last)
for a in (1.2, 1.5):
    add(f"сдача, изменение ×{a}", sc.NAIVE * np.exp(a * chg), last * np.exp(a * chg_now))
add("naive", sc.NAIVE, now["naive"])
table = pd.DataFrame(rows).set_index("вариант").round(2)
table.to_csv(OUT / "alternatives_now.csv")
pd.set_option("display.width", 250)
print(table.to_string())
