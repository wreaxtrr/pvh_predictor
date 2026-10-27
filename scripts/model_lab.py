"""Лаборатория самостоятельных моделей: новая модель «рабочая», если лучше naive по sMAPE и на 2017–2023,
и на 2024–2026, и ни в одном режиме рынка не хуже naive больше чем на 1 п.п. (тот же критерий, по которому
считаются рабочие модели в README). Плацебо должны провалиться.

    python scripts/model_lab.py [--only a,b]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed, parallel_config  # noqa: E402

from pvh.backtest import _one_origin, make_origins  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.idea_lab import SPLIT, path_smape  # noqa: E402
from pvh.models import build_model  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.models.analogs import AnalogsFeat  # noqa: E402
from pvh.models.direct import DirectTree  # noqa: E402
from pvh.models.ensemble import Ensemble  # noqa: E402
from pvh.models.tar import BandTAR, DynamicBeta  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only")
args = ap.parse_args()
cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
out = resolve(cfg["paths"]["outputs"])
g = cfg["group_ids"]
ext, oil = g["china_external"], g["oil"]


def curated(panel, sid):
    """6 отобранных признаков: разрыв и его крупная часть, крупные движения Китая и нефти, свой шаг."""
    a = D.f_big_gaps(ext)(panel, sid)
    b = D.f_big_moves(ext, ks=(1,))(panel, sid)
    o = D.f_big_moves(oil, ks=(4,))(panel, sid)
    gap = D.f_catch_up(ext)(panel, sid)[["gap_dev"]]
    own = D.log_price(panel, sid).diff().rename("own_r1")
    return pd.concat([gap, a[["gap_big_above", "gap_big_below"]], b, o, own], axis=1)


def china_state(panel, sid):
    F = D.f_catch_up(ext)(panel, sid)
    return F[["gap_dev", "lead_ret_1", "lead_ret_4", "own_ret_1"]]


MODELS = {
    "band_tar": BandTAR(ext),
    "band_tar_sym": BandTAR(ext, asymmetric=False),
    "dynamic_beta": DynamicBeta(ext),
    "lgbm_curated": DirectTree(curated, "lgbm_curated"),
    "analogs_china_state": AnalogsFeat(china_state),
    "blend_big_gaps_pressure_plus": Ensemble(["big_gaps", "pressure_plus"], builder=lambda n: build_model(n, cfg),
                                             name="blend"),
    "placebo_band_tar_gold": BandTAR(["x_fut_AU0_close"]),
    "big_gaps_hl104": D.DirectLinear(D.f_big_gaps(ext), "x", halflife=104),
    "big_gaps_k1": D.DirectLinear(D.f_big_gaps(ext, k=1.0), "x"),
    "big_gaps_k2": D.DirectLinear(D.f_big_gaps(ext, k=2.0), "x"),
    "placebo_big_gaps_k15_gold": D.DirectLinear(D.f_big_gaps(["x_fut_AU0_close"]), "x"),
}
if args.only:
    MODELS = {k: v for k, v in MODELS.items() if k in args.only.split(",")}
for k, m in MODELS.items():
    m.name = k

with parallel_config(backend="loky", inner_max_num_threads=1):
    parts = Parallel(n_jobs=4)(delayed(_one_origin)(hist, T, MODELS, o, H) for o in origins)
recm = pd.concat([r for p in parts for r in p], ignore_index=True)
path = out / "model_lab_records.csv"
if path.exists():
    old = pd.read_csv(path, parse_dates=["origin", "week_start"])
    recm = pd.concat([old[~old["model"].isin(MODELS)], recm], ignore_index=True)
recm.to_csv(path, index=False)

base = pd.read_csv(out / "backtest_records.csv", parse_dates=["origin", "week_start"])
s = path_smape(pd.concat([base[base["model"].isin(["naive", "ens_inv"])], recm], ignore_index=True))
rows = []
for m in MODELS:
    d = s[m] - s["naive"]
    reg = [d[(d.index >= a) & (d.index <= b)].mean() for _, a, b in REGIMES]
    a = (d[d.index < SPLIT].mean(), d[d.index >= SPLIT].mean())
    ok = a[0] < 0 and a[1] < 0 and max(reg) <= 1.0
    rows.append({"модель": m, "sMAPE": s[m].mean(), "к naive": d.mean(), "2017–23": a[0], "2024–26": a[1],
                 "худший режим": max(reg), "вердикт": "рабочая" if ok else "нет"})
res = pd.DataFrame(rows).set_index("модель").round(3)
pd.set_option("display.width", 200)
print(res.to_string())
log = ROOT / "docs" / "IDEAS_LOG.md"
run_no = 1 + (log.read_text(encoding="utf-8").count("## Самостоятельные модели, прогон ") if log.exists() else 0)
lines = [f"\n## Самостоятельные модели, прогон {run_no}\n",
         "Рабочая — лучше naive на 2017–23 и на 2024–26, худший режим ≤ +1 п.п.\n",
         "| модель | sMAPE | к naive | 2017–23 | 2024–26 | худший режим | вердикт |", "|---|---|---|---|---|---|---|"]
lines += [f"| {k} | {r['sMAPE']:.3f} | {r['к naive']:+.3f} | {r['2017–23']:+.3f} | {r['2024–26']:+.3f} | "
          f"{r['худший режим']:+.3f} | {r['вердикт']} |" for k, r in res.iterrows()]
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
