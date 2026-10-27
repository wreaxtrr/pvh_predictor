"""Прогнать идеи из каталога (src/pvh/ideas.py) через бэктест и вынести вердикты в журнал.

    python run.py backtest                      # записи кандидатов ансамбля и naive
    python scripts/idea_lab_run.py [--only a,b] [--placebos 20]
Результат: outputs/ideas_records.csv, outputs/ideas_verdicts.csv, docs/IDEAS_LOG.md (дописывается).
Правила вердикта — src/pvh/idea_lab.py.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from joblib import Parallel, delayed, parallel_config  # noqa: E402

from pvh.backtest import _one_origin, make_origins  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.idea_lab import deltas, judge, lin, placebo_thresholds  # noqa: E402
from pvh.ideas import catalog, f_noise  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only")
ap.add_argument("--placebos", type=int, default=20)
ap.add_argument("--n-jobs", type=int, default=4)
args = ap.parse_args()

cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
out = resolve(cfg["paths"]["outputs"])
rec_path = out / "ideas_records.csv"
old = pd.read_csv(rec_path, parse_dates=["origin", "week_start"]) if rec_path.exists() else None

core_f = D.f_catch_up_asym(cfg["group_ids"]["china_external"])
ideas = catalog(cfg)
if args.only:
    ideas = [i for i in ideas if i.name in args.only.split(",")]
models = {"core": lin(core_f, "core")}
for i in ideas:
    models[i.name] = lin(i.features, i.name, cfg["models"]["pool"] if i.pooled else ())
    models[f"{i.name}+core"] = lin(D.combine(core_f, i.features), f"{i.name}+core")
noise_names = [f"noise_{k}" for k in range(1, args.placebos + 1)]
have = set(old["model"]) if old is not None else set()
for k, n in enumerate(noise_names, 1):          # нулевое распределение: считаем один раз, дальше берём из файла
    if n not in have or f"{n}+core" not in have:
        models[n] = lin(f_noise(seed=1000 + k), n)
        models[f"{n}+core"] = lin(D.combine(core_f, f_noise(seed=1000 + k)), f"{n}+core")

t0 = time.time()
with parallel_config(backend="loky", inner_max_num_threads=1):
    parts = Parallel(n_jobs=args.n_jobs)(delayed(_one_origin)(hist, T, models, o, H) for o in origins)
rec = pd.concat([r for p in parts for r in p], ignore_index=True)
print(f"{len(models)} моделей × {len(origins)} дат: {time.time() - t0:.0f} c")
if old is not None:
    rec = pd.concat([old[~old["model"].isin(models)], rec], ignore_index=True)
rec.to_csv(rec_path, index=False)

base = pd.read_csv(out / "backtest_records.csv", parse_dates=["origin", "week_start"])
cands = [m for m in cfg["stack"]["candidates"] if m in set(base["model"])]
pool = pd.concat([base[base["model"].isin(cands + ["naive"])], rec], ignore_index=True)

null = [deltas(pool, n, cands, "core") for n in noise_names]
th = placebo_thresholds(null)
print("порог плацебо (5%):", {k: tuple(round(x, 3) for x in v) for k, v in th.items()})
fmt = lambda t: f"{t[0]:+.3f} / {t[1]:+.3f}" if t else ""   # noqa: E731
rows = []
for i in ideas:
    dl = deltas(pool, i.name, cands, "core")
    rows.append({"идея": i.name, "плацебо": "да" if i.placebo else "",
                 "A: к naive": fmt(dl.get("A")), "худший режим": round(dl.get("A_worst", float("nan")), 3),
                 "B: к ансамблю": fmt(dl.get("B")), "C: поверх ядра": fmt(dl.get("C")),
                 "вердикт": judge(dl, th), "гипотеза": i.hypothesis})
ver = pd.DataFrame(rows).set_index("идея")
vpath = out / "ideas_verdicts.csv"
if vpath.exists():
    prev = pd.read_csv(vpath, index_col="идея")
    ver = pd.concat([prev[~prev.index.isin(ver.index)], ver])
ver.to_csv(vpath)
pd.set_option("display.width", 250, "display.max_colwidth", 50)
print(ver.drop(columns=["гипотеза"]).to_string())

log = ROOT / "docs" / "IDEAS_LOG.md"
head = ("# Журнал идей\n\nКаждая идея проверяется трижды (src/pvh/idea_lab.py): A — сама против naive, "
        "B — вклад в ансамбль, C — поверх ядра (догоняние Китая). Числа — разница sMAPE в п.п. "
        "«2017–23 / 2024–26», минус = лучше. Для B и C порог — лучше 95% из 20 плацебо (случайный шум).\n")
cols = ["идея", "гипотеза", "плацебо", "A: к naive", "худший режим", "B: к ансамблю", "C: поверх ядра", "вердикт"]
batch = ver.loc[[i.name for i in ideas]].reset_index()[cols]
run_no = 1 + (log.read_text(encoding="utf-8").count("## Прогон ") if log.exists() else 0)
lines = [f"\n## Прогон {run_no}\n",
         f"Порог плацебо: B {fmt(th.get('B'))}, C {fmt(th.get('C'))}\n",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
lines += ["| " + " | ".join(str(x) for x in r) + " |" for _, r in batch.iterrows()]
if not log.exists() or "Журнал идей" not in log.read_text(encoding="utf-8")[:50] or "трижды" not in log.read_text(encoding="utf-8")[:400]:
    log.write_text(head, encoding="utf-8")
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"-> {vpath}\n-> {log}")
