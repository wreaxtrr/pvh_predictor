"""Уровни поддержки/сопротивления и пробои на фьючерсе ПВХ DCE как сигнал для Достыка (идея трейдеров).

Правило задано до запуска:
- признаки считаются на фьючерсе DCE в долларах (x_fut_V0_usd) — биржевом графике, где на уровни смотрят участники;
- три роли: уровни отдельно (к naive), третьим членом сдачи, вместе с признаками big_gaps вместо big_gaps
  (во второй роли эффект — к тому же движку только с big_gaps, чтобы мерить именно добавку уровней);
- «удачная настройка» — лучше на 2017–23 и на 2024–26; принимается семейство, где удачны ≥ 75% настроек
  сетки и доля удачных выше, чем у обоих плацебо (тот же фьючерс, сдвинутый по кругу на 104 и 156 недель).
Всё — только на данных до отсечки.

    python scripts/trader_levels.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import DirectEngine, Scorer, causality_check  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

FUT = "x_fut_V0_usd"
cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
assert hist.index.max() <= pd.Timestamp(cfg["origin"])
OUT = resolve(cfg["paths"]["outputs"])
sc = Scorer(pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"]), cfg["forecast"]["model"], regimes=REGIMES)
eng = DirectEngine(hist, T, sc.origins, H)
china_ext = cfg["group_ids"]["china_external"]


def levels(p, n, w):
    return D.f_support_resistance(n, w)(p, FUT).add_prefix("lv_")


def breakout(p, n):
    lp = D.log_price(p, FUT)
    hi, lo = lp.shift(1).rolling(n, min_periods=n).max(), lp.shift(1).rolling(n, min_periods=n).min()
    return pd.DataFrame({"brk_up": (lp - hi).clip(lower=0), "brk_down": (lp - lo).clip(upper=0)}, index=p.index)


FAMILIES = {
    "уровни (расстояние до поддержки и сопротивления)":
        [(f"n{n} w{w}", lambda p, n=n, w=w: levels(p, n, w)) for n in (26, 52, 104) for w in (2, 4)],
    "пробой уровня (выход за max/min n недель)":
        [(f"n{n}", lambda p, n=n: breakout(p, n)) for n in (8, 13, 26, 52)],
    "уровни + пробой":
        [(f"n{n} w4", lambda p, n=n: levels(p, n, 4).join(breakout(p, n))) for n in (26, 52, 104)],
}
BG = D.f_big_gaps(china_ext)(hist, T)


def shifted(weeks):
    p = hist.copy()
    v = p[FUT].to_numpy()
    p[FUT] = np.roll(v, weeks)
    return p


DATASETS = {"реальный фьючерс": hist, "плацебо: сдвиг 104 нед.": shifted(104), "плацебо: сдвиг 156 нед.": shifted(156)}

# Причинность: признаки на дату o не зависят от данных после o
cuts = list(pd.date_range("2018-01-01", hist.index.max(), freq="26W-MON"))
for fam, cfgs in FAMILIES.items():
    fn = cfgs[0][1]
    assert causality_check(lambda p, s, fn=fn: fn(p), hist, T, cuts), f"утечка в признаках: {fam}"

bg_ref = {loss: sc.score(eng.to_levels(eng.run(BG, loss)))["вместо bg: dev"] for loss in ("l2", "l1")}
bg_ref.update({f"{loss}c": sc.score(eng.to_levels(eng.run(BG, loss)))["вместо bg: conf"] for loss in ("l2", "l1")})

rows = []
for data_name, p in DATASETS.items():
    for fam, cfgs in FAMILIES.items():
        for name, fn in cfgs:
            X = fn(p)
            for loss in ("l2", "l1"):
                alone = sc.score(eng.to_levels(eng.run(X, loss)))
                plus = sc.score(eng.to_levels(eng.run(BG.join(X), loss)))
                rows.append({"данные": data_name, "семейство": fam, "настройка": f"{name} {loss}",
                             "отдельно к naive 2017–23": alone["к naive: dev"], "отдельно к naive 2024–26": alone["к naive: conf"],
                             "третьим к сдаче 2017–23": alone["третьим: dev"], "третьим к сдаче 2024–26": alone["третьим: conf"],
                             "добавка к big_gaps 2017–23": plus["вместо bg: dev"] - bg_ref[loss],
                             "добавка к big_gaps 2024–26": plus["вместо bg: conf"] - bg_ref[f"{loss}c"]})
res = pd.DataFrame(rows)
res.to_csv(OUT / "trader_levels.csv", index=False)

roles = {"отдельно к naive": "отдельно к naive", "третьим к сдаче": "третьим к сдаче", "добавка к big_gaps": "добавка к big_gaps"}
summary = []
for (data_name, fam), g in res.groupby(["данные", "семейство"], sort=False):
    row = {"данные": data_name, "семейство": fam, "настроек": len(g)}
    for role in roles:
        ok = (g[f"{role} 2017–23"] < 0) & (g[f"{role} 2024–26"] < 0)
        row[f"{role}: удачных, %"] = 100 * ok.mean()
        row[f"{role}: среднее 2017–23 / 2024–26"] = f"{g[f'{role} 2017–23'].mean():+.3f} / {g[f'{role} 2024–26'].mean():+.3f}"
    summary.append(row)
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "trader_levels_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(summary.to_string(index=False))
best = res[res["данные"] == "реальный фьючерс"].sort_values("третьим к сдаче 2017–23").head(8)
print("\nЛучшие настройки по 2017–23 (роль «третьим»):")
print(best.round(3).to_string(index=False))
