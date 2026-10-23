"""Лаборатория «разные модели на разных неделях»: комбинации рабочих моделей по горизонтам.

Две проверки: (1) рабочая модель — лучше naive на 2017–23 и 2024–26, худший режим ≤ +1 п.п.;
(2) лучше текущей сдачи ens_inv на обоих периодах сильнее порога случайных составов (−0.047 / −0.075).
Веса и выбор моделей по неделям — только по прошлому (окна, закрытые к дате отсечки).

    python scripts/horizon_lab.py
"""
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.config import load_config, resolve  # noqa: E402
from pvh.idea_lab import SPLIT  # noqa: E402
from pvh.report import REGIMES  # noqa: E402
from pvh.stack import _errors, combine, weights_as_of  # noqa: E402

cfg = load_config()
out = resolve(cfg["paths"]["outputs"])
files = ["backtest_records.csv", "bt_lab4.csv"]
rec = pd.concat([pd.read_csv(out / f, parse_dates=["origin", "week_start"]) for f in files], ignore_index=True)
rec = rec.drop_duplicates(["model", "origin", "h"], keep="last")
W = ["naive", "big_gaps", "pressure_plus", "band_tar", "pressure"]
F = rec[rec["model"].isin(W + ["ens_inv"])].pivot_table(index=["origin", "h"], columns="model", values="forecast")
A = rec[rec["model"] == "naive"].set_index(["origin", "h"])["actual"].reindex(F.index)
h_idx = F.index.get_level_values("h").to_numpy()
origins = sorted(F.index.get_level_values("origin").unique())
errs = _errors(rec[rec["model"].isin(W)])


def gmean(cols, weights=None):
    L = np.log(F[cols])
    w = np.ones(len(cols)) if weights is None else np.asarray(weights, dtype=float)
    return np.exp((L * w).sum(axis=1) / w.sum())


def by_horizon(rule: dict):
    """rule: {h: [модели]} — на неделе h среднее этих моделей."""
    out_ = pd.Series(np.nan, index=F.index)
    for h, cols in rule.items():
        m = h_idx == h
        out_[m] = gmean(cols)[m]
    return out_


def past_weights(method, groups, members=W, k=1):
    """Веса/выбор по прошлому на каждую дату отсечки (stack.weights_as_of), группы горизонтов — любые."""
    parts = []
    for o in origins:
        w = weights_as_of(errs, members, o, 13, method=method, groups=groups, k=k, min_origins=26)
        fc = {m: F.loc[o][m].to_numpy() for m in members}
        parts.append(pd.Series(combine(fc, w, groups) if len(groups) > 3 else _no_smooth(fc, w, groups),
                               index=pd.MultiIndex.from_product([[o], range(1, 14)], names=["origin", "h"])))
    return pd.concat(parts).reindex(F.index)


def _no_smooth(fc, w, groups):
    from pvh.stack import _group_of

    H = 13
    Wm = np.array([[w.loc[_group_of(h, groups), m] for m in w.columns] for h in range(1, H + 1)])
    L = np.vstack([np.log(fc[m]) for m in w.columns]).T
    return np.exp((L * Wm).sum(axis=1) / Wm.sum(axis=1))


def per_h_pick(worst=False):
    """Каждая неделя — одна модель, лучшая (или худшая — плацебо) на этой неделе по прошлому."""
    res = pd.Series(np.nan, index=F.index)
    e = errs.copy()
    for o in origins:
        past = e[e["origin"] + pd.Timedelta(weeks=13) <= o]
        for h in range(1, 14):
            if past["origin"].nunique() < 26:
                m = "naive"
            else:
                sc = past[past["h"] == h].groupby("model")["err"].mean()
                m = sc.idxmax() if worst else sc.idxmin()
            res.loc[(o, h)] = F.loc[(o, h), m]
    return res


def placebo_random_pick(seed=0):
    rng = np.random.default_rng(seed)
    choice = rng.integers(0, len(W), size=len(F))
    return pd.Series(F[W].to_numpy()[np.arange(len(F)), choice], index=F.index)


singles = [(h,) for h in range(1, 14)]
three = [(1, 2), (3, 4, 5, 6), (7, 8, 9, 10, 11, 12, 13)]
mech = ["big_gaps", "pressure_plus", "band_tar"]
ramp = np.clip((h_idx - 1) / 3.0, 0, 1)          # вес моделей: 0 на 1-й неделе → 1 к 4-й
COMBOS = {
    "три механизма поровну": gmean(mech),
    "медиана трёх механизмов + pressure": np.exp(np.log(F[mech + ["pressure"]]).median(axis=1)),
    "лучшая модель на каждую неделю (по прошлому)": per_h_pick(),
    "две лучшие на группу недель (по прошлому)": past_weights("topk", three, k=2),
    "веса по ошибкам на каждую неделю": past_weights("inv", singles),
    "веса по ошибкам на группы недель": past_weights("inv", three),
    "по смыслу: н1 naive, н2–4 big_gaps, н5–13 pressure_plus+band_tar": by_horizon(
        {1: ["naive"], **{h: ["big_gaps"] for h in (2, 3, 4)}, **{h: ["pressure_plus", "band_tar"] for h in range(5, 14)}}),
    "по смыслу: н1–2 naive+big_gaps, н3–13 три механизма": by_horizon(
        {**{h: ["naive", "big_gaps"] for h in (1, 2)}, **{h: mech for h in range(3, 14)}}),
    "мягкий переход: naive → три механизма к 4-й неделе": np.exp((1 - ramp) * np.log(F["naive"]) + ramp * np.log(gmean(mech))),
    "пара big_gaps + pressure_plus (blend_gaps_pressure)": gmean(["big_gaps", "pressure_plus"]),
    "н1–2 naive+big_gaps, н3–13 пара big_gaps+pressure_plus": by_horizon(
        {**{h: ["naive", "big_gaps"] for h in (1, 2)}, **{h: ["big_gaps", "pressure_plus"] for h in range(3, 14)}}),
    "мягкий переход: naive → пара к 4-й неделе": np.exp((1 - ramp) * np.log(F["naive"]) + ramp * np.log(gmean(["big_gaps", "pressure_plus"]))),
    "н1–4 big_gaps, н5–13 пара": by_horizon({**{h: ["big_gaps"] for h in range(1, 5)},
                                             **{h: ["big_gaps", "pressure_plus"] for h in range(5, 14)}}),
    "плацебо: случайная модель на каждую неделю": placebo_random_pick(),
    "плацебо: худшая модель на каждую неделю": per_h_pick(worst=True),
}


def smape_by_origin(fc):
    e = 200 * (fc - A).abs() / (fc.abs() + A.abs())
    return e.groupby(level="origin").mean()


s_naive, s_sub = smape_by_origin(F["naive"]), smape_by_origin(F["ens_inv"])
rows = []
for name, fc in COMBOS.items():
    s = smape_by_origin(pd.Series(np.asarray(fc, dtype=float), index=F.index))
    dn, ds = s - s_naive, s - s_sub
    reg = [dn[(dn.index >= a) & (dn.index <= b)].mean() for _, a, b in REGIMES]
    pa = (dn[dn.index < SPLIT].mean(), dn[dn.index >= SPLIT].mean())
    pb = (ds[ds.index < SPLIT].mean(), ds[ds.index >= SPLIT].mean())
    rows.append({"комбинация": name, "sMAPE": s.mean(), "к naive": dn.mean(), "худший режим": max(reg),
                 "к сдаче 2017–23": pb[0], "к сдаче 2024–26": pb[1],
                 "рабочая": "да" if pa[0] < 0 and pa[1] < 0 and max(reg) <= 1 else "нет",
                 "лучше сдачи (строго)": "да" if pb[0] < -0.047 and pb[1] < -0.075 else
                 ("на обоих, но слабо" if pb[0] < 0 and pb[1] < 0 else "нет")})
res = pd.DataFrame(rows).set_index("комбинация").sort_values("sMAPE").round(3)
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(f"сдача ens_inv: {s_sub.mean():.3f}, naive {s_naive.mean():.3f}")
print(res.to_string())
res.to_csv(out / "horizon_lab.csv")
log = ROOT / "docs" / "IDEAS_LOG.md"
lines = [f"\n## Разные модели на разных неделях, прогон {datetime.now():%Y-%m-%d %H:%M}\n",
         "| комбинация | sMAPE | к naive | худший режим | к сдаче 2017–23 | к сдаче 2024–26 | рабочая | лучше сдачи |",
         "|---|---|---|---|---|---|---|---|"]
lines += [f"| {k} | {r['sMAPE']:.3f} | {r['к naive']:+.3f} | {r['худший режим']:+.3f} | {r['к сдаче 2017–23']:+.3f} | "
          f"{r['к сдаче 2024–26']:+.3f} | {r['рабочая']} | {r['лучше сдачи (строго)']} |" for k, r in res.iterrows()]
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
