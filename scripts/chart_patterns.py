"""Фигуры теханализа (двойное дно/вершина, голова и плечи, треугольники, прямоугольники, вымпелы, клинья, каналы)
на дневном фьючерсе ПВХ DCE и на самом Достыке: работают ли они и улучшают ли прогноз.

Распознавание — по подтверждённым экстремумам (пик в день j виден только в день j + w), сигнал — в день пробоя фигуры
(закрытие за линией шеи / границей фигуры), направление — куда пробили; размер — высота фигуры («отмеренное движение»).

Правило принятия задано до запуска (как в scripts/trader_levels.py): удачная настройка — лучше на 2017–23 и на 2024–26;
семейство принимается, если удачны ≥ 75% настроек сетки и доля выше, чем у обоих плацебо (тот же ряд, сдвинутый по кругу).
Только данные до отсечки.

    python scripts/chart_patterns.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import DirectEngine, Scorer  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until, week_start  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.pipeline import data_cutoff, load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

FAMILY = {"двойное дно": "двойные", "двойная вершина": "двойные",
          "голова и плечи": "голова и плечи", "перевёрнутая голова и плечи": "голова и плечи",
          "прямоугольник": "треугольники и прямоугольники", "восходящий треугольник": "треугольники и прямоугольники",
          "нисходящий треугольник": "треугольники и прямоугольники", "вымпел": "треугольники и прямоугольники",
          "восходящий клин": "клинья", "нисходящий клин": "клинья",
          "восходящий канал": "каналы и флаги", "нисходящий канал": "каналы и флаги"}
FAMILIES = ["двойные", "голова и плечи", "треугольники и прямоугольники", "клинья", "каналы и флаги", "все фигуры"]


def detect(v: np.ndarray, w: int, tol: float, max_wait: int | None = None) -> list[tuple]:
    """События пробоя фигур по логарифмам цен v: (индекс дня пробоя, тип, направление ±1, высота фигуры)."""
    max_wait = max_wait or 6 * w
    piv, armed, events, seen = [], [], [], set()

    def line(p1, p2, i):
        (t1, y1), (t2, y2) = p1, p2
        return y1 + (y2 - y1) * (i - t1) / (t2 - t1)

    def arm(i):
        P = piv
        if len(P) >= 3:
            a, b, c = P[-3:]
            key = ("dbl", a[0], b[0], c[0])
            if key not in seen and abs(c[1] - a[1]) <= tol:
                if a[2] == "H" and min(a[1], c[1]) - b[1] >= 2 * tol:
                    seen.add(key); armed.append(dict(i0=i, kind="level", level=b[1], dir=-1, type="двойная вершина",
                                                     height=max(a[1], c[1]) - b[1]))
                if a[2] == "L" and b[1] - max(a[1], c[1]) >= 2 * tol:
                    seen.add(key); armed.append(dict(i0=i, kind="level", level=b[1], dir=+1, type="двойное дно",
                                                     height=b[1] - min(a[1], c[1])))
        if len(P) >= 5:
            s1, n1, hd, n2, s2 = P[-5:]
            key = ("hs", s1[0], hd[0], s2[0])
            if key not in seen and abs(s1[1] - s2[1]) <= 1.5 * tol:
                neck = ((n1[0], n1[1]), (n2[0], n2[1]))
                if hd[2] == "H" and hd[1] >= max(s1[1], s2[1]) + tol:
                    seen.add(key); armed.append(dict(i0=i, kind="neck", neck=neck, dir=-1, type="голова и плечи",
                                                     height=hd[1] - line(*neck, hd[0])))
                if hd[2] == "L" and hd[1] <= min(s1[1], s2[1]) - tol:
                    seen.add(key); armed.append(dict(i0=i, kind="neck", neck=neck, dir=+1, type="перевёрнутая голова и плечи",
                                                     height=line(*neck, hd[0]) - hd[1]))
        if len(P) >= 4:
            last4 = P[-4:]
            hs = [(t, y) for t, y, k in last4 if k == "H"]
            ls = [(t, y) for t, y, k in last4 if k == "L"]
            key = ("lines",) + tuple(t for t, _, _ in last4)
            if len(hs) == 2 and len(ls) == 2 and key not in seen:
                dh, dl = hs[1][1] - hs[0][1], ls[1][1] - ls[0][1]
                sh, sl = dh / (hs[1][0] - hs[0][0]), dl / (ls[1][0] - ls[0][0])
                fh, fl = abs(dh) <= tol, abs(dl) <= tol
                if fh and fl:
                    kind = "прямоугольник"
                elif fh and dl > tol:
                    kind = "восходящий треугольник"
                elif dh < -tol and fl:
                    kind = "нисходящий треугольник"
                elif dh < -tol and dl > tol:
                    kind = "вымпел"
                elif dh > tol and dl > tol:
                    kind = "восходящий клин" if sl > sh else "восходящий канал"
                elif dh < -tol and dl < -tol:
                    kind = "нисходящий клин" if sh < sl else "нисходящий канал"
                else:
                    kind = None
                up, lo = line(*hs, i), line(*ls, i)
                if kind and lo <= v[i] <= up and up > lo:
                    seen.add(key); armed.append(dict(i0=i, kind="lines", hi=tuple(hs), lo=tuple(ls), type=kind,
                                                     height=max(y for _, y in hs) - min(y for _, y in ls)))

    def add_pivot(j, kind):
        if piv and piv[-1][2] == kind:
            better = v[j] > piv[-1][1] if kind == "H" else v[j] < piv[-1][1]
            if not better:
                return False
            piv[-1] = (j, v[j], kind)
        else:
            piv.append((j, v[j], kind))
        return True

    for i in range(len(v)):
        j = i - w
        if j - w >= 0:
            win = v[j - w:i + 1]
            if np.isfinite(win).all():
                changed = add_pivot(j, "H") if v[j] == win.max() else add_pivot(j, "L") if v[j] == win.min() else False
                if changed:
                    arm(i)
        if not np.isfinite(v[i]):
            continue
        keep = []
        for p in armed:
            if i <= p["i0"]:
                keep.append(p)
                continue
            if i - p["i0"] > max_wait:
                continue
            d = 0
            if p["kind"] == "level":
                d = p["dir"] if (v[i] < p["level"] if p["dir"] < 0 else v[i] > p["level"]) else 0
            elif p["kind"] == "neck":
                nk = line(*p["neck"], i)
                d = p["dir"] if (v[i] < nk if p["dir"] < 0 else v[i] > nk) else 0
            else:
                d = +1 if v[i] > line(*p["hi"], i) else -1 if v[i] < line(*p["lo"], i) else 0
            if d:
                events.append((i, p["type"], d, p["height"]))
            else:
                keep.append(p)
        armed[:] = keep
    return events


def weekly_features(events, dates, weeks, memory: int) -> pd.DataFrame:
    """Знак × высота пробоев, случившихся за последние memory недель (неделя известна к своему концу)."""
    if not events:
        return pd.DataFrame(0.0, index=weeks, columns=FAMILIES)
    ev = pd.DataFrame(events, columns=["i", "type", "dir", "height"])
    ev["week"] = week_start(pd.DatetimeIndex(dates[ev["i"].to_numpy()]))
    ev["family"] = ev["type"].map(FAMILY)
    ev["x"] = ev["dir"] * ev["height"]
    out = {}
    for fam in FAMILIES:
        e = ev if fam == "все фигуры" else ev[ev["family"] == fam]
        s = e.groupby("week")["x"].sum().reindex(weeks, fill_value=0.0)
        out[fam] = s.rolling(memory, min_periods=1).sum()
    return pd.DataFrame(out, index=weeks)


cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
cutoff = data_cutoff(cfg)
OUT = resolve(cfg["paths"]["outputs"])
sc = Scorer(pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"]), cfg["forecast"]["model"], regimes=REGIMES)
eng = DirectEngine(hist, T, sc.origins, H)
BG = D.f_big_gaps(cfg["group_ids"]["china_external"])(hist, T)

fm = pd.read_csv(resolve(cfg["external"]["dir"]) / "futures_main.csv", parse_dates=["date"])
fut = fm[(fm["series"] == "fut_V0_close") & (fm["date"] <= cutoff)].set_index("date")["value"].sort_index()
assert fut.index.max() <= cutoff
fut_log, fut_dates = np.log(fut.to_numpy(dtype=float)), fut.index.to_numpy()
dost = D.log_price(hist, T)
dost_v, dost_dates = dost.to_numpy(), hist.index.to_numpy()

# Причинность: фигуры по ряду, обрезанному на дате o, совпадают с фигурами по полному ряду до o
for cut in pd.date_range("2018-06-01", cutoff, freq="180D"):
    n = int((fut.index <= cut).sum())
    full = [e for e in detect(fut_log, 5, 0.03) if e[0] < n]
    part = detect(fut_log[:n], 5, 0.03)
    assert full == part, f"утечка в распознавании фигур на {cut.date()}"

SOURCES = {
    "фьючерс DCE (дни)": dict(v=fut_log, dates=fut_dates, shifts=(500, 750),
                              grid=[(w, tol, m) for w in (3, 5, 10) for tol in (0.02, 0.04) for m in (2, 4)]),
    "Достык (недели)": dict(v=dost_v, dates=dost_dates, shifts=(104, 156),
                           grid=[(w, tol, m) for w in (2, 3) for tol in (0.01, 0.02) for m in (2, 4)]),
}

# 1. Срабатывают ли фигуры: куда шли фьючерс и Достык после пробоя (2017 — отсечка − 13 нед.)
lp_week = dost.reindex(hist.index)
rows = []
for src, s in SOURCES.items():
    w, tol = (5, 0.03) if src.startswith("фьючерс") else (2, 0.015)
    ev = pd.DataFrame(detect(s["v"], w, tol), columns=["i", "type", "dir", "height"])
    ev["date"] = pd.DatetimeIndex(s["dates"][ev["i"].to_numpy()])
    ev = ev[(ev["date"] >= "2017-01-01") & (ev["date"] <= cutoff - pd.Timedelta(weeks=13))]
    ev["week"] = week_start(pd.DatetimeIndex(ev["date"]))
    for k in (4, 13):
        r = (lp_week.shift(-k) - lp_week).reindex(ev["week"]).to_numpy()
        ev[f"dost_{k}"] = np.where(np.abs(r) > 1e-3, np.sign(r) == ev["dir"], np.nan)
        if src.startswith("фьючерс"):
            f_w = pd.Series(fut_log, index=pd.DatetimeIndex(fut_dates)).groupby(week_start(pd.DatetimeIndex(fut_dates))).last()
            rf = (f_w.shift(-k) - f_w).reindex(ev["week"]).to_numpy()
            ev[f"fut_{k}"] = np.sign(rf) == ev["dir"]
    for t, g in ev.groupby("type"):
        row = {"график": src, "фигура": t, "обещает": "рост" if g["dir"].mean() > 0 else "падение" if g["dir"].mean() < 0 else "пробой в любую сторону",
               "случаев": len(g), "Достык через 4 нед. туда, %": 100 * g["dost_4"].mean(), "Достык через 13 нед. туда, %": 100 * g["dost_13"].mean()}
        if src.startswith("фьючерс"):
            row.update({"сам фьючерс через 4 нед. туда, %": 100 * g["fut_4"].mean(), "сам фьючерс через 13 нед. туда, %": 100 * g["fut_13"].mean()})
        rows.append(row)
hits = pd.DataFrame(rows).sort_values(["график", "случаев"], ascending=[True, False])
hits.to_csv(OUT / "chart_patterns_hits.csv", index=False)

# 2. Улучшают ли фигуры прогноз: отдельно, третьим членом сдачи, в добавку к big_gaps
bg_ref = sc.score(eng.to_levels(eng.run(BG)))
res = []
for src, s in SOURCES.items():
    for data_name, shift in [("реальный", 0)] + [(f"плацебо: сдвиг {k}", k) for k in s["shifts"]]:
        v = np.roll(s["v"], shift) if shift else s["v"]
        for w, tol, m in s["grid"]:
            X_all = weekly_features(detect(v, w, tol), s["dates"], hist.index, m)
            for fam in FAMILIES:
                X = X_all[[fam]]
                if X[fam].abs().sum() == 0:
                    continue
                alone = sc.score(eng.to_levels(eng.run(X)))
                plus = sc.score(eng.to_levels(eng.run(BG.join(X))))
                res.append({"график": src, "данные": data_name, "семейство": fam, "настройка": f"w{w} tol{tol} m{m}",
                            "отдельно к naive 2017–23": alone["к naive: dev"], "отдельно к naive 2024–26": alone["к naive: conf"],
                            "третьим к сдаче 2017–23": alone["третьим: dev"], "третьим к сдаче 2024–26": alone["третьим: conf"],
                            "добавка к big_gaps 2017–23": plus["вместо bg: dev"] - bg_ref["вместо bg: dev"],
                            "добавка к big_gaps 2024–26": plus["вместо bg: conf"] - bg_ref["вместо bg: conf"]})
res = pd.DataFrame(res)
res.to_csv(OUT / "chart_patterns.csv", index=False)
summary = []
for (src, fam, data_name), g in res.groupby(["график", "семейство", "данные"], sort=False):
    row = {"график": src, "семейство": fam, "данные": data_name, "настроек": len(g)}
    for role in ("отдельно к naive", "третьим к сдаче", "добавка к big_gaps"):
        row[f"{role}: удачных, %"] = round(100 * ((g[f"{role} 2017–23"] < 0) & (g[f"{role} 2024–26"] < 0)).mean())
    summary.append(row)
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "chart_patterns_summary.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(hits.round(0).to_string(index=False))
print()
print(summary.to_string(index=False))
