"""Расчёт для ноутбука выбора модели: история (бэктест) + сравнение с оценкой Достыка после отсечки.

Модели обучаются и прогнозируют ТОЛЬКО на данных до отсечки. Данные рынка после отсечки (data/) идут только в
оценку Достыка, с которой сравниваются уже готовые прогнозы. Результат — choice_tables.pkl.
"""
import importlib.util
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from pvh.autolab import Scorer
from pvh.config import load_config, resolve
from pvh.data import history_until
from pvh.pipeline import load_data
from pvh.report import REGIMES
from pvh.strategy import max_drawdown, positions_from_forecast

spec = importlib.util.spec_from_file_location("pvh.after_cutoff", HERE / "after_cutoff.py")
AC = importlib.util.module_from_spec(spec); sys.modules[spec.name] = AC; spec.loader.exec_module(AC)


def acc_points(gap):
    """Шкала оргов (отрыв = sMAPE(naive) − sMAPE(решения), п.п.). Внутри диапазонов — линейно;
    наклон «хуже naive» в документе не задан — берём 13 → 0 на отрезке −0.3…−2.3 п.п. (наше допущение)."""
    if gap >= 2: return 30.0
    if gap >= 1: return 24 + 6 * (gap - 1)
    if gap > 0.3: return 17 + 7 * gap
    if gap >= -0.3: return 13.0
    return max(0.0, 13 + 6.5 * (gap + 0.3))


def pnl_points(pnl, dd, bh_pnl, bh_dd):
    """P&L-блок (15): как в src/pvh/strategy.rubric_points, но с верхней границей 15 за «лучше и по P&L, и по просадке»."""
    if pnl <= bh_pnl or pnl <= 0: return 2.5
    return 13.75 if dd < bh_dd else 7.5


def smape(f, a):
    m = np.isfinite(a)
    return float(np.mean(200 * np.abs(f[m] - a[m]) / (np.abs(f[m]) + np.abs(a[m]))))


def path_stats(f, a, last, buy_hold=False):
    """P&L и просадка стратегии «шаг прогноза» (как в сдаче); пропуски цены — неделя без изменения."""
    a = pd.Series(a).ffill().fillna(last).to_numpy()
    pos = np.ones(len(a), int) if buy_hold else positions_from_forecast(f, last, 0.0, "step")
    prev = np.r_[last, a[:-1]]
    pnl = 100 * float(np.sum(pos * (a - prev)) / last)
    return pnl, max_drawdown(pos, a, last)


cfg = load_config(); long, panel = load_data(cfg)
T, H, ORIGIN = cfg["target"], cfg["horizon"], pd.Timestamp(cfg["origin"])
hist = history_until(panel, ORIGIN); assert hist.index.max() <= ORIGIN
OUT = resolve(cfg["paths"]["outputs"])
rec = pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"])
sc = Scorer(rec, cfg["forecast"]["model"], regimes=REGIMES)
MODELS = sorted(rec["model"].unique())
A, NV = sc.A, sc.NAIVE
LAST_HIST = sc.mat("naive", "last_value")[:, 0]

# ---------- 1. история: по каждой дате бэктеста — sMAPE, отрыв от naive, баллы, P&L и просадка ----------
rows = []
for m in MODELS:
    F = sc.mat(m)
    F = np.where(np.isfinite(F) & (F > 0), F, NV)
    for i, o in enumerate(sc.origins):
        a = A[i]
        if not np.isfinite(a).any():
            continue
        s, sn = smape(F[i], a), smape(NV[i], a)
        pnl, dd = path_stats(F[i], a, LAST_HIST[i])
        bh_pnl, bh_dd = path_stats(None, a, LAST_HIST[i], True)  # buy & hold: всегда +1
        rows.append(dict(model=m, origin=o, smape=s, gap=sn - s, pnl=pnl, dd=dd, bh_pnl=bh_pnl, bh_dd=bh_dd))
bt = pd.DataFrame(rows)
bt["period"] = np.where(bt["origin"] < "2024-01-01", "2017–2023", "2024–2026")


def hist_summary(g):
    gap = g["gap"].mean()
    return pd.Series({"sMAPE": g["smape"].mean(), "отрыв от naive": gap, "баллы точности": acc_points(gap),
                      "P&L, %": g["pnl"].mean(), "buy&hold, %": g["bh_pnl"].mean(), "просадка, %": g["dd"].mean(),
                      "просадка b&h, %": g["bh_dd"].mean(),
                      "баллы P&L": pnl_points(g["pnl"].mean(), g["dd"].mean(), g["bh_pnl"].mean(), g["bh_dd"].mean()),
                      "лучше naive, % дат": 100 * (g["gap"] > 0).mean()})


H_ALL = bt.groupby("model").apply(hist_summary)
H_PER = bt.groupby(["model", "period"]).apply(hist_summary)

# ---------- 2. прогнозы на дату отсечки (только данные до отсечки) ----------
FC = AC.model_forecasts(panel, cfg, rec, MODELS)
last = float(hist[T].dropna().iloc[-1])

# ---------- 3. оценка Достыка после отсечки и её погрешность (по истории) ----------
inp = AC.build_inputs(cfg, hist, HERE / "data")
PX = {k: v[0] for k, v in AC.proxies_now(inp, H).items()}
MAIN = "Китай + разрыв (основная)"
PB = AC.proxy_backtest(hist, T, sc.origins, inp["c_before"], inp["o_before"], H)
ERR, PQ = {}, []
for k in PX:   # ошибка каждой оценки на истории: log(факт / оценка) по всей 13-недельной траектории
    E = np.log(A / PB[k]); ok = np.isfinite(E).all(axis=1)
    ERR[k] = E[ok]
    o = sc.origins[ok]
    for per, msk in (("2017–2026", np.ones(ok.sum(), bool)), ("2024–2026", o >= "2024-01-01")):
        e = E[ok][msk]
        PQ.append({"оценка": k, "период": per, "дат": int(msk.sum()),
                   "sMAPE оценки к факту": float(np.mean(200 * np.abs(np.tanh(e / 2)))),
                   "смещение к 13-й нед., % (факт − оценка)": 100 * float(np.mean(np.expm1(e[:, -1]))),
                   "направление за 13 нед. верно, %": 100 * float(np.mean(
                       np.sign(np.log(A[ok][msk][:, -1] / LAST_HIST[ok][msk])) == np.sign(np.log(PB[k][ok][msk][:, -1] / LAST_HIST[ok][msk]))))})
PQ = pd.DataFrame(PQ).set_index(["оценка", "период"])

after_rows = []
for m, f in FC.items():
    f = np.asarray(f, float)
    if not (np.isfinite(f).all() and (f > 0).all()):
        continue
    r = {"model": m, **{f"h{h}, %": 100 * (f[h - 1] / last - 1) for h in (1, 4, 13)}}
    for k, px in PX.items():
        gap = smape(np.full(H, last), px) - smape(f, px)
        pnl, dd = path_stats(f, px, last)
        bh, bhdd = path_stats(None, px, last, True)
        r[(k, "отрыв")], r[(k, "P&L, %")], r[(k, "b&h, %")] = gap, pnl, bh
        # «настоящий Достык» = оценка × ошибка этой оценки с одной из дат истории
        acc_s, pnl_s, gap_s = [], [], []
        for e in ERR[k]:
            a = px * np.exp(e)
            g = smape(np.full(H, last), a) - smape(f, a)
            p, d = path_stats(f, a, last); b, bd = path_stats(None, a, last, True)
            gap_s.append(g); acc_s.append(acc_points(g)); pnl_s.append(pnl_points(p, d, b, bd))
        r[(k, "ожид. баллы точности")], r[(k, "ожид. баллы P&L")] = np.mean(acc_s), np.mean(pnl_s)
        r[(k, "P(лучше naive), %")] = 100 * np.mean(np.array(gap_s) > 0)
    after_rows.append(r)
AFT = pd.DataFrame(after_rows).set_index("model")
AFT.columns = pd.MultiIndex.from_tuples([c if isinstance(c, tuple) else ("прогноз", c) for c in AFT.columns])

pickle.dump(dict(H_ALL=H_ALL, H_PER=H_PER, AFT=AFT, FC=FC, PX=PX, last=last, ERR=ERR, PQ=PQ, bt=bt, MAIN=MAIN,
                 origin=ORIGIN, sub_strategy=cfg["strategy"]["model"], sub_forecast=cfg["forecast"]["model"]), open(HERE / "choice_tables.pkl", "wb"))

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 30)
    print(H_ALL.sort_values("sMAPE").round(2).to_string())
    print(PQ.round(2).to_string())
    print(AFT.round(2).to_string())
