"""Общий расчёт для ноутбука лучших моделей команды (Владислав + Кирилл).

История: бэктест на одних и тех же 242 датах. После отсечки: готовые прогнозы на дату отсечки против трёх оценок
Достыка (как в model_choice.ipynb). Модели обучаются только на данных до отсечки.
"""
import importlib.util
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
from pvh.data import history_until, horizon_weeks
from pvh.models import Context, build_model
from pvh.pipeline import load_data, make_forecast
from pvh.report import REGIMES
from pvh.strategy import max_drawdown, positions_from_forecast

spec = importlib.util.spec_from_file_location("pvh.after_cutoff", HERE / "after_cutoff.py")
AC = importlib.util.module_from_spec(spec); sys.modules[spec.name] = AC; spec.loader.exec_module(AC)

# кто что принёс; сочетания заданы заранее, до расчёта
VLAD = ["horizon_blend", "catch_up_china_oil_big", "big_gaps", "pressure_plus", "week1_strong"]
KIRILL = ["driver_ridge", "drv_dce_a1"]
BASE = ["naive", "holt"]
TEAM = ["team_blend"]          # неделя 1 — week1_strong, к 4-й неделе — среднее catch_up_china_oil_big и driver_ridge
COMBOS = {"blend: horizon_blend + driver_ridge": ["horizon_blend", "driver_ridge"],
          "blend: catch_up_china_oil_big + driver_ridge": ["catch_up_china_oil_big", "driver_ridge"]}
AUTHOR = {**{m: "Владислав" for m in VLAD}, **{m: "Кирилл" for m in KIRILL}, **{m: "бейзлайн" for m in BASE},
          **{m: "команда" for m in list(COMBOS) + TEAM}}

cfg = load_config(); long, panel = load_data(cfg)
T, H, ORIGIN = cfg["target"], cfg["horizon"], pd.Timestamp(cfg["origin"])
hist = history_until(panel, ORIGIN); assert hist.index.max() <= ORIGIN
OUT = resolve(cfg["paths"]["outputs"])
rec = pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"])
missing = [m for m in KIRILL + TEAM if m not in set(rec["model"])]
assert not missing, f"нет в бэктесте: {missing} — запустите python run.py backtest"
sc = Scorer(rec, "horizon_blend", regimes=REGIMES)
A, NV = sc.A, sc.NAIVE
LASTV = sc.mat("naive", "last_value")[:, 0]
DEV = sc.dev                                     # даты до 2024 — отбор; с 2024 — проверка


def geo(mats):
    return np.exp(np.mean([np.log(m) for m in mats], axis=0))


MATS = {m: sc.mat(m) for m in BASE + VLAD + KIRILL + TEAM}
for name, parts in COMBOS.items():
    MATS[name] = geo([MATS[p] for p in parts])
MODELS = list(MATS)


def acc_points(gap):
    """Шкала оргов по отрыву от naive (п.п.); наклон «хуже naive» не задан — 13 → 0 на −0.3…−2.3 (допущение)."""
    if gap >= 2: return 30.0
    if gap >= 1: return 24 + 6 * (gap - 1)
    if gap > 0.3: return 17 + 7 * gap
    if gap >= -0.3: return 13.0
    return max(0.0, 13 + 6.5 * (gap + 0.3))


def pnl_points(pnl, dd, bh_pnl, bh_dd):
    if pnl <= bh_pnl or pnl <= 0: return 2.5
    return 13.75 if dd < bh_dd else 7.5


def smape_rows(F):
    return np.nanmean(200 * np.abs(F - A) / (np.abs(F) + np.abs(A)), axis=1)


def path_pnl(pos, a, last):
    a = pd.Series(a).ffill().fillna(last).to_numpy()
    prev = np.r_[last, a[:-1]]
    return 100 * float(np.sum(pos * (a - prev)) / last), max_drawdown(pos, a, last)


# ---------- история ----------
s_naive = smape_rows(NV)
hist_rows, per_origin = [], {}
for m in MODELS:
    F = np.where(np.isfinite(MATS[m]) & (MATS[m] > 0), MATS[m], NV)
    s = smape_rows(F); d = s_naive - s
    per_origin[m] = d
    n_eff = len(d) / 6.5                         # соседние даты делят ~6.5 из 13 недель горизонта
    row = {"модель": m, "автор": AUTHOR[m], "sMAPE": np.nanmean(s), "отрыв": np.nanmean(d),
           "отрыв 2017–23": np.nanmean(d[DEV]), "отрыв 2024–26": np.nanmean(d[~DEV]),
           "t (≈)": np.nanmean(d) / (np.nanstd(d) / np.sqrt(n_eff)), "лучше naive, % дат": 100 * np.nanmean(d > 0)}
    row["баллы точности"] = acc_points(row["отрыв"]); row["баллы точности 2024–26"] = acc_points(row["отрыв 2024–26"])
    for mode in ("step", "level"):
        P, Dd, B, BD = [], [], [], []
        for i in range(len(F)):
            if not np.isfinite(A[i]).any():
                continue
            pos = positions_from_forecast(F[i], LASTV[i], 0.0, mode)
            p, dd = path_pnl(pos, A[i], LASTV[i]); b, bd = path_pnl(np.ones(H), A[i], LASTV[i])
            P.append(p); Dd.append(dd); B.append(b); BD.append(bd)
        P, Dd, B, BD = map(np.array, (P, Dd, B, BD))
        dv = DEV[np.isfinite(A).any(axis=1)]
        row[f"P&L {mode}, %"] = P.mean(); row[f"просадка {mode}, %"] = Dd.mean()
        row[f"баллы P&L {mode}"] = pnl_points(P.mean(), Dd.mean(), B.mean(), BD.mean())
        row[f"баллы P&L {mode} 2024–26"] = pnl_points(P[~dv].mean(), Dd[~dv].mean(), B[~dv].mean(), BD[~dv].mean())
    row["buy&hold, %"], row["просадка b&h, %"] = B.mean(), BD.mean()
    hist_rows.append(row)
HIST = pd.DataFrame(hist_rows).set_index("модель")
PER_ORIGIN = pd.DataFrame(per_origin, index=sc.origins)

# ---------- прогнозы на дату отсечки ----------
ctx = Context(hist, T, ORIGIN, H)
last = float(ctx.y().iloc[-1])
FC = {}
for m in BASE + VLAD + KIRILL + TEAM:
    FC[m] = np.asarray(build_model(m, cfg).predict(Context(hist, T, ORIGIN, H)), float)
for name, parts in COMBOS.items():
    FC[name] = geo([FC[p] for p in parts])
weeks = horizon_weeks(ORIGIN, H)

# ---------- после отсечки: три оценки Достыка и их ошибка на истории ----------
inp = AC.build_inputs(cfg, hist, HERE / "data")
PX = {k: v[0] for k, v in AC.proxies_now(inp, H).items()}
PB = AC.proxy_backtest(hist, T, sc.origins, inp["c_before"], inp["o_before"], H)
ERR = {}
for k in PX:
    E = np.log(A / PB[k]); ERR[k] = E[np.isfinite(E).all(axis=1)]


def smape1(f, a):
    return float(np.mean(200 * np.abs(f - a) / (np.abs(f) + np.abs(a))))


after = []
for m in MODELS:
    f = FC[m]
    for mode in ("step", "level"):
        pos = positions_from_forecast(f, last, 0.0, mode)
        r = {"модель": m, "стратегия": mode}
        for k, px in PX.items():
            acc, pp, gp = [], [], []
            for e in ERR[k]:
                a = px * np.exp(e)
                g = smape1(np.full(H, last), a) - smape1(f, a)
                p, d = path_pnl(pos, a, last); b, bd = path_pnl(np.ones(H), a, last)
                gp.append(g); acc.append(acc_points(g)); pp.append(pnl_points(p, d, b, bd))
            r[(k, "точность")], r[(k, "P&L")], r[(k, "P(лучше naive)")] = np.mean(acc), np.mean(pp), 100 * np.mean(np.array(gp) > 0)
        after.append(r)
AFTER = pd.DataFrame(after).set_index(["модель", "стратегия"])
AFTER.columns = pd.MultiIndex.from_tuples(AFTER.columns)
