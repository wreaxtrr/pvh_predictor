"""Лаборатория стратегий: прогнать каталог правил позиций по 242 датам бэктеста, вердикты — в журнал.

    python scripts/strategy_lab.py [--only a,b]
Результат: outputs/strategy_lab.csv, docs/STRATEGY_LOG.md (дописывается). Правила — src/pvh/strategy_lab.py.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models.direct import log_price, shock_state  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.strategy import positions_from_forecast  # noqa: E402
from pvh.strategy_lab import OriginInfo, const, evaluate, level_of, sign_state, step_of, verdicts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only")
args = ap.parse_args()

cfg = load_config()
long, panel = load_data(cfg)
T = cfg["target"]
hist = history_until(panel, cfg["origin"])
out = resolve(cfg["paths"]["outputs"])
rec = pd.read_csv(out / "backtest_records.csv", parse_dates=["origin", "week_start"])
var = out / "variants_records.csv"

# ---- состояние рынка на каждую неделю (только прошлое)
ext = cfg["group_ids"]["china_external"]
d = log_price(hist, T)
c = pd.concat([log_price(hist, x) for x in ext], axis=1).mean(axis=1, skipna=False)
gap = d - c
fut = log_price(hist, "x_fut_V0_usd")
brent = log_price(hist, cfg["group_ids"]["oil"][0])
state = pd.DataFrame({
    "dostyk_r4": d.diff(4), "dostyk_r13": d.diff(13), "china_r1": c.diff(1), "china_r2": c.diff(2), "china_r4": c.diff(4),
    "fut_r1": fut.diff(1), "gap_dev": gap - gap.rolling(52, min_periods=26).mean(),
    "shock_dev": shock_state(d)["shock_dev"], "brent_r4": brent.diff(4),
    "basis": hist.get("x_spot_V_basis_rate", pd.Series(np.nan, index=hist.index)).ffill(limit=2),
    "net_share": hist.get("x_pos_V_top20_net_share", pd.Series(np.nan, index=hist.index)).ffill(limit=2),
    "month": pd.Series(hist.index.month, index=hist.index, dtype=float),
})
state["net_chg4"] = state["net_share"].diff(4)
state["dostyk_r1"] = d.diff(1)
state["china_sd1"] = c.diff().rolling(52, min_periods=26).std()
state["fut_sd1"] = fut.diff().rolling(52, min_periods=26).std()
state["gold_r1"] = log_price(hist, "x_fut_AU0_close").diff(1)
vol = d.diff().rolling(13, min_periods=8).std()
state["turbulent"] = (vol > vol.expanding(52).quantile(0.7)).astype(float)

F = rec.pivot_table(index=["origin", "h"], columns="model", values="forecast")
naive = rec[rec["model"] == "naive"].sort_values(["origin", "h"])
infos = []
for o, g in naive.groupby("origin"):
    fc = {m: F.loc[o][m].to_numpy() for m in F.columns if np.isfinite(F.loc[o][m]).all()}
    infos.append(OriginInfo(o, float(g["last_value"].iloc[0]), g["actual"].to_numpy(), fc, state.loc[o]))
H = cfg["horizon"]
BASE = "база: pressure_plus шаг"
members = [m for m in cfg["stack"]["candidates"] if m in F.columns]


def vote(models, mode="step"):
    def f(i):
        P = np.vstack([positions_from_forecast(i.forecasts[m], i.last, 0.0, mode) for m in models if m in i.forecasts])
        return np.sign(P.sum(axis=0))
    return f


def members_median_level(i):
    L = np.vstack([np.log(i.forecasts[m] / i.last) for m in members if m in i.forecasts])
    return np.sign(np.median(L, axis=0))


def consistent(model, share=0.7):
    def f(i):
        p = step_of(model)(i)
        nz = p[p != 0]
        if len(nz) and max((nz > 0).mean(), (nz < 0).mean()) >= share:
            return np.full(H, 1 if (nz > 0).mean() >= share else -1)
        return p
    return f


def splice(first, rest, k=4):
    return lambda i: np.concatenate([first(i)[:k], rest(i)[k:]])


def china_lead_then(model):
    """Неделя 1 — знак движения Китая за последнюю неделю, неделя 2 — знак движения фьючерса, дальше — модель."""
    def f(i):
        p = step_of(model)(i).astype(float)
        if np.isfinite(i.state["china_r1"]) and i.state["china_r1"] != 0:
            p[0] = np.sign(i.state["china_r1"])
        if np.isfinite(i.state["fut_r1"]) and i.state["fut_r1"] != 0:
            p[1] = np.sign(i.state["fut_r1"])
        return p
    return f


def shock_or(model):
    def f(i):
        s = i.state["shock_dev"]
        return np.full(H, -np.sign(s)) if np.isfinite(s) and abs(s) > 0.02 else step_of(model)(i)
    return f


def season(i):
    m = int(i.state["month"])
    return np.full(H, 1 if m in (2, 3, 4, 5) else -1 if m in (9, 10, 11) else 0)


def week1_china_then(model):
    def f(i):
        p = step_of(model)(i).astype(float)
        if np.isfinite(i.state["china_r1"]) and i.state["china_r1"] != 0:
            p[0] = np.sign(i.state["china_r1"])
        return p
    return f


def china_lead_then_level(model):
    def f(i):
        p = level_of(model)(i).astype(float)
        for k, col in ((0, "china_r1"), (1, "fut_r1")):
            if np.isfinite(i.state[col]) and i.state[col] != 0:
                p[k] = np.sign(i.state[col])
        return p
    return f


def own_inertia_then(model):
    """Недели 1–2 — знак последнего шага Достыка (инерция шагов, автокорреляция +0.13/+0.15), дальше модель."""
    def f(i):
        p = step_of(model)(i).astype(float)
        last_step = i.state["dostyk_r1"]
        if np.isfinite(last_step) and abs(last_step) > 1e-3:
            p[:2] = np.sign(last_step)
        return p
    return f


def never_long(model):
    return lambda i: np.minimum(step_of(model)(i), 0)


def short_unless_strong_up(model, thr=0.02):
    return lambda i: np.where(np.log(i.forecasts[model] / i.last) > thr, 1, -1)


def asym_step(model, up=0.005):
    def f(i):
        fc = i.forecasts[model]
        ch = fc / np.concatenate([[i.last], fc[:-1]]) - 1
        return np.where(ch > up, 1, np.where(ch < 0, -1, 0))
    return f


def placebo_seed(seed):
    def f(i):
        rng = np.random.default_rng(seed + int(i.origin.value // 10**9) % 2**31)
        return rng.integers(-1, 2, H)
    return f


def china_lead_big(model, thr=None, k_sigma=None, deadband=0.0):
    """Недели 1–2 по Китаю/фьючерсу, только если движение крупное (> thr или > k σ), дальше модель."""
    def f(i):
        p = positions_from_forecast(i.forecasts[model], i.last, deadband, "step").astype(float)
        for k, col, sdcol in ((0, "china_r1", "china_sd1"), (1, "fut_r1", "fut_sd1")):
            v = i.state[col]
            lim = thr if thr is not None else k_sigma * i.state[sdcol]
            if np.isfinite(v) and np.isfinite(lim) and abs(v) > lim:
                p[k] = np.sign(v)
        return p
    return f


def inertia_big(model, thr=0.02):
    def f(i):
        p = step_of(model)(i).astype(float)
        v = i.state["dostyk_r1"]
        if np.isfinite(v) and abs(v) > thr:
            p[:2] = np.sign(v)
        return p
    return f


def step_deadband(model, db):
    return lambda i: positions_from_forecast(i.forecasts[model], i.last, db, "step")


def placebo_gold_lead(model):
    def f(i):
        p = step_of(model)(i).astype(float)
        v = i.state["gold_r1"]
        if np.isfinite(v) and v != 0:
            p[:2] = np.sign(v)
        return p
    return f


def china_inertia(model, thr=0.01, thr_own=0.02):
    def f(i):
        p = china_lead_big(model, thr=thr)(i)
        v = i.state["dostyk_r1"]
        if np.isfinite(v) and abs(v) > thr_own:
            p[:2] = np.where(p[:2] == np.sign(v), p[:2], np.sign(v))
        return p
    return f


def china_week1_big(model, thr=0.01):
    def f(i):
        p = step_of(model)(i).astype(float)
        v = i.state["china_r1"]
        if np.isfinite(v) and abs(v) > thr:
            p[0] = np.sign(v)
        return p
    return f


def china_fut_agree(model, thr=0.0):
    def f(i):
        p = step_of(model)(i).astype(float)
        a, b = i.state["china_r1"], i.state["fut_r1"]
        if np.isfinite(a) and np.isfinite(b) and np.sign(a) == np.sign(b) and abs(a) > thr:
            p[:2] = np.sign(a)
        return p
    return f


def by_regime(turb, calm):
    return lambda i: turb(i) if i.state["turbulent"] == 1 else calm(i)


def fill_zeros(model, filler):
    def f(i):
        p = step_of(model)(i).astype(float)
        fl = filler(i)
        return np.where(p == 0, fl, p)
    return f


def placebo_seed_fill(i):
    rng = np.random.default_rng(99 + int(i.origin.value // 10**9) % 2**31)
    return rng.integers(-1, 2, H)


# --- точность направления моделей по прошлому (только закрытые окна: origin' + 13 недель <= origin)
_DIR_MODELS = [m for m in ["pressure_plus", "pressure", "ens_inv", "big_gaps", "catch_up_china_big",
                           "catch_up_spot", "cost_shock", "theta", "arima"] if m in F.columns]
_steps = {}
for m in _DIR_MODELS:
    fm = F[m].unstack("h")
    prev = pd.concat([naive.groupby("origin")["last_value"].first(), fm.iloc[:, :-1]], axis=1).to_numpy()
    _steps[m] = np.sign(fm.to_numpy() - prev)
_act = naive.pivot(index="origin", columns="h", values="actual")
_actprev = pd.concat([naive.groupby("origin")["last_value"].first(), _act.iloc[:, :-1]], axis=1).to_numpy()
_asteps = np.sign(_act.to_numpy() - _actprev)
_orig = _act.index
_hits = {m: (_steps[m] == _asteps).astype(float) for m in _DIR_MODELS}


def best_direction(worst=False, min_past=26):
    def f(i):
        k = _orig.get_loc(i.origin)
        past = np.where(_orig + pd.Timedelta(weeks=13) <= i.origin)[0]
        if len(past) < min_past:
            return step_of("pressure_plus")(i)
        rates = np.vstack([_hits[m][past].mean(axis=0) for m in _DIR_MODELS])   # модели × недели
        pick = rates.argmin(axis=0) if worst else rates.argmax(axis=0)
        return np.array([_steps[_DIR_MODELS[j]][k, h] for h, j in enumerate(pick)])
    return f


def vote_strategies(fns):
    return lambda i: np.sign(np.sum([fn(i) for fn in fns], axis=0))


def long_only_if_both_strong(m1, m2, thr=0.01):
    def f(i):
        a, b = np.log(i.forecasts[m1] / i.last), np.log(i.forecasts[m2] / i.last)
        return np.where((a > thr) & (b > thr), 1, -1)
    return f


def placebo_random(i):
    rng = np.random.default_rng(int(i.origin.value // 10**9) % 2**32)
    return rng.integers(-1, 2, H)


STRATEGIES = {
    BASE: step_of("pressure_plus"),
    # --- ориентиры
    "всегда покупаем (buy & hold)": const(1), "всегда продаём": const(-1), "вне рынка": const(0),
    # --- плацебо
    "плацебо: случайные позиции": placebo_random,
    "плацебо: чередование +1/−1": lambda i: np.where(np.arange(H) % 2 == 0, 1, -1),
    "плацебо: против базы": lambda i: -step_of("pressure_plus")(i),
    # --- по моделям
    "ансамбль шаг": step_of("ens_inv"), "ансамбль уровень": level_of("ens_inv"),
    "big_gaps шаг": step_of("big_gaps"), "pressure шаг": step_of("pressure"), "pressure_plus уровень": level_of("pressure_plus"),
    "голосование 3 лучших (шаг)": vote(["ens_inv", "pressure_plus", "big_gaps"]),
    "медиана кандидатов (уровень)": members_median_level,
    "одно направление, если ≥70% недель согласны": consistent("pressure_plus"),
    "первые 4 недели база, дальше ансамбль уровень": splice(step_of("pressure_plus"), level_of("ens_inv")),
    # --- по состоянию рынка
    "разрыв с Китаем: дороже Китая → продаём": sign_state("gap_dev", flip=True),
    "после шока — против шока, иначе база": shock_or("pressure_plus"),
    "Китай за неделю → направление": sign_state("china_r1"),
    "неделя 1–2 по Китаю/фьючерсу, дальше база": china_lead_then("pressure_plus"),
    "импульс Достыка 13 нед.": sign_state("dostyk_r13"), "импульс Достыка 4 нед.": sign_state("dostyk_r4"),
    "нефть 4 нед. → направление": sign_state("brent_r4"),
    "базис Китая: фьючерс дороже спота → покупаем": sign_state("basis"),
    "за крупными игроками (знак чистой позиции)": sign_state("net_share"),
    "против крупных игроков": sign_state("net_share", flip=True),
    "куда крупные игроки наращивают (4 нед.)": sign_state("net_chg4"),
    "сезон: весной покупаем, осенью продаём": season,
    # --- партия 2
    "неделя 1 по Китаю, дальше база": week1_china_then("pressure_plus"),
    "недели 1–2 по Китаю/фьючерсу, дальше ансамбль уровень": china_lead_then_level("ens_inv"),
    "недели 1–2 по инерции шага Достыка, дальше база": own_inertia_then("pressure_plus"),
    "никогда не покупаем (база, +1 → 0)": never_long("pressure_plus"),
    "продаём, покупаем только если ансамбль ждёт рост > 2%": short_unless_strong_up("ens_inv"),
    "асимметричный порог: покупаем при шаге > 0.5%": asym_step("pressure_plus"),
    "плацебо: случайные позиции (сид 2)": placebo_seed(2),
    "плацебо: случайные позиции (сид 3)": placebo_seed(3),
    "плацебо: случайные позиции (сид 4)": placebo_seed(4),
    # --- партия 3: «только крупные сигналы»
    "недели 1–2 по Китаю, только если движение > 1%": china_lead_big("pressure_plus", thr=0.01),
    "недели 1–2 по Китаю, только если движение > 2σ": china_lead_big("pressure_plus", k_sigma=2.0),
    "инерция Достыка только после шага > 2%": inertia_big("pressure_plus"),
    "шаговое правило с мёртвой зоной 0.1%": step_deadband("pressure_plus", 0.001),
    "шаговое правило с мёртвой зоной 0.2%": step_deadband("pressure_plus", 0.002),
    "Китай > 1% + мёртвая зона 0.1%": china_lead_big("pressure_plus", thr=0.01, deadband=0.001),
    "плацебо: недели 1–2 по золоту": placebo_gold_lead("pressure_plus"),
    # --- партия 4
    "Китай > 1% + инерция крупного шага": china_inertia("pressure_plus"),
    "только неделя 1 по Китаю при движении > 1%": china_week1_big("pressure_plus"),
    "недели 1–2 по Китаю, если спот и фьючерс согласны": china_fut_agree("pressure_plus"),
    "турбулентность → база, штиль → продаём": by_regime(step_of("pressure_plus"), const(-1)),
    "турбулентность → продаём, штиль → база": by_regime(const(-1), step_of("pressure_plus")),
    "нули базы → продаём": fill_zeros("pressure_plus", const(-1)),
    "нули базы → знак ансамбля (уровень)": fill_zeros("pressure_plus", level_of("ens_inv")),
    "плацебо: нули базы → случайно": fill_zeros("pressure_plus", placebo_seed_fill),
    # --- партия 5: направление по прошлой точности
    "лучшая по направлению модель на каждую неделю": best_direction(),
    "голосование: база + Китай согласен + ансамбль": vote_strategies([step_of("pressure_plus"), china_fut_agree("pressure_plus"),
                                                                     step_of("ens_inv")]),
    "покупаем, только если обе модели ждут рост > 1%": long_only_if_both_strong("pressure_plus", "ens_inv"),
    "плацебо: худшая по направлению модель": best_direction(worst=True),
    # --- партия 6: устойчивость голосования
    "голосование 5: база, Китай, ансамбль, big_gaps, catch_up_china_big": vote_strategies([
        step_of("pressure_plus"), china_fut_agree("pressure_plus"), step_of("ens_inv"), step_of("big_gaps"),
        step_of("catch_up_china_big")]),
    "голосование: база + Китай > 1% + ансамбль": vote_strategies([step_of("pressure_plus"), china_lead_big("pressure_plus", thr=0.01),
                                                                 step_of("ens_inv")]),
    "голосование: база + ансамбль + big_gaps (без Китая)": vote_strategies([step_of("pressure_plus"), step_of("ens_inv"),
                                                                           step_of("big_gaps")]),
    "плацебо: голосование база + Китай + случайный": vote_strategies([step_of("pressure_plus"), china_fut_agree("pressure_plus"),
                                                                     placebo_seed(7)]),
}
if args.only:
    STRATEGIES = {k: v for k, v in STRATEGIES.items() if k == BASE or k in args.only.split("|")}

ev = evaluate(STRATEGIES, infos)
res = verdicts(ev, BASE)
pd.set_option("display.width", 250, "display.max_colwidth", 48)
print(res.to_string())
path = out / "strategy_lab.csv"
if path.exists():
    prev = pd.read_csv(path, index_col=0)
    res = pd.concat([prev[~prev.index.isin(res.index)], res])
res.to_csv(path)

log = ROOT / "docs" / "STRATEGY_LOG.md"
if not log.exists():
    log.write_text("# Журнал стратегий\n\nПозиции {−1, 0, +1} на 13 недель выбираются один раз на дату отсечки. "
                   "Оценка — баллы рубрики жюри (2.5 / 7.5 / 12.5) на 242 датах бэктеста. «Работает» — больше баллов "
                   "и не меньше P&L, чем у базы, на обоих периодах 2017–23 и 2024–26; p — блочный бутстреп "
                   "(доля выборок, где улучшение ≤ 0).\n", encoding="utf-8")
cols = ["баллы", "P&L, %", "просадка, %", "в рынке, %", "Δ баллы 2017–23", "Δ баллы 2024–26", "p (бутстреп)", "вердикт"]
batch = res.loc[[k for k in STRATEGIES if k in res.index]]
run_no = 1 + (log.read_text(encoding="utf-8").count("## Прогон ") if log.exists() else 0)
lines = [f"\n## Прогон {run_no}\n", "| стратегия | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
lines += ["| " + k + " | " + " | ".join(f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |"
          for k, r in batch.iterrows()]
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
