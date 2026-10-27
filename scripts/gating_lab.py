"""«Нужная модель там, где она сильна»: диспетчер выбирает модель по состоянию рынка на дату прогноза.

Правило задано до запуска:
- кандидаты: naive, сдача, big_gaps, pressure_plus, catch_up_china_big, band_tar, theta, ens_inv (их прогнозы из
  честного бэктеста outputs/backtest_records.csv);
- состояние рынка на дату o — только данные до o; выбор отдельно для недель 1–2, 3–6, 7–13;
- диспетчер учится только на прошлых датах, чей 13-недельный путь закончился к o (минимум 52 такие даты, иначе — сдача);
- способы: лучшая по прошлому; k ближайших похожих ситуаций (k = 15/30/60, выбор / веса); регрессия ошибки модели
  относительно сдачи по состоянию (alpha = 1/10/100);
- принимается способ, лучший сдачи на 2017–23 и на 2024–26 в ≥ 75% настроек и лучше 95% плацебо
  (то же, но состояния перемешаны между датами, 30 перестановок).

    python scripts/gating_lab.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import Scorer, smape_matrix  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.models import direct as D  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

EXPERTS = ["naive", "horizon_blend", "big_gaps", "pressure_plus", "catch_up_china_big", "band_tar", "theta", "ens_inv"]
BUCKETS = [(0, 2), (2, 6), (6, 13)]

cfg = load_config()
long, panel = load_data(cfg)
T = cfg["target"]
hist = history_until(panel, cfg["origin"])
OUT = resolve(cfg["paths"]["outputs"])
sc = Scorer(pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"]), cfg["forecast"]["model"], regimes=REGIMES)
O, A = sc.origins, sc.A
F = {m: sc.mat(m) for m in EXPERTS}
E = {m: smape_matrix(np.where(np.isfinite(F[m]), F[m], sc.NAIVE), A) for m in EXPERTS}
EB = np.stack([np.stack([np.nanmean(E[m][:, a:b], axis=1) for m in EXPERTS], axis=1) for a, b in BUCKETS], axis=0)  # [bucket, origin, expert]
SUB = EXPERTS.index("horizon_blend")


# --- состояние рынка на дату o (всё — по данным до o)
def z(s, n=52):
    return s / s.rolling(n, min_periods=n // 2).std()


g = cfg["group_ids"]
china = pd.concat([D.log_price(hist, c) for c in g["china_external"]], axis=1).mean(axis=1, skipna=False).ffill(limit=2)
cu = D.f_catch_up(g["china_external"])(hist, T)
dost = D.log_price(hist, T).ffill()
moved = (dost.diff().abs() > 1e-3).astype(float)
age = moved.groupby(moved.cumsum()).cumcount().clip(upper=26)
dch = china.diff()
state = pd.DataFrame({
    "разрыв, σ": z(cu["gap_dev"]),
    "|разрыв|, σ": z(cu["gap_dev"]).abs(),
    "Китай 1 нед., σ": z(dch),
    "Китай 4 нед., σ": z(china.diff(4)),
    "волатильность Китая": dch.rolling(13).std() / dch.rolling(104, min_periods=52).std(),
    "Достык стоит, нед.": age,
    "Достык 4 нед.": dost.diff(4),
    "фьючерс 4 нед., σ": z(D.log_price(hist, "x_fut_V0_usd").diff(4)),
    "нефть 4 нед., σ": z(D.log_price(hist, g["oil"][0]).diff(4)),
}).ffill(limit=4)
S = state.reindex(O).fillna(0.0).to_numpy()

# прошлые даты с закончившимся путём: j доступна на дате i, если O[j] + 13 нед. <= O[i]
avail = (O.to_numpy()[None, :] + np.timedelta64(13 * 7, "D")) <= O.to_numpy()[:, None]


def dispatch(S, method, param):
    """Выбор (или веса) кандидатов на каждую дату и группу недель -> прогноз [дата, h]."""
    out = F[EXPERTS[SUB]].copy()
    for i in range(len(O)):
        past = np.where(avail[i])[0]
        past = past[np.isfinite(EB[:, past, :]).all(axis=(0, 2))]
        if len(past) < 52:
            continue
        for bi, (a, b) in enumerate(BUCKETS):
            err = EB[bi][past]  # [past, expert]
            if method == "лучшая по прошлому":
                w = np.eye(len(EXPERTS))[np.nanargmin(err.mean(axis=0))]
            elif method.startswith("похожие"):
                mu, sd = S[past].mean(axis=0), S[past].std(axis=0) + 1e-9
                d = (((S[past] - mu) / sd - (S[i] - mu) / sd) ** 2).sum(axis=1)
                nn = past[np.argsort(d)[:param]]
                m_err = EB[bi][nn].mean(axis=0)
                if method == "похожие: выбор":
                    w = np.eye(len(EXPERTS))[np.argmin(m_err)]
                else:
                    w = 1 / np.maximum(m_err, 1e-6) ** 2
                    w /= w.sum()
            else:  # регрессия: ошибка кандидата относительно сдачи по состоянию
                mu, sd = S[past].mean(axis=0), S[past].std(axis=0) + 1e-9
                X = np.c_[np.ones(len(past)), (S[past] - mu) / sd]
                x = np.r_[1.0, (S[i] - mu) / sd]
                rel = err - err[:, [SUB]]
                reg = param * np.eye(X.shape[1])
                reg[0, 0] = 0
                beta = np.linalg.solve(X.T @ X + reg, X.T @ rel)
                pred = x @ beta
                w = np.eye(len(EXPERTS))[int(np.argmin(pred))] if pred.min() < 0 else np.eye(len(EXPERTS))[SUB]
            L = sum(wk * np.log(np.where(np.isfinite(F[m][i, a:b]), F[m][i, a:b], sc.NAIVE[i, a:b]))
                    for wk, m in zip(w, EXPERTS) if wk > 0)
            out[i, a:b] = np.exp(L)
    return out


def score(Fd):
    e = np.nanmean(smape_matrix(Fd, A), axis=1)
    d = e - sc.s_sub
    return np.nanmean(e), np.nanmean(d[sc.dev]), np.nanmean(d[~sc.dev])


CONFIGS = [("лучшая по прошлому", None)] + [("похожие: выбор", k) for k in (15, 30, 60)] + \
          [("похожие: веса", k) for k in (15, 30, 60)] + [("регрессия", a) for a in (1.0, 10.0, 100.0)]
rng = np.random.default_rng(0)
rows = []
for method, p in CONFIGS:
    s, dv, cf = score(dispatch(S, method, p))
    plc = [score(dispatch(S[rng.permutation(len(S))], method, p)) for _ in range(30)] if method != "лучшая по прошлому" else []
    rows.append({"способ": method, "параметр": p, "sMAPE": s, "к сдаче 2017–23": dv, "к сдаче 2024–26": cf,
                 "плацебо 2024–26: 5-й перцентиль": np.percentile([x[2] for x in plc], 5) if plc else np.nan,
                 "плацебо 2017–23: 5-й перцентиль": np.percentile([x[1] for x in plc], 5) if plc else np.nan})
res = pd.DataFrame(rows)

# Потолок: на каждой дате и в каждой группе недель задним числом берём лучшего кандидата
oracle = F[EXPERTS[SUB]].copy()
for bi, (a, b) in enumerate(BUCKETS):
    for i in range(len(O)):
        if np.isfinite(EB[bi][i]).all():
            oracle[i, a:b] = F[EXPERTS[int(np.argmin(EB[bi][i]))]][i, a:b]
print(f"Сдача {np.nanmean(sc.s_sub):.3f}; потолок (лучший кандидат задним числом) {score(oracle)[0]:.3f}")

# Где какая модель сильна (описательно, по всей истории): ошибка кандидата минус ошибка сдачи по терцилям состояния
desc = []
full = EB.mean(axis=0)  # [origin, expert] средняя по группам недель
for col in ["|разрыв|, σ", "волатильность Китая", "Достык стоит, нед.", "Китай 4 нед., σ"]:
    x = state[col].reindex(O).to_numpy()
    q = np.nanquantile(x, [1 / 3, 2 / 3])
    for name, m in (("низкий", x <= q[0]), ("средний", (x > q[0]) & (x <= q[1])), ("высокий", x > q[1])):
        desc.append({"состояние": col, "терциль": name, **{e: np.nanmean(full[m, k] - full[m, SUB]) for k, e in enumerate(EXPERTS)}})
desc = pd.DataFrame(desc)
res.to_csv(OUT / "gating_lab.csv", index=False)
desc.to_csv(OUT / "gating_where_strong.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(res.round(3).to_string(index=False))
print("\nГде какая модель сильна (ошибка минус ошибка сдачи, п.п.; < 0 — лучше сдачи):")
print(desc.round(2).to_string(index=False))
