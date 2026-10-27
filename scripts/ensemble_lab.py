"""Лаборатория идей уровня «как собирать прогноз» — без новых признаков, только из записей бэктеста.

База сравнения — текущая сдача ens_inv. Идея «работает», если лучше ens_inv по sMAPE и на 2017–2023,
и на 2024–2026 сильнее, чем 95% «случайных» ансамблей (равновесные ансамбли из случайных 10 из
кандидатов: показывают, насколько результат меняется от произвольного состава).

    python scripts/ensemble_lab.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.idea_lab import SPLIT, path_smape  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402
from pvh.stack import origin_regimes  # noqa: E402

cfg = load_config()
long, panel = load_data(cfg)
hist = history_until(panel, cfg["origin"])
out = resolve(cfg["paths"]["outputs"])
rec = pd.read_csv(out / "backtest_records.csv", parse_dates=["origin", "week_start"])
cands = [m for m in cfg["stack"]["candidates"] if m in set(rec["model"])]
F = rec.pivot_table(index=["origin", "h"], columns="model", values="forecast")
A = rec[rec["model"] == "naive"].set_index(["origin", "h"])["actual"]
reg = origin_regimes(hist, cfg["target"], sorted(rec["origin"].unique()))
turb = F.index.get_level_values("origin").map(reg).to_numpy() == "turbulent"
h = F.index.get_level_values("h").to_numpy()


def gmean(cols):
    return np.exp(np.log(F[cols]).mean(axis=1))


FAMILIES = {   # семейства кандидатов: сначала среднее внутри семейства, потом между
    "одномерные": ["naive", "theta", "arima"], "драйверы Китая": ["catch_up_spot", "catch_up_asym", "ar_x"],
    "давление": ["pressure", "pressure_fut", "pressure_med", "pressure_fut_med"],
    "сырьё и рынок": ["cost_spread", "futures_drift"], "шоки и аналоги": ["post_shock", "analogs"], "индикатор": ["ind_macd"],
}
ens = F["ens_inv"]
ideas = {
    "медиана кандидатов": np.exp(np.log(F[cands]).median(axis=1)),
    "усечённое среднее (без крайних)": np.exp(np.log(F[cands]).apply(lambda r: np.sort(r)[2:-2].mean(), axis=1)),
    "ансамбль наполовину к naive": np.exp(0.5 * np.log(ens) + 0.5 * np.log(F["naive"])),
    "ансамбль + pressure пополам": np.exp(0.5 * np.log(ens) + 0.5 * np.log(F["pressure"])),
    "режим: шок → pressure_fut, штиль → naive": pd.Series(np.where(turb, F["pressure_fut"], F["naive"]), index=F.index),
    "режим: шок → ансамбль, штиль → naive": pd.Series(np.where(turb, ens, F["naive"]), index=F.index),
    "режим: шок → ансамбль, штиль → ансамбль к naive": pd.Series(
        np.where(turb, ens, np.exp(0.5 * np.log(ens) + 0.5 * np.log(F["naive"]))), index=F.index),
    "h1 = naive, дальше ансамбль": pd.Series(np.where(h == 1, F["naive"], ens), index=F.index),
    "баланс семейств": np.exp(pd.concat([np.log(F[[m for m in v if m in F]]).mean(axis=1) for v in FAMILIES.values()],
                                        axis=1).mean(axis=1)),
    "только Китай и давление": gmean(["catch_up_spot", "catch_up_asym", "pressure", "pressure_fut"]),
    "все 36 моделей поровну": gmean([m for m in F.columns if not m.startswith("ens_")]),
    "абсурд: наоборот (знак изменения ансамбля)": F["naive"] ** 2 / ens,
    "абсурд: постоянный дрейф −0.1%/нед": F["naive"] * np.exp(-0.001 * h),
    "абсурд: прогноз = цена 13 недель назад": None,   # заполняется ниже
}
lp = np.log(hist[cfg["target"]]).ffill()
lag13 = np.exp(lp.shift(13))
ideas["абсурд: прогноз = цена 13 недель назад"] = pd.Series(
    lag13.reindex(F.index.get_level_values("origin")).to_numpy(), index=F.index)


def smape_by_origin(fc: pd.Series) -> pd.Series:
    e = 200 * (fc - A).abs() / (fc.abs() + A.abs())
    return e.groupby(level="origin").mean()


base = smape_by_origin(ens)


def periods(s):
    d = s - base
    return float(d[d.index < SPLIT].mean()), float(d[d.index >= SPLIT].mean())


rng = np.random.default_rng(0)
null = np.array([periods(smape_by_origin(gmean(list(rng.choice(cands, 10, replace=False))))) for _ in range(60)])
th = np.quantile(null, 0.05, axis=0)
rows = []
for name, fc in ideas.items():
    d = periods(smape_by_origin(fc))
    ok = d[0] < min(0, th[0]) and d[1] < min(0, th[1])
    rows.append({"идея": name, "к ens_inv 2017–23": round(d[0], 3), "к ens_inv 2024–26": round(d[1], 3),
                 "вердикт": "работает" if ok else "нет"})
res = pd.DataFrame(rows).set_index("идея")
pd.set_option("display.width", 200)
print(f"порог «случайных ансамблей» (5%): {th.round(3)}")
print(res.sort_values("к ens_inv 2017–23").to_string())

log = ROOT / "docs" / "IDEAS_LOG.md"
run_no = 1 + (log.read_text(encoding="utf-8").count("## Сборка прогноза, прогон ") if log.exists() else 0)
lines = [f"\n## Сборка прогноза, прогон {run_no}\n",
         "Сравнение с текущей сдачей ens_inv (sMAPE, п.п., минус = лучше). "
         f"Порог — лучше 95% случайных ансамблей: {th[0]:+.3f} / {th[1]:+.3f}\n",
         "| идея | 2017–23 | 2024–26 | вердикт |", "|---|---|---|---|"]
lines += [f"| {i} | {r['к ens_inv 2017–23']:+.3f} | {r['к ens_inv 2024–26']:+.3f} | {r['вердикт']} |" for i, r in res.iterrows()]
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
res.to_csv(out / "ensemble_ideas.csv")
