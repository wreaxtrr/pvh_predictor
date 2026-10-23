"""Лаборатория идей уровня «как модель учится»: варианты лучших моделей против их базовых версий.

Вариант «работает», если лучше своей базовой модели по sMAPE и на 2017–2023, и на 2024–2026 сильнее
порога случайности (тот же, что у лаборатории признаков: лучше 95% плацебо-шумов при добавлении к ядру).
Плацебо-варианты: «Достык догоняет золото / биткоин» вместо Китая — должны провалиться.

    python scripts/variant_lab.py
"""
import sys
from datetime import datetime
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
from pvh.models.direct import DirectLinear  # noqa: E402
from pvh.models.pressure import Pressure  # noqa: E402
from pvh.models.analogs import Analogs  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402

cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
out = resolve(cfg["paths"]["outputs"])
g = cfg["group_ids"]
ext = g["china_external"]
curve = resolve(cfg["models"]["futures_curve"])


def f_cost_shock(costs, k=2.0, window=52):
    """Сырьё влияет только при крупных скачках: изменение за 4 недели, если оно больше k σ, иначе 0."""
    def f(panel, sid):
        out = {}
        for c in [c for c in costs if c in panel.columns]:
            r4 = D.log_price(panel, c).diff(4)
            sd = r4.rolling(window, min_periods=window // 2).std()
            out[f"{c}_shock4"] = r4.where(r4.abs() > k * sd, 0.0)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_big_moves(cols, k=2.0, window=52, ks=(1, 4)):
    """Только крупные движения ряда (больше k σ), мелкие — 0."""
    def f(panel, sid):
        out = {}
        for c in [c for c in cols if c in panel.columns]:
            lp = D.log_price(panel, c)
            for n in ks:
                r = lp.diff(n)
                sd = r.rolling(window, min_periods=window // 2).std()
                out[f"{c}_big{n}"] = r.where(r.abs() > k * sd, 0.0)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_big_updown(cols, k=2.0, window=52, ks=(1, 4)):
    """Крупные движения раздельно вверх и вниз (Достык поднимается быстрее, чем опускается)."""
    base = f_big_moves(cols, k, window, ks)

    def f(panel, sid):
        F = base(panel, sid)
        out = {}
        for c in F.columns:
            out[f"{c}_up"] = F[c].clip(lower=0)
            out[f"{c}_dn"] = F[c].clip(upper=0)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_stale_x_china(leaders):
    """Крупное движение Китая × сколько недель цена Достыка стоит (накопилось — сдвинется сильнее)."""
    big = f_big_moves(leaders, ks=(4,))

    def f(panel, sid):
        lp = D.log_price(panel, sid)
        moved = (lp.diff().abs() > 1e-9).astype(float).where(lp.notna())
        stale = moved.groupby(moved.cumsum()).cumcount().astype(float)
        B = big(panel, sid)
        return pd.DataFrame({f"{c}_x_stale": B[c] * np.log1p(stale) for c in B.columns}, index=panel.index)
    return f


def f_turbulent_catch_up(leaders, window=13, q=0.7):
    """Догоняние Китая отдельно в турбулентный режим (сила передачи в шоке другая)."""
    base = D.f_catch_up_asym(leaders)

    def f(panel, sid):
        F = base(panel, sid)
        lp = D.log_price(panel, sid)
        vol = lp.diff().rolling(window, min_periods=window // 2).std()
        turb = (vol > vol.expanding(52).quantile(q)).astype(float).where(vol.notna())
        for c in list(F.columns):
            F[f"{c}_turb"] = F[c] * turb
        return F
    return f


variants = {   # имя: (базовая модель, объект)
    "pressure_hl104": ("pressure", Pressure(ext, halflife=104)),
    "pressure_hl52": ("pressure", Pressure(ext, halflife=52)),
    "pressure_trend": ("pressure", Pressure(ext, china_path="trend")),
    "pressure_spot_only": ("pressure", Pressure(["x_spot_V_usd"])),
    "pressure_fut_only": ("pressure", Pressure(["x_fut_V0_usd"])),
    "pressure_cfr_orgs": ("pressure", Pressure(g["china"])),
    "pressure_all_china": ("pressure", Pressure(ext + g["china"])),
    "pressure_plus_pp_coal": ("pressure", Pressure(ext + ["x_spot_PP_spot", "x_fut_JM0_close"])),
    "pressure_fut_hl104": ("pressure_fut", Pressure(ext, china_path="futures", curve_path=curve, halflife=104)),
    "catch_up_asym_hl104": ("catch_up_asym", DirectLinear(D.f_catch_up_asym(ext), "x", halflife=104)),
    "catch_up_asym_hl52": ("catch_up_asym", DirectLinear(D.f_catch_up_asym(ext), "x", halflife=52)),
    "cost_shock": ("cost_spread", DirectLinear(f_cost_shock(g["costs"]), "x")),
    # --- семейство «важны только крупные движения» (после успеха cost_shock)
    "china_big_moves": ("naive", DirectLinear(f_big_moves(ext), "x")),
    "catch_up_plus_china_big": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext)), "x")),
    "catch_up_plus_cost_shock": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_cost_shock(g["costs"])), "x")),
    "own_big_moves": ("naive", DirectLinear(f_big_moves([T]), "x")),
    "oil_big_moves": ("naive", DirectLinear(f_big_moves(["S052", "S003"], ks=(4,)), "x")),
    "catch_up_turbulent": ("catch_up_asym", DirectLinear(f_turbulent_catch_up(ext), "x")),
    "placebo_big_moves_gold": ("naive", DirectLinear(f_big_moves(["x_fut_AU0_close"]), "x")),
    "catch_up_plus_upstream_big": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(
        ["x_fut_PP0_close", "x_fut_MA0_close", "x_fut_JM0_close"])), "x")),
    "catch_up_plus_china_big_updown": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_updown(ext)), "x")),
    "catch_up_plus_china_big_k3": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext, k=3.0)), "x")),
    "catch_up_plus_china_big_lag2": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext, ks=(1, 2, 4))), "x")),
    "catch_up_plus_china_big_hl104": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext)), "x", halflife=104)),
    "catch_up_big_plus_fx_big": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                            f_big_moves(["x_fx_USDKZT", "x_fx_USDRUB"])), "x")),
    "catch_up_big_plus_oil_big": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                             f_big_moves(["S052"], ks=(4,))), "x")),
    "catch_up_big_plus_own_big": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                             f_big_moves([T])), "x")),
    "catch_up_big_plus_news_pvc": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                              f_big_moves(["x_news_pvc_vol"])), "x")),
    "placebo_catch_up_big_plus_btc_big": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                                     f_big_moves(["x_fx_BTC"])), "x")),
    "cost_shock_plus_brent": ("cost_shock", DirectLinear(f_cost_shock(g["costs"] + ["S052"]), "x")),
    "catch_up_big_oil_hl104": ("catch_up_big_plus_oil_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                                   f_big_moves(["S052"], ks=(4,))), "x", halflife=104)),
    "analogs_own_only": ("analogs", Analogs(pool=[])),
    "placebo_cost_shock_plus_gold": ("cost_shock", DirectLinear(f_cost_shock(g["costs"] + ["x_fut_AU0_close"]), "x")),
    "catch_up_big_k15": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext, k=1.5)), "x")),
    "catch_up_big_plus_basis_big": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                               f_big_moves(["x_spot_V_basis_rate"])), "x")),
    "catch_up_big_plus_stale": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                           f_stale_x_china(ext)), "x")),
    "catch_up_big_plus_methanol_big": ("catch_up_china_big", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(ext),
                                                                                  f_big_moves(["x_fut_MA0_close"])), "x")),
    "placebo_catch_up_plus_gold_big": ("catch_up_asym", DirectLinear(D.combine(D.f_catch_up_asym(ext), f_big_moves(["x_fut_AU0_close"])), "x")),
    "placebo_pressure_gold": ("pressure", Pressure(["x_fut_AU0_close"])),
    "placebo_pressure_btc": ("pressure", Pressure(["x_fx_BTC"])),
}
import argparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only")
args = ap.parse_args()
if args.only:
    variants = {k: v for k, v in variants.items() if k in args.only.split(",")}
models = {}
for name, (_, m) in variants.items():
    m.name = name
    models[name] = m

with parallel_config(backend="loky", inner_max_num_threads=1):
    parts = Parallel(n_jobs=4)(delayed(_one_origin)(hist, T, models, o, H) for o in origins)
rec_v = pd.concat([r for p in parts for r in p], ignore_index=True)
vrec = out / "variants_records.csv"
if vrec.exists():
    old = pd.read_csv(vrec, parse_dates=["origin", "week_start"])
    rec_v = pd.concat([old[~old["model"].isin(models)], rec_v], ignore_index=True)
rec_v.to_csv(vrec, index=False)

base = pd.read_csv(out / "backtest_records.csv", parse_dates=["origin", "week_start"])
s = path_smape(pd.concat([base, rec_v], ignore_index=True))
TH = (-0.023, -0.009)   # порог случайности из лаборатории признаков (5% плацебо, «поверх ядра»)
rows = []
for name, (b, _) in variants.items():
    d = s[name] - s[b]
    p = (float(d[d.index < SPLIT].mean()), float(d[d.index >= SPLIT].mean()))
    dn = s[name] - s["naive"]
    ok = p[0] < TH[0] and p[1] < TH[1]
    rows.append({"вариант": name, "база": b, "к базе 2017–23": round(p[0], 3), "к базе 2024–26": round(p[1], 3),
                 "sMAPE": round(s[name].mean(), 3), "к naive": round(dn.mean(), 3), "вердикт": "работает" if ok else "нет"})
res = pd.DataFrame(rows).set_index("вариант")
pd.set_option("display.width", 200)
print(res.to_string())
vpath = out / "variant_ideas.csv"
if vpath.exists():
    prev = pd.read_csv(vpath, index_col="вариант")
    res = pd.concat([prev[~prev.index.isin(res.index)], res])
res.to_csv(vpath)
res = res.loc[[n for n in variants]]
log = ROOT / "docs" / "IDEAS_LOG.md"
lines = [f"\n## Как модель учится, прогон {datetime.now():%Y-%m-%d %H:%M}\n",
         f"Вариант против своей базовой модели (sMAPE, п.п., минус = лучше). Порог: {TH[0]:+.3f} / {TH[1]:+.3f}\n",
         "| вариант | база | 2017–23 | 2024–26 | sMAPE | к naive | вердикт |", "|---|---|---|---|---|---|---|"]
lines += [f"| {i} | {r['база']} | {r['к базе 2017–23']:+.3f} | {r['к базе 2024–26']:+.3f} | {r['sMAPE']:.3f} | "
          f"{r['к naive']:+.3f} | {r['вердикт']} |" for i, r in res.iterrows()]
with open(log, "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
