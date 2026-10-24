"""Классические одномерные модели из statsforecast в том же rolling-origin: AutoETS, AutoCES, AutoTheta,
AutoARIMA, DynamicOptimizedTheta, а также модели прерывистого спроса (Croston, TSB, ADIDA, IMAPA) — цена Достыка
меняется ступеньками примерно в половине недель, это похоже на прерывистый ряд изменений.

    fm_venv/bin/python scripts/fm_statsforecast.py      (после python scripts/fm_export.py)
Результат: outputs/fm/sf_<модель>.npz
"""
from pathlib import Path

import numpy as np
import pandas as pd
from statsforecast.models import (ADIDA, IMAPA, TSB, AutoARIMA, AutoCES, AutoETS, AutoTheta, CrostonOptimized,
                                  DynamicOptimizedTheta)

ROOT = Path(__file__).resolve().parents[1]
S = pd.read_csv(ROOT / "outputs/fm/series.csv", index_col=0, parse_dates=True)
O = pd.read_csv(ROOT / "outputs/fm/origins.csv", parse_dates=["origin", "t0"])
H = 13
LEVEL = {"AutoETS": lambda: AutoETS(season_length=1), "AutoCES": lambda: AutoCES(season_length=1),
         "AutoTheta": lambda: AutoTheta(season_length=1), "AutoARIMA": lambda: AutoARIMA(season_length=1),
         "DOTheta": lambda: DynamicOptimizedTheta(season_length=1)}
# прерывистые: прогнозируют средний недельный шаг; уровень = последняя цена + h × шаг
INTERMITTENT = {"Croston": CrostonOptimized, "TSB": lambda: TSB(alpha_d=0.1, alpha_p=0.1), "ADIDA": ADIDA, "IMAPA": IMAPA}

for name in list(LEVEL) + list(INTERMITTENT):
    F = np.full((len(O), H), np.nan)
    for i, r in O.iterrows():
        y = S["y_interp"].loc[:r.t0]
        y = np.log(y.loc[y.first_valid_index():].interpolate(limit_area="inside").ffill().to_numpy())
        n = H + int(r.gap)
        try:
            if name in LEVEL:
                f = LEVEL[name]().forecast(y=y, h=n)["mean"]
            else:
                d = np.diff(y)
                up = np.clip(d, 0, None)
                dn = np.clip(-d, 0, None)
                mk = INTERMITTENT[name]
                su = mk().forecast(y=up, h=n)["mean"]
                sd = mk().forecast(y=dn, h=n)["mean"]
                f = y[-1] + np.cumsum(su - sd)
            F[i] = np.exp(np.asarray(f)[int(r.gap):int(r.gap) + H])
        except Exception as e:
            print(name, r.origin.date(), e)
            F[i] = np.exp(y[-1])
    np.savez_compressed(ROOT / "outputs/fm" / f"sf_{name}.npz", F=F, origins=O["origin"].to_numpy().astype("datetime64[ns]"))
    print("->", name, flush=True)
