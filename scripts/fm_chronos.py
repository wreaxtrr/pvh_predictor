"""Foundation-модели временных рядов (Chronos) в том же rolling-origin, что и все модели.

Запуск в отдельном окружении (torch не входит в requirements проекта):
    python -m venv fm_venv && fm_venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    fm_venv/bin/pip install chronos-forecasting
    python scripts/fm_export.py               # ряды и даты отсечки -> outputs/fm/
    fm_venv/bin/python scripts/fm_chronos.py --model amazon/chronos-bolt-small

На каждую дату отсечки модель видит только ряд до последней известной недели (zero-shot, без дообучения).
Chronos-Bolt выпущен в ноябре 2024, Chronos-2 — в октябре 2025: периода после отсечки (июль 2026) в их обучении нет.
Результат: outputs/fm/<имя>.npz — медианный прогноз [дата отсечки, h].
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="amazon/chronos-bolt-small")
ap.add_argument("--cov", default="", help="ковариаты для Chronos-2 через запятую: spot,fut,oil")
ap.add_argument("--context", type=int, default=0, help="длина контекста, недель (0 — вся история)")
ap.add_argument("--log", action="store_true", help="подавать лог-цену")
args = ap.parse_args()
torch.set_num_threads(2)

S = pd.read_csv(ROOT / "outputs/fm/series.csv", index_col=0, parse_dates=True)
O = pd.read_csv(ROOT / "outputs/fm/origins.csv", parse_dates=["origin", "t0"])
H = 13
covs = [c for c in args.cov.split(",") if c]

if "chronos-2" in args.model:
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(args.model, device_map="cpu")
else:
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(args.model, device_map="cpu", torch_dtype=torch.float32)

F = np.full((len(O), H), np.nan)
batch_ctx, batch_meta = [], []


def series_until(col, t0):
    s = S[col].loc[:t0]
    s = s.loc[s.first_valid_index():]
    return s.interpolate(limit_area="inside").ffill()


for i, r in O.iterrows():
    y = series_until("y_interp", r.t0)
    if args.context:
        y = y.iloc[-args.context:]
    v = np.log(y.to_numpy()) if args.log else y.to_numpy()
    n_pred = H + int(r.gap)
    if "chronos-2" in args.model:
        task = {"target": v}
        if covs:
            task["past_covariates"] = {c: np.log(series_until(c, r.t0).reindex(y.index).ffill().bfill().to_numpy()) for c in covs}
        q, mean = pipe.predict_quantiles([task], prediction_length=n_pred, quantile_levels=[0.5])
        med = q[0][0, :, 0].numpy()
    else:
        q, mean = pipe.predict_quantiles(torch.tensor(v, dtype=torch.float32)[None], prediction_length=n_pred,
                                         quantile_levels=[0.5])
        med = q[0, :, 0].numpy()
    med = med[int(r.gap):int(r.gap) + H]
    F[i] = np.exp(med) if args.log else med
    if i % 40 == 0:
        print(i, r.origin.date(), np.round(F[i, [0, 3, 12]], 4), flush=True)

name = args.model.split("/")[-1] + (f"_cov-{'-'.join(covs)}" if covs else "") + (f"_ctx{args.context}" if args.context else "") \
    + ("_log" if args.log else "")
np.savez_compressed(ROOT / "outputs/fm" / f"{name}.npz", F=F, origins=O["origin"].to_numpy().astype("datetime64[ns]"))
print("->", name)
