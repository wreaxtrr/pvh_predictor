"""Chronos-2 с дообучением (LoRA) на рядах ПВХ — без заглядывания вперёд.

Для каждого года Y ≥ --from-year модель дообучается на данных строго до 1 января Y (Достык + все рынки ПВХ, ковариаты —
спот и фьючерс Китая) и прогнозирует даты отсечки года Y; контекст прогноза — только до последней известной недели.

    fm_venv/bin/python scripts/fm_chronos_ft.py --steps 150
Результат: outputs/fm/chronos-2-ft_cov-spot-fut.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--from-year", type=int, default=2021, help="раньше — без дообучения (рынков ПВХ в данных ещё нет)")
args = ap.parse_args()
torch.set_num_threads(2)
from chronos import Chronos2Pipeline  # noqa: E402

S = pd.read_csv(ROOT / "outputs/fm/series.csv", index_col=0, parse_dates=True)
P = pd.read_csv(ROOT / "outputs/fm/pool.csv", index_col=0, parse_dates=True)       # рынки ПВХ (fm_export.py)
O = pd.read_csv(ROOT / "outputs/fm/origins.csv", parse_dates=["origin", "t0"])
H = 13
base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")


def logser(s, until):
    s = s.loc[:until]
    s = s.loc[s.first_valid_index():] if s.notna().any() else s.iloc[:0]
    return np.log(s.interpolate(limit_area="inside").ffill())


def task(col_series, until):
    y = logser(col_series, until)
    cov = {c: logser(S[c], until).reindex(y.index).ffill().bfill().to_numpy() for c in ("spot", "fut")}
    return {"target": y.to_numpy(), "past_covariates": cov}


F = np.full((len(O), H), np.nan)
for year in sorted(O["origin"].dt.year.unique()):
    cut = pd.Timestamp(year, 1, 1) - pd.Timedelta(days=1)
    train = [task(S["y_interp"], cut)] + [task(P[c], cut) for c in P.columns if P[c].loc[:cut].notna().sum() > 52]
    train = [t for t in train if len(t["target"]) > 52]
    pipe = base if (not train or year < args.from_year) else base.fit(train, prediction_length=H, finetune_mode="lora", learning_rate=args.lr, num_steps=args.steps,
                    batch_size=32, context_length=512, output_dir=str(ROOT / "outputs/fm/ft_tmp"),
                    remove_printer_callback=True)
    rows = O[O["origin"].dt.year == year]
    for i, r in rows.iterrows():
        t = task(S["y_interp"], r.t0)
        n = H + int(r.gap)
        q, _ = pipe.predict_quantiles([t], prediction_length=n, quantile_levels=[0.5])
        F[i] = np.exp(q[0][0, :, 0].numpy()[int(r.gap):int(r.gap) + H])
    print(year, "рядов в обучении", len(train), "дат", len(rows), flush=True)
np.savez_compressed(ROOT / "outputs/fm" / "chronos-2-ft_cov-spot-fut.npz", F=F, origins=O["origin"].to_numpy().astype("datetime64[ns]"))
print("-> chronos-2-ft_cov-spot-fut")
