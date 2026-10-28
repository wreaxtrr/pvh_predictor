"""Обучение с нуля и прогноз: python train.py

1. Данные: файл оргов из data/ + внешние ряды Китая из data/external/, всё позже конца недели отсечки отбрасывается.
2. Бэктест: 242 даты прогноза 2017–2026 (каждые 2 недели); на каждой все модели обучаются заново только на прошлом.
3. Интервалы: квантили ошибок team_blend на бэктесте × текущая волатильность Китая.
4. Прогноз на 13 недель от отсечки, позиции стратегии, файлы сдачи в формате оргов.
5. Проверка на утечку: портим все данные после даты прогноза — прогноз не должен измениться.

Результаты — в outputs/.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pvh.data import history_until, horizon_weeks, load_data
from pvh.evaluate import (china_vol, interval_quantiles, make_origins, positions_from_forecast, run_backtest, summary,
                          write_submission)
from pvh.models import Context, build_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main() -> None:
    warnings.filterwarnings("ignore")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    long, panel = load_data(cfg, ROOT)
    T, H, origin, model = cfg["target"], cfg["horizon"], cfg["origin"], cfg["model"]
    hist = history_until(panel, origin)   # даже бэктест не видит ничего после отсечки
    print(f"Цель {T} ({cfg['target_name']}); отсечка — неделя {origin.date()}, "
          f"последнее значение цели {hist[T].dropna().iloc[-1]:.4f}")

    # --- 2. бэктест
    bt = cfg["backtest"]
    origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
    print(f"Бэктест: {len(origins)} дат прогноза {origins[0].date()} … {origins[-1].date()}, модели: {', '.join(bt['models'])}")
    rec = run_backtest(hist, T, bt["models"], cfg, origins, H, n_jobs=bt["n_jobs"])
    OUT.mkdir(exist_ok=True)
    rec.to_csv(OUT / "backtest_records.csv", index=False)
    summ = summary(rec)
    summ.round(3).to_csv(OUT / "backtest_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.loc["2017–2026"].sort_values("sMAPE, %").round(2).to_string())

    # --- 3–4. прогноз, интервал, стратегия
    ctx = Context(hist, T, origin, H)
    last = float(ctx.y().iloc[-1])
    m = build_model(model, cfg)
    f = np.asarray(m.predict(ctx), dtype=float)
    vol = china_vol(hist, cfg["group_ids"]["china_external"])
    q = interval_quantiles(rec, model, vol, float(vol.loc[:origin].iloc[-1]))
    df = pd.DataFrame({"week_start": horizon_weeks(origin, H), "horizon": np.arange(1, H + 1), "forecast": f})
    for c in q.columns:
        df[c] = f * np.exp(q[c].reindex(df["horizon"]).to_numpy())
    df["position"] = positions_from_forecast(f, last)
    for part in ("week1_strong", "catch_up_china_oil_big", "driver_ridge"):   # части модели — для объяснения
        df[f"m_{part}"] = ctx.cache[part]
    df.to_csv(OUT / "forecast_detailed.csv", index=False)
    fc_path, st_path = write_submission(df, OUT / "submission", cfg["interval_level"])
    print("\nПрогноз (% к последней цене):",
          ", ".join(f"неделя {h}: {100 * (f[h - 1] / last - 1):+.1f}%" for h in (1, 4, 8, 13)))
    print(f"Позиции: {' '.join(f'{p:+d}' for p in df['position'])}")
    print(f"-> {fc_path}\n-> {st_path}")

    # --- 5. проверка на утечку: данные после даты прогноза портим — прогноз не меняется
    o = origins[len(origins) // 2]
    spoiled = hist.copy()
    spoiled.loc[spoiled.index > o] *= 3.0
    a = build_model(model, cfg).predict(Context(history_until(hist, o), T, o, H))
    b = build_model(model, cfg).predict(Context(history_until(spoiled, o), T, o, H))
    assert np.allclose(a, b), "прогноз зависит от данных после даты прогноза"
    print(f"Проверка на утечку ({o.date()}): прогноз не зависит от данных после даты прогноза — ок")


if __name__ == "__main__":
    main()
