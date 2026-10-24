"""Экспорт ряда цели, ковариат и дат отсечки для внешних моделей (foundation-модели в отдельном окружении).

    python scripts/fm_export.py   ->  outputs/fm/series.csv, outputs/fm/origins.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import DirectEngine  # noqa: E402
from pvh.backtest import make_origins  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.data import history_until  # noqa: E402
from pvh.pipeline import load_data  # noqa: E402

cfg = load_config()
long, panel = load_data(cfg)
T, H = cfg["target"], cfg["horizon"]
hist = history_until(panel, cfg["origin"])
bt = cfg["backtest"]
origins = make_origins(hist, T, H, bt["first_origin"], bt["step_weeks"], bt["min_history_weeks"])
eng = DirectEngine(hist, T, origins, H)
out = resolve(cfg["paths"]["outputs"]) / "fm"
out.mkdir(parents=True, exist_ok=True)
cols = {"y": T, "spot": "x_spot_V_usd", "fut": "x_fut_V0_usd", "oil": cfg["group_ids"]["oil"][0]}
df = pd.DataFrame({k: hist[v] for k, v in cols.items()})
df["y_interp"] = np.exp(eng.d)          # как в движке: лог-интерполяция пропусков до 4 недель внутри ряда
df.to_csv(out / "series.csv")
pool = [c for c in cfg["models"]["pool"] if c in hist and c != T]
hist[pool].to_csv(out / "pool.csv")      # рынки ПВХ — для дообучения внешних моделей
pd.DataFrame({"origin": eng.origins, "t0": [hist.index[i] for i in eng.t0], "gap": eng.gap}).to_csv(out / "origins.csv", index=False)
# боевая дата: одна строка с отсечкой из конфига
pd.DataFrame({"origin": [cfg["origin"]], "t0": [hist[T].last_valid_index()], "gap": [0]}).to_csv(out / "origin_final.csv", index=False)
print(f"-> {out}")
