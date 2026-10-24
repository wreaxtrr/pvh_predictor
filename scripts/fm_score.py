"""Оценка внешних прогнозов (outputs/fm/*.npz) по протоколу autolab.Scorer.

    python scripts/fm_score.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import Scorer  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402
from pvh.report import REGIMES  # noqa: E402

cfg = load_config()
OUT = resolve(cfg["paths"]["outputs"])
rec = pd.read_csv(OUT / "backtest_records.csv", parse_dates=["origin"])
sc = Scorer(rec, cfg["forecast"]["model"], regimes=REGIMES)
rows = []
for f in sorted((OUT / "fm").glob("*.npz")):
    z = np.load(f)
    assert (pd.DatetimeIndex(z["origins"]) == sc.origins).all(), f
    rows.append({"модель": f.stem, **sc.score(z["F"])})
res = pd.DataFrame(rows).set_index("модель")
res.to_csv(OUT / "fm" / "scores.csv")
pd.set_option("display.width", 250)
cols = ["к naive: sMAPE", "к naive: dev", "к naive: conf", "h1", "h1 к naive: dev", "h1 к naive: conf",
        "вместо bg: dev", "вместо bg: conf", "третьим: dev", "третьим: conf"]
print(res[cols].round(3).to_string())
