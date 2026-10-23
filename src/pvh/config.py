from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if str(cfg.get("origin", "auto")).lower() != "auto":
        cfg["origin"] = pd.Timestamp(cfg["origin"])
    return cfg


def resolve(rel: str | Path) -> Path:
    """Путь из конфига считаем относительно корня репозитория."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
