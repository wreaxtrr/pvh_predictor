"""Общая часть фабрики идей: признаки по описанию идеи (spec) из банка групп.

spec = {"groups": [...], "loss", "shrink", "halflife", "winsor",
        "placebo": None | {"kind": "noise"|"shift", "seed", "replace": группа},
        "ops": {группа: преобразование} (необязательно), "interact": [группа1, группа2] (необязательно)}
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OPS = ["lag1", "lag2", "ma3", "sign", "sq", "abs"]


def apply_op(X: pd.DataFrame, op: str) -> pd.DataFrame:
    """Преобразования только по прошлому: лаги, скользящее среднее назад, поэлементные функции."""
    if op == "lag1":
        return X.shift(1)
    if op == "lag2":
        return X.shift(2)
    if op == "ma3":
        return X.rolling(3, min_periods=2).mean()
    if op == "sign":
        return np.sign(X)
    if op == "sq":
        return X * X.abs()
    if op == "abs":
        return X.abs()
    return X


def features(spec: dict, bank: dict) -> pd.DataFrame:
    parts = []
    for g in spec["groups"]:
        X = bank[g]
        pl = spec.get("placebo")
        if pl and g == pl["replace"]:
            r = np.random.default_rng(pl["seed"])
            if pl["kind"] == "noise":
                X = pd.DataFrame(r.normal(size=X.shape), index=X.index, columns=[f"placebo:{c}" for c in X.columns])
            else:                                       # сдвиг по кругу на 1–5 лет: распределение то же, связи нет
                shift = int(r.integers(52, 260))
                X = pd.DataFrame(np.roll(X.to_numpy(), shift, axis=0), index=X.index, columns=[f"placebo:{c}" for c in X.columns])
        op = spec.get("ops", {}).get(g)
        if op:
            X = apply_op(X, op).add_suffix(f"|{op}")
        parts.append(X)
    if spec.get("interact"):
        a, b = [p for p, g in zip(parts, spec["groups"]) if g in spec["interact"]][:2]
        parts.append(pd.DataFrame({"interact": a.iloc[:, 0] * b.iloc[:, 0]}, index=a.index))
    return pd.concat(parts, axis=1)
