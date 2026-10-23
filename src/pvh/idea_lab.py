"""Лаборатория идей: придумали признак → проверили по заранее заданным правилам → записали в журнал.

Идея — функция признаков для DirectLinear (models/direct.py): признак на t → лог-изменение цены
через h недель, Ridge на каждый горизонт, обучение только на прошлом. Каждая идея проверяется трижды:
  A. Сама по себе: лучше naive по sMAPE и на 2017–2023, и отдельно на 2024–2026,
     и ни в одном режиме рынка не хуже naive больше чем на 1 п.п.
  B. Как член ансамбля: равновесный ансамбль кандидатов + идея лучше ансамбля без неё на обоих периодах.
  C. Поверх ядра: модель «ядро + идея» лучше «ядра» на обоих периодах. Ядро — догоняние Китая
     (catch_up_asym): основная информация о Достыке — в связи с Китаем, и вопрос в том, что идея к ней добавляет.
Для B и C порог калибруется плацебо: 20 вариантов случайного шума дают распределение «эффекта
случайности»; идея проходит, только если её выигрыш больше, чем у 95% плацебо (на обоих периодах).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import smape
from .models.direct import DirectLinear
from .report import REGIMES

SPLIT = pd.Timestamp("2024-01-01")
PERIODS = ("2017–23", "2024–26")


def path_smape(records: pd.DataFrame) -> pd.DataFrame:
    """sMAPE по пути: строки — даты отсечки, колонки — модели."""
    r = records.dropna(subset=["actual", "forecast"])
    e = 200 * (r["forecast"] - r["actual"]).abs() / (r["forecast"].abs() + r["actual"].abs())
    return r.assign(err=e).groupby(["origin", "model"])["err"].mean().unstack("model")


def equal_ensemble(records: pd.DataFrame, members, name: str) -> pd.DataFrame:
    r = records[records["model"].isin(members)].copy()
    r = r[np.isfinite(r["forecast"]) & (r["forecast"] > 0)]
    r["lf"] = np.log(r["forecast"])
    out = r.groupby(["origin", "h"]).agg(lf=("lf", "mean"), actual=("actual", "first"),
                                         week_start=("week_start", "first"), last_value=("last_value", "first"),
                                         n=("model", "nunique")).reset_index()
    out = out[out["n"] == len(members)]
    return out.assign(model=name, forecast=np.exp(out["lf"]))[records.columns]


def _by_period(d: pd.Series) -> tuple[float, float]:
    return float(d[d.index < SPLIT].mean()), float(d[d.index >= SPLIT].mean())


def deltas(records: pd.DataFrame, idea: str, candidates, core: str, baseline: str = "naive") -> dict:
    """Все разницы sMAPE для идеи (минус = лучше)."""
    s = path_smape(records)
    out = {}
    if idea in s:
        d = s[idea] - s[baseline]
        out["A"] = _by_period(d)
        reg = [d[(s.index >= a) & (s.index <= b)].mean() for _, a, b in REGIMES]
        out["A_worst"] = float(np.nanmax(reg))
        e = path_smape(pd.concat([equal_ensemble(records, candidates, "base"),
                                  equal_ensemble(records, list(candidates) + [idea], "with")]))
        if {"base", "with"} <= set(e.columns):
            out["B"] = _by_period(e["with"] - e["base"])
    plus = f"{idea}+core"
    if plus in s and core in s:
        out["C"] = _by_period(s[plus] - s[core])
    return out


def placebo_thresholds(placebo_deltas: list[dict], q: float = 0.05) -> dict:
    """Порог «лучше 95% плацебо» для B и C по каждому периоду."""
    th = {}
    for key in ("B", "C"):
        vals = np.array([p[key] for p in placebo_deltas if key in p])
        if len(vals):
            th[key] = tuple(np.quantile(vals[:, i], q) for i in range(2))
    return th


def judge(dl: dict, th: dict) -> str:
    if "A" not in dl:
        return "ошибка"
    passed = []
    if dl["A"][0] < 0 and dl["A"][1] < 0 and dl["A_worst"] <= 1.0:
        passed.append("сама")
    for key, label in (("B", "в ансамбле"), ("C", "поверх ядра")):
        if key in dl and key in th and dl[key][0] < min(0, th[key][0]) and dl[key][1] < min(0, th[key][1]):
            passed.append(label)
    return "работает: " + ", ".join(passed) if passed else "нет"


def lin(features, name: str, pool=()) -> DirectLinear:
    return DirectLinear(features, name=name, pool=pool)
