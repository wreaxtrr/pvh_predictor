"""Фьючерсы на ПВХ Даляньской биржи (контракт V): кривая на дату отсечки = ожидание рынка.

Файл кривой: CSV с колонками date, contract (например V2601), close.
Скачать: `python run.py fetch-futures` (источник — Sina через akshare; эндпоинт самой DCE
снаружи Китая не отвечает). Файл обрезается по дате отсечки при скачивании; implied_log_drift вдобавок
берёт только последний торговый день не позже origin + 6 дней.

Оговорка: фьючерс — внутренний китайский карбидный ПВХ в юанях, а цель — импортный CFR в долларах.
Полезность проверяется бэктестом (модель futures_drift и как член ансамбля), а не верой.
"""
from __future__ import annotations

import re
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.base import Context, Forecaster


def contract_maturity(contract: str) -> pd.Timestamp:
    """V2601 → середина января 2026 (последний торговый день — 10-й торговый день месяца поставки)."""
    m = re.search(r"(\d{2})(\d{2})$", contract)
    if not m:
        raise ValueError(f"Не понимаю код контракта: {contract}")
    return pd.Timestamp(2000 + int(m.group(1)), int(m.group(2)), 15)


@lru_cache(maxsize=4)
def load_curve(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["maturity"] = df["contract"].map(contract_maturity)
    return df.dropna(subset=["close"]).sort_values(["date", "maturity"]).reset_index(drop=True)


def implied_log_drift(curve: pd.DataFrame, origin, horizon: int, max_staleness_days: int = 14) -> np.ndarray:
    """Ожидаемое лог-изменение цены через 1..horizon недель по наклону кривой на дату отсечки.

    Для недель раньше ближайшего контракта дрейф = 0, дальше — линейная интерполяция
    log(цены) по сроку до экспирации.
    """
    origin = pd.Timestamp(origin)
    cutoff = origin + pd.Timedelta(days=6)
    snap = curve[curve["date"] <= cutoff]
    if snap.empty:
        return np.zeros(horizon)
    last_date = snap["date"].max()
    if (cutoff - last_date).days > max_staleness_days:
        warnings.warn(f"Кривая фьючерсов устарела: последняя дата {last_date.date()} при отсечке {origin.date()}")
        return np.zeros(horizon)
    snap = snap[(snap["date"] == last_date) & (snap["maturity"] > last_date)].sort_values("maturity")
    if len(snap) < 2:
        return np.zeros(horizon)
    t = ((snap["maturity"] - origin).dt.days / 7.0).to_numpy()
    lf = np.log(snap["close"].to_numpy(dtype=float))
    curve_h = np.interp(np.arange(1, horizon + 1), t, lf)
    return curve_h - lf[0]


class FuturesDrift(Forecaster):
    """Последняя цена цели × exp(beta · дрейф по фьючерсной кривой)."""

    name = "futures_drift"

    def __init__(self, curve_path: str | Path, beta: float = 1.0):
        if not Path(curve_path).exists():
            raise FileNotFoundError(f"Нет файла кривой {curve_path} — запустите `python run.py fetch-futures`")
        self.curve_path = str(curve_path)
        self.beta = beta

    def predict(self, ctx: Context) -> np.ndarray:
        y = ctx.y()
        drift = implied_log_drift(load_curve(self.curve_path), ctx.origin, ctx.horizon)
        return float(y.iloc[-1]) * np.exp(self.beta * drift)


def fetch_pvc_futures_sina(first_year: int, last_year: int, out_path: str | Path, cutoff, retries: int = 3,
                           pause: float = 1.0) -> pd.DataFrame:
    """Дневные котировки всех контрактов V{yy}{mm} за годы поставки [first_year, last_year], строго до cutoff."""
    import akshare as ak

    frames, failed = [], []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            sym = f"V{year % 100:02d}{month:02d}"
            for attempt in range(retries):
                try:
                    df = ak.futures_zh_daily_sina(symbol=sym)
                    if df is not None and not df.empty:
                        d = pd.DataFrame({"date": pd.to_datetime(df["date"]), "contract": sym,
                                          "close": pd.to_numeric(df["close"], errors="coerce")})
                        frames.append(d[d["date"] <= pd.Timestamp(cutoff)])
                    break
                except Exception:
                    time.sleep(pause * (attempt + 1))
            else:
                failed.append(sym)
            time.sleep(pause)
    if failed:
        warnings.warn(f"Не скачались контракты: {', '.join(failed)} — запустите ещё раз позже")
    if not frames:
        raise RuntimeError("Ничего не скачалось")
    out = pd.concat(frames, ignore_index=True).sort_values(["date", "contract"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def far_contract_series(curve: pd.DataFrame, weeks: pd.DatetimeIndex, ahead_weeks: int = 13) -> pd.Series:
    """Цена контракта с исполнением ближе всего к «неделя + ahead_weeks» на последний торговый день недели.
    Это ожидание рынка о цене в Китае через ~квартал, известное на эту неделю."""
    out = {}
    cur = curve.sort_values("date")
    dates = cur["date"].drop_duplicates().to_numpy()
    for wk in weeks:
        end = np.datetime64(wk + pd.Timedelta(days=6))
        i = np.searchsorted(dates, end, side="right") - 1
        if i < 0 or (end - dates[i]) > np.timedelta64(10, "D"):
            continue
        snap = cur[(cur["date"] == dates[i]) & (cur["maturity"] > dates[i])]
        if snap.empty:
            continue
        target = wk + pd.Timedelta(weeks=ahead_weeks)
        j = (snap["maturity"] - target).abs().to_numpy().argmin()
        out[wk] = float(snap["close"].iloc[j])
    return pd.Series(out, dtype=float).reindex(weeks)
