"""Фьючерсы на ПВХ Даляньской биржи (контракт V): кривая на дату отсечки = ожидание рынка.

Два файла (пути — `models.futures_main` и `models.futures_curve` в config.yaml):
- главный контракт V0: date, close, volume, hold — непрерывный ряд с 2009 года, без склейки роллов;
- кривая: date, contract (например V2601), close — все контракты по дням.

Скачать: `python run.py fetch-futures` (Sina через akshare: контракты с V1903, торги с 2018 года) или
`python run.py fetch-futures --source dce` (сайт DCE: кривая с 2009 года, долго; сайт закрыт антибот-защитой
и скриптам обычно отвечает HTTP 412).
В файлах будут и даты после отсечки — это нормально: в недельную панель всё попадает по дате торгов,
а модели видят панель только до origin (см. weekly_series ниже и data.history_until).

Оговорка: фьючерс — внутренний китайский карбидный ПВХ в юанях, а цель — импортный CFR в долларах.
Полезность проверяется бэктестом (модель futures_drift и как член ансамбля), а не верой.
"""
from __future__ import annotations

import json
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


def curve_drift_weekly(curve: pd.DataFrame, weeks: pd.DatetimeIndex, h: int = 13, max_weeks: int = 52,
                       max_staleness_days: int = 10) -> pd.Series:
    """Наклон кривой на каждую неделю: ожидаемое лог-изменение за h недель по снимку этой недели.

    Наклон — МНК-регрессия log(цены) по сроку до экспирации по всем контрактам в пределах max_weeks:
    устойчиво к неликвидным ближним месяцам и не требует контракта внутри горизонта.
    Значение на week_start w — по последнему торговому дню не позже w + 6 дней, так же, как остальные
    дневные ряды попадают в недельную панель (неделя origin известна целиком).
    """
    dates = np.sort(curve["date"].unique())
    by_date = {d: g for d, g in curve.groupby("date")}
    vals = {}
    for w in weeks:
        cutoff = w + pd.Timedelta(days=6)
        i = np.searchsorted(dates, np.datetime64(cutoff), side="right") - 1
        if i < 0 or (cutoff - pd.Timestamp(dates[i])).days > max_staleness_days:
            vals[w] = np.nan
            continue
        snap = by_date[dates[i]]
        t = (snap["maturity"] - pd.Timestamp(dates[i])).dt.days.to_numpy() / 7.0
        ok = (t > 0) & (t <= max_weeks) & (snap["close"].to_numpy() > 0)
        if ok.sum() < 2 or np.ptp(t[ok]) == 0:
            vals[w] = np.nan
            continue
        vals[w] = h * np.polyfit(t[ok], np.log(snap["close"].to_numpy(dtype=float)[ok]), 1)[0]
    return pd.Series(vals, name=f"DCE_V_TS{h}", dtype=float)


def weekly_series(main_path: str | Path | None, curve_path: str | Path | None, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Внешние ряды фьючерсов в недельной сетке панели. Отсутствующие файлы просто пропускаются.

    DCE_V     — закрытие главного контракта V0 в последний торговый день недели;
    DCE_V_OI  — открытый интерес V0 (позиции участников), там же;
    DCE_V_TS13 — наклон кривой на 13 недель (см. curve_drift_weekly), только если есть файл кривой.
    """
    from ..data import week_start

    cols = {}
    if main_path and Path(main_path).exists():
        m = pd.read_csv(main_path, parse_dates=["date"]).dropna(subset=["close"]).sort_values("date")
        g = m.assign(week=week_start(m["date"])).groupby("week")
        cols["DCE_V"] = g["close"].last()
        if "hold" in m.columns:
            cols["DCE_V_OI"] = g["hold"].last()
    if curve_path and Path(curve_path).exists():
        cols["DCE_V_TS13"] = curve_drift_weekly(load_curve(str(curve_path)), weeks)
    if not cols:
        return pd.DataFrame(index=weeks)
    return pd.DataFrame(cols).reindex(weeks)


def fetch_pvc_main_sina(out_path: str | Path, symbol: str = "V0") -> pd.DataFrame:
    """Главный (непрерывный) контракт V0 с Sina: date, close, volume, hold.

    Это склейка текущих главных контрактов без поправки на роллы: в недели смены контракта
    доходность содержит спред между контрактами. Для доходностей за 1–4 недели это терпимо.
    """
    import akshare as ak

    df = ak.futures_main_sina(symbol=symbol)
    out = pd.DataFrame({"date": pd.to_datetime(df["日期"]), "close": pd.to_numeric(df["收盘价"], errors="coerce"),
                        "volume": pd.to_numeric(df["成交量"], errors="coerce"),
                        "hold": pd.to_numeric(df["持仓量"], errors="coerce")}).dropna(subset=["close"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.sort_values("date").to_csv(out_path, index=False)
    return out


def fetch_pvc_curve_dce(first_year: int, last_year: int, out_path: str | Path, pause: float = 0.5) -> pd.DataFrame:
    """Кривая с сайта DCE через akshare (по дням, все контракты V). История с 2009 года — Sina её не отдаёт.

    Медленно (запрос на каждый торговый день), поэтому качаем помесячно и дописываем в файл:
    при обрыве повторный запуск продолжит с последнего скачанного месяца.
    """
    import akshare as ak

    out_path = Path(out_path)
    done = pd.read_csv(out_path, parse_dates=["date"]) if out_path.exists() else pd.DataFrame(columns=["date", "contract", "close"])
    start = (done["date"].max() + pd.Timedelta(days=1)) if len(done) else pd.Timestamp(first_year, 1, 1)
    end = min(pd.Timestamp(last_year, 12, 31), pd.Timestamp.today().normalize())
    if len(done):
        print(f"  уже скачано по {done['date'].max().date()} ({len(done)} строк) — продолжаю с {start.date()}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for m0 in pd.date_range(start.to_period("M").to_timestamp(), end, freq="MS"):
        m1 = min(m0 + pd.offsets.MonthEnd(0), end)
        s = max(m0, start)
        try:
            df = ak.get_futures_daily(start_date=s.strftime("%Y%m%d"), end_date=m1.strftime("%Y%m%d"), market="DCE")
        except Exception as e:
            # сайт DCE закрыт антибот-защитой: на запрос скрипта отдаёт HTML-заглушку (HTTP 412) вместо JSON
            hint = ("сайт DCE вернул не JSON — похоже на антибот-защиту, используйте --source sina"
                    if isinstance(e, json.JSONDecodeError) else "запустите ещё раз, продолжит с этого месяца")
            print(f"  DCE {m0:%Y-%m}: ошибка {type(e).__name__}: {e} — {hint}", flush=True)
            break
        if df is not None and not df.empty:
            v = df[df["variety"].astype(str).str.upper() == "V"]
            chunk = pd.DataFrame({"date": pd.to_datetime(v["date"].astype(str)), "contract": v["symbol"].astype(str).str.upper(),
                                  "close": pd.to_numeric(v["close"], errors="coerce")}).dropna(subset=["close"])
            chunk.to_csv(out_path, mode="a", header=not out_path.exists() or out_path.stat().st_size == 0, index=False)
            print(f"  DCE {m0:%Y-%m}: {len(chunk)} строк, контрактов {chunk['contract'].nunique()}  "
                  f"({time.time() - t0:.0f} c)", flush=True)
        else:
            print(f"  DCE {m0:%Y-%m}: пустой ответ", flush=True)
        time.sleep(pause)
    load_curve.cache_clear()
    return pd.read_csv(out_path, parse_dates=["date"]) if out_path.exists() else done


def _sina_contract(ak, symbol: str) -> pd.DataFrame | None:
    """Дневные котировки одного контракта; None — у Sina его нет (раньше V1903 или ещё не торгуется)."""
    try:
        df = ak.futures_zh_daily_sina(symbol=symbol)
    except ValueError as e:
        if "Length mismatch" in str(e):  # так akshare падает на пустом ответе — повторять запрос бессмысленно
            return None
        raise
    return df if df is not None and not df.empty else None


def fetch_pvc_futures_sina(first_year: int, last_year: int, out_path: str | Path, retries: int = 3,
                           pause: float = 1.0) -> pd.DataFrame:
    """Скачивает дневные котировки всех контрактов V{yy}{mm} за годы поставки [first_year, last_year].

    У Sina есть контракты с V1903 (торги с 2018 года). Пишет в консоль строку на каждый контракт.
    """
    import akshare as ak

    symbols = [f"V{y % 100:02d}{m:02d}" for y in range(first_year, last_year + 1) for m in range(1, 13)]
    print(f"Sina: {len(symbols)} контрактов {symbols[0]}–{symbols[-1]}, пауза {pause:g} c между запросами", flush=True)
    frames, empty, failed = [], [], []
    t0 = time.time()
    for i, sym in enumerate(symbols, 1):
        tag = f"  [{i}/{len(symbols)}] {sym}"
        for attempt in range(1, retries + 1):
            try:
                df = _sina_contract(ak, sym)
                break
            except Exception as e:
                print(f"{tag}: ошибка {type(e).__name__}: {e} (попытка {attempt}/{retries})", flush=True)
                time.sleep(pause * attempt)
        else:
            failed.append(sym)
            continue
        if df is None:
            empty.append(sym)
            print(f"{tag}: нет данных", flush=True)
        else:
            frames.append(pd.DataFrame({"date": pd.to_datetime(df["date"]), "contract": sym,
                                        "close": pd.to_numeric(df["close"], errors="coerce")}))
            d = frames[-1]["date"]
            print(f"{tag}: {len(d)} дней, {d.min().date()} – {d.max().date()}  ({time.time() - t0:.0f} c)", flush=True)
        time.sleep(pause)
    print(f"Sina: с данными {len(frames)}, пустых {len(empty)}, с ошибкой {len(failed)} — за {time.time() - t0:.0f} c",
          flush=True)
    if failed:
        warnings.warn(f"Не скачались контракты: {', '.join(failed)} — запустите ещё раз позже")
    if not frames:
        raise RuntimeError("Ничего не скачалось")
    out = pd.concat(frames, ignore_index=True).sort_values(["date", "contract"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out
