"""Загрузчики внешних рядов: биржевые котировки Китая, спот, позиции крупных брокеров, валюты, PPI.

Правило: всё режется по дате отсечки (external.cutoff в config.yaml) сразу при скачивании —
в файлах на диске нет ни одного значения из проверочного периода. Месячная статистика
дополнительно сдвигается на срок публикации (значение за июль выходит в августе).

Формат всех файлов одинаковый — «длинный»: date, series, value. Даты — день, когда значение
стало известно (для дневных котировок — сам торговый день).
"""
from __future__ import annotations

import io
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Основные непрерывные контракты Sina: ПВХ и то, что связано с ним по сырью и спросу.
FUTURES_MAIN = {
    "V0": "ПВХ (DCE)",
    "SH0": "каустическая сода (ZCE, с 2023-09)",
    "L0": "полиэтилен LLDPE (DCE)",
    "PP0": "полипропилен (DCE)",
    "MA0": "метанол (ZCE) — угольная химия",
    "J0": "кокс (DCE)",
    "JM0": "коксующийся уголь (DCE)",
    "FG0": "стекло (ZCE) — стройка",
    "SA0": "кальцинированная сода (ZCE) — стройка",
    "RB0": "арматура (SHFE) — стройка",
}
# Спот 100ppi (тот же источник, что у akshare.futures_spot_price): цена спота и базис к фьючерсу.
SPOT_SYMBOLS = ["V", "SH", "L", "PP", "MA", "FG", "SA"]


def cut(df: pd.DataFrame, cutoff, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    return df[df[date_col] <= pd.Timestamp(cutoff)].reset_index(drop=True)


def _retry(fn, retries: int = 3, pause: float = 2.0):
    for attempt in range(retries):
        try:
            return fn()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(pause * (attempt + 1))


def _save(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def fetch_futures_main(cutoff, out: Path, symbols=tuple(FUTURES_MAIN)) -> pd.DataFrame:
    """Дневные close / объём / открытый интерес непрерывных контрактов → date, series, value."""
    import akshare as ak

    frames = []
    for sym in symbols:
        try:
            df = _retry(lambda: ak.futures_main_sina(symbol=sym))
        except Exception as e:
            warnings.warn(f"{sym}: {e}")
            continue
        df = df.rename(columns={"日期": "date", "收盘价": "close", "成交量": "volume", "持仓量": "oi"})
        df = cut(df, cutoff)
        for col in ("close", "volume", "oi"):
            frames.append(pd.DataFrame({"date": df["date"], "series": f"fut_{sym}_{col}",
                                        "value": pd.to_numeric(df[col], errors="coerce")}))
        time.sleep(0.5)
    return _save(pd.concat(frames, ignore_index=True), out)


def _fridays(start, cutoff) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(cutoff), freq="W-FRI")


def fetch_spot_100ppi(cutoff, out: Path, start="2015-01-02", symbols=SPOT_SYMBOLS) -> pd.DataFrame:
    """Спот и базис по пятницам (если пятница — выходной, берём ближайший торговый день до неё)."""
    import akshare as ak

    rows = []
    for fri in _fridays(start, cutoff):
        for back in range(4):
            day = fri - pd.Timedelta(days=back)
            try:
                df = _retry(lambda: ak.futures_spot_price(date=day.strftime("%Y%m%d"), vars_list=list(symbols)))
            except Exception:
                df = None
            if df is not None and not df.empty:
                df = df.assign(date=day)
                rows.append(df)
                break
        time.sleep(0.3)
    raw = pd.concat(rows, ignore_index=True)
    raw = cut(raw, cutoff)
    long = []
    for col, name in (("spot_price", "spot"), ("dominant_contract_price", "fut_dom"), ("dom_basis_rate", "basis_rate")):
        long.append(pd.DataFrame({"date": raw["date"], "series": "spot_" + raw["symbol"] + "_" + name,
                                  "value": pd.to_numeric(raw[col], errors="coerce")}))
    # доминирующий контракт нужен загрузчику позиций
    raw[["date", "symbol", "dominant_contract"]].to_csv(out.with_name("dominant_contracts.csv"), index=False)
    return _save(pd.concat(long, ignore_index=True), out)


def fetch_positions_sina(cutoff, out: Path, dominant_csv: Path, symbol: str = "V", start="2021-01-01") -> pd.DataFrame:
    """Топ-20 брокеров по длинным и коротким позициям в доминирующем контракте, по пятницам.

    Признаки: чистая позиция топ-20 (long − short) и её доля в сумме — «куда ставят крупные игроки».
    """
    import akshare as ak

    dom = pd.read_csv(dominant_csv, parse_dates=["date"])
    dom = dom[(dom["symbol"] == symbol) & (dom["date"] >= pd.Timestamp(start))]
    dom = cut(dom, cutoff)
    rows = []
    for day, contract in zip(dom["date"], dom["dominant_contract"]):
        rec = {"date": day}
        for kind, col in (("多单持仓", "long"), ("空单持仓", "short")):
            try:
                df = _retry(lambda: ak.futures_hold_pos_sina(symbol=kind, contract=contract.upper(),
                                                            date=day.strftime("%Y%m%d")))
                rec[col] = float(pd.to_numeric(df[kind], errors="coerce").sum()) if len(df) else np.nan
                rec[col + "_chg"] = float(pd.to_numeric(df["比上交易增减"], errors="coerce").sum()) if len(df) else np.nan
            except Exception:
                rec[col] = rec[col + "_chg"] = np.nan
            time.sleep(0.3)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["net"] = df["long"] - df["short"]
    df["net_share"] = df["net"] / (df["long"] + df["short"])
    long = df.melt(id_vars="date", value_vars=["long", "short", "net", "net_share", "long_chg", "short_chg"],
                   var_name="series", value_name="value")
    long["series"] = f"pos_{symbol}_top20_" + long["series"]
    return _save(cut(long, cutoff), out)


def _fred(series_id: str) -> pd.DataFrame:
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


def _cbr(code: str, start, end) -> pd.DataFrame:
    url = ("https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1={}&date_req2={}&VAL_NM_RQ={}"
           .format(pd.Timestamp(start).strftime("%d/%m/%Y"), pd.Timestamp(end).strftime("%d/%m/%Y"), code))
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    df = pd.read_xml(io.BytesIO(r.content), xpath=".//Record")
    rate = pd.to_numeric(df["VunitRate"].astype(str).str.replace(",", "."), errors="coerce")
    return pd.DataFrame({"date": pd.to_datetime(df["Date"], format="%d.%m.%Y"), "value": rate})


# Месячные ряды FRED: значение за месяц M становится известно примерно в середине M+1.
FRED_MONTHLY = {
    "WPU0662": "PPI США: пластмассовые смолы",
    "PCU325211325211": "PPI США: производство пластмасс и смол",
}
FRED_DAILY = {"DEXCHUS": "юаней за доллар"}
MONTHLY_RELEASE_LAG = pd.DateOffset(months=1, days=15)


def fetch_macro(cutoff, out: Path, start="2010-01-01") -> pd.DataFrame:
    frames = []
    for sid in FRED_DAILY:
        df = _fred(sid)
        frames.append(cut(df.assign(series=f"fx_{sid}"), cutoff))
    for sid in FRED_MONTHLY:
        df = _fred(sid)
        df["date"] = pd.to_datetime(df["date"]) + MONTHLY_RELEASE_LAG   # дата публикации, а не отчётный месяц
        frames.append(cut(df.assign(series=f"ppi_{sid}"), cutoff))
    # ЦБ РФ: рублей за доллар и за тенге → тенге за доллар
    usd = _cbr("R01235", start, cutoff).set_index("date")["value"]
    kzt = _cbr("R01335", start, cutoff).set_index("date")["value"]
    frames.append(usd.rename("value").reset_index().assign(series="fx_USDRUB"))
    frames.append((usd / kzt).dropna().rename("value").reset_index().assign(series="fx_USDKZT"))
    out_df = pd.concat(frames, ignore_index=True)[["date", "series", "value"]]
    return _save(cut(out_df, cutoff), out)


def load_external(paths, cutoff=None) -> pd.DataFrame:
    """Все внешние файлы в один длинный DataFrame (date, series, value)."""
    frames = [pd.read_csv(p, parse_dates=["date"]) for p in paths if Path(p).exists()]
    if not frames:
        return pd.DataFrame(columns=["date", "series", "value"])
    df = pd.concat(frames, ignore_index=True)
    if cutoff is not None:
        df = cut(df, cutoff)
    return df


def external_weekly(ext: pd.DataFrame, weeks: pd.DatetimeIndex, agg: str = "last") -> pd.DataFrame:
    """Недельная сетка как у панели (понедельник недели) — значение, известное к концу недели."""
    from ..data import week_start

    if ext.empty:
        return pd.DataFrame(index=weeks)
    df = ext.assign(week=week_start(ext["date"])).sort_values("date")
    is_news = df["series"].str.startswith(("news_", "wx_"))  # дневные новости и погода — среднее за неделю
    parts = [df[~is_news].groupby(["week", "series"])["value"].agg(agg).unstack("series")]
    if is_news.any():
        parts.append(df[is_news].groupby(["week", "series"])["value"].mean().unstack("series"))
    return pd.concat(parts, axis=1).reindex(weeks)


# Новостные ниши (GDELT DOC 2.0): объём упоминаний (доля от всех статей) и средний тон по дням.
# Тон GDELT считается словарём в момент публикации — никакая модель «из будущего» его не оценивает.
NEWS_NICHES = {
    "pvc": '("polyvinyl chloride" OR "PVC resin" OR "PVC prices")',
    "china_property": '("China property" OR "China real estate" OR "Evergrande" OR "Country Garden")',
    "chlor_alkali": '("caustic soda" OR "chlor-alkali" OR "calcium carbide")',
    "oil": '("Brent crude" OR "OPEC")',
    "kz_china_rail": '("Khorgos" OR "Dostyk" OR "Alashankou")',
    "china_power": '("power rationing" OR "energy consumption controls" OR "power cuts China")',
    "antidumping_pvc": "PVC anti-dumping",
}


def _gdelt(query: str, mode: str, start, end, retries: int = 6, pause: float = 60.0) -> pd.DataFrame:
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {"query": query, "mode": mode, "format": "csv", "timelinesmooth": 0,
              "startdatetime": pd.Timestamp(start).strftime("%Y%m%d000000"),
              "enddatetime": pd.Timestamp(end).strftime("%Y%m%d235959")}   # дата публикации — не позже отсечки
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=120)
        text = r.text.lstrip("\ufeff")            # GDELT отдаёт CSV с BOM
        if r.status_code == 200 and text.startswith("Date"):
            return pd.read_csv(io.StringIO(text))
        time.sleep(pause * (attempt + 1))          # GDELT жёстко ограничивает частоту запросов
    raise RuntimeError(f"GDELT не ответил: {r.status_code} {r.text[:120]}")


def fetch_news_gdelt(cutoff, out: Path, start="2017-01-01", niches=NEWS_NICHES, pause: float = 60.0) -> pd.DataFrame:
    """Инкрементально: уже скачанные ряды не перезапрашиваем, файл сохраняется после каждой ниши."""
    have = pd.read_csv(out, parse_dates=["date"]) if Path(out).exists() else pd.DataFrame(columns=["date", "series", "value"])
    for key, q in niches.items():
        for mode, suffix in (("timelinevolraw", "vol"), ("timelinetone", "tone")):
            name = f"news_{key}_{suffix}"
            if name in set(have["series"]):
                continue
            try:
                df = _gdelt(q, mode, start, cutoff, pause=pause)
            except Exception as e:
                warnings.warn(f"новости {name}: {e}")
                continue
            if suffix == "vol":
                v = df.pivot_table(index="Date", columns="Series", values="Value", aggfunc="sum")
                share = v["Article Count"] / v["Total Monitored Articles"].replace(0, np.nan) * 1e6
                part = pd.DataFrame({"date": pd.to_datetime(share.index), "series": name, "value": share.to_numpy()})
            else:
                part = pd.DataFrame({"date": pd.to_datetime(df["Date"]), "series": name, "value": df["Value"]})
            have = cut(pd.concat([have, part], ignore_index=True), cutoff)
            _save(have, out)
            time.sleep(pause)
    return have


# Дополнительные ряды для лаборатории идей (src/pvh/idea_lab.py): мировая экономика, «плацебо», погода.
FUTURES_EXTRA = {"CU0": "медь (SHFE)", "AU0": "золото (SHFE)", "SC0": "нефть (INE, юани)"}


def fetch_extra(cutoff, out: Path, start="2015-01-01") -> pd.DataFrame:
    import akshare as ak

    frames = []
    for sym in FUTURES_EXTRA:
        try:
            df = _retry(lambda: ak.futures_main_sina(symbol=sym)).rename(columns={"日期": "date", "收盘价": "close"})
            frames.append(pd.DataFrame({"date": df["date"], "series": f"fut_{sym}_close",
                                        "value": pd.to_numeric(df["close"], errors="coerce")}))
        except Exception as e:
            warnings.warn(f"{sym}: {e}")
        time.sleep(0.5)
    try:   # биткоин — плацебо: к ПВХ отношения не имеет
        frames.append(_fred("CBBTCUSD").assign(series="fx_BTC"))
    except Exception as e:
        warnings.warn(f"BTC: {e}")
    try:   # средняя дневная температура в Алматы (стройсезон в Казахстане)
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=43.25&longitude=76.95"
               f"&start_date={pd.Timestamp(start).date()}&end_date={pd.Timestamp(cutoff).date()}"
               "&daily=temperature_2m_mean&timezone=UTC")
        js = requests.get(url, timeout=120).json()["daily"]
        frames.append(pd.DataFrame({"date": js["time"], "series": "wx_almaty_temp", "value": js["temperature_2m_mean"]}))
    except Exception as e:
        warnings.warn(f"погода: {e}")
    df = pd.concat(frames, ignore_index=True)
    return _save(cut(df, cutoff), out)


def fetch_freight(cutoff, out: Path) -> pd.DataFrame:
    """Фрахт: Baltic Dry Index (сухие грузы, дневной) и Drewry WCI (контейнеры, еженедельный, публикуется по четвергам)."""
    import akshare as ak

    frames = []
    bdi = _retry(lambda: ak.macro_shipping_bdi())
    frames.append(pd.DataFrame({"date": pd.to_datetime(bdi["日期"]), "series": "frt_BDI",
                                "value": pd.to_numeric(bdi["最新值"], errors="coerce")}))
    wci = _retry(lambda: ak.drewry_wci_index())
    frames.append(pd.DataFrame({"date": pd.to_datetime(wci["date"]), "series": "frt_WCI",
                                "value": pd.to_numeric(wci["wci"], errors="coerce")}))
    return _save(cut(pd.concat(frames, ignore_index=True), cutoff), out)


def _parse_steo(path) -> pd.DataFrame | None:
    """Brent из таблицы 2 выпуска STEO: месяц выпуска + прогноз по месяцам.

    Дата доступности — 14-е число месяца выпуска: EIA публикует STEO между 6-м и 12-м числом
    (в файле стоит дата завершения расчёта, а не публикации), поэтому берём заведомо поздний день.
    """
    dates = pd.read_excel(path, sheet_name="Dates", header=None, engine="openpyxl")
    month = pd.to_datetime(str(dates.iloc[0, 3]).strip(), format="%B %Y", errors="coerce")
    if pd.isna(month):
        return None
    pub = month + pd.Timedelta(days=13)
    raw = pd.read_excel(path, sheet_name="2tab", header=None, engine="openpyxl")
    years = raw.iloc[2, 2:].ffill()
    months = raw.iloc[3, 2:]
    row = raw[raw.iloc[:, 0].astype(str).str.strip() == "BREPUUS"]
    if row.empty:
        return None
    vals = pd.to_numeric(row.iloc[0, 2:], errors="coerce")
    idx = pd.to_datetime([f"{int(float(y))}-{mo}-01" for y, mo in zip(years, months)], format="%Y-%b-%d", errors="coerce")
    return pd.DataFrame({"pub_date": pub, "month": idx, "brent": vals.to_numpy()}).dropna()


def fetch_steo(cutoff, out: Path, start="2016-01-01") -> pd.DataFrame:
    """Архив EIA STEO: прогноз Brent каждого выпуска (экспертный прогноз, известный на дату публикации).
    Файл в формате date, series, value: на дату публикации — ожидаемое лог-изменение Brent через 1, 3 и 6 месяцев
    относительно месяца публикации (по этому же выпуску)."""
    import tempfile

    frames = []
    for m in pd.date_range(start, cutoff, freq="MS"):
        url = f"https://www.eia.gov/outlooks/steo/archives/{m.strftime('%b').lower()}{m.strftime('%y')}_base.xlsx"
        try:
            r = requests.get(url, timeout=60)
            if r.status_code != 200:
                continue
            with tempfile.NamedTemporaryFile(suffix=".xlsx") as f:
                f.write(r.content)
                f.flush()
                s = _parse_steo(f.name)
        except Exception as e:
            warnings.warn(f"STEO {m:%Y-%m}: {e}")
            continue
        if s is None or s["pub_date"].iloc[0] > pd.Timestamp(cutoff):
            continue
        pub = s["pub_date"].iloc[0]
        b = s.set_index("month")["brent"]
        base = b.get(pd.Timestamp(m))
        for k in (1, 3, 6):
            fut = b.get(pd.Timestamp(m) + pd.DateOffset(months=k))
            if base and fut:
                frames.append({"date": pub, "series": f"steo_brent_chg{k}m", "value": float(np.log(fut / base))})
        if base:
            frames.append({"date": pub, "series": "steo_brent_now", "value": float(base)})
        time.sleep(0.3)
    return _save(cut(pd.DataFrame(frames), cutoff), out)


WEATHER_POINTS = {"almaty": (43.25, 76.95), "alashankou": (45.17, 82.55), "urumqi": (43.83, 87.62)}


def fetch_weather(cutoff, out: Path, start="2014-01-01") -> pd.DataFrame:
    """Погода (Open-Meteo, архив наблюдений): средняя температура и осадки по дням."""
    frames = []
    for name, (lat, lon) in WEATHER_POINTS.items():
        url = ("https://archive-api.open-meteo.com/v1/archive?"
               f"latitude={lat}&longitude={lon}&start_date={pd.Timestamp(start).date()}&end_date={pd.Timestamp(cutoff).date()}"
               "&daily=temperature_2m_mean,precipitation_sum&timezone=UTC")
        js = _retry(lambda: requests.get(url, timeout=120).json(), retries=4, pause=20)["daily"]
        frames.append(pd.DataFrame({"date": js["time"], "series": f"wx_{name}_temp", "value": js["temperature_2m_mean"]}))
        frames.append(pd.DataFrame({"date": js["time"], "series": f"wx_{name}_precip", "value": js["precipitation_sum"]}))
        time.sleep(5)
    return _save(cut(pd.concat(frames, ignore_index=True), cutoff), out)


# Мировой фон (FRED): рыночные ряды доступны в тот же день; расчётные индексы ФРС — со сдвигом на неделю.
FRED_WORLD = {"VIXCLS": 0, "DGS10": 0, "T10Y2Y": 0, "DHHNGSP": 0, "DTWEXBGS": 7}
ONI_SEASONS = {"DJF": 2, "JFM": 3, "FMA": 4, "MAM": 5, "AMJ": 6, "MJJ": 7, "JJA": 8, "JAS": 9, "ASO": 10, "SON": 11,
               "OND": 12, "NDJ": 1}


def fetch_world(cutoff, out: Path, start="2010-01-01") -> pd.DataFrame:
    """VIX, доходности США, газ Henry Hub, индекс доллара (FRED) и Эль-Ниньо (ONI, NOAA CPC).
    ONI — скользящее среднее за 3 месяца: значение сезона известно после его последнего месяца, берём +1 мес. 10 дн."""
    frames = []
    for sid, lag in FRED_WORLD.items():
        df = _retry(lambda: _fred(sid), retries=3, pause=10)
        df["date"] = pd.to_datetime(df["date"]) + pd.Timedelta(days=lag)
        frames.append(df[df["date"] >= start].assign(series=f"w_{sid}"))
    txt = _retry(lambda: requests.get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt", timeout=60).text,
                 retries=3, pause=10)
    rows = []
    for line in txt.splitlines()[1:]:
        p = line.split()
        if len(p) >= 4 and p[0] in ONI_SEASONS:
            yr, last_m = int(p[1]), ONI_SEASONS[p[0]]
            if p[0] == "NDJ":
                yr += 1
            rows.append({"date": pd.Timestamp(yr, last_m, 1) + pd.DateOffset(months=1, days=10),
                         "series": "w_ONI", "value": float(p[3])})
    frames.append(pd.DataFrame(rows))
    return _save(cut(pd.concat(frames, ignore_index=True)[["date", "series", "value"]], cutoff), out)
