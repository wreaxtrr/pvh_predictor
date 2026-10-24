"""Макроэкономика, валюты и сырьё: загрузка и недельная сетка с учётом даты публикации.

Все ряды лежат в одном длинном файле (`models.external` в config.yaml): series, date, available, value.
- date      — дата наблюдения: торговый день для цен и курсов, день публикации для макро jin10,
              последний день месяца для помесячных рядов без даты публикации;
- available — когда значение стало известно рынку. Цены и курсы — в тот же день; макро jin10 — в день
              публикации (источник датирует релизы ими); помесячные ряды без даты публикации —
              конец месяца + lag_days (консервативно, позже реального релиза).
В недельной панели значение недели w — последнее, у которого available ≤ w + 6 дней (неделя отсечки
известна целиком, как и для рядов оргов). Колонки панели — X_<имя>.

Скачать: `python run.py fetch-external` (нужен akshare; ЦБ РФ — обычный HTTP-запрос).
FRED (fred.stlouisfed.org) с российских IP не отвечает (соединение висит до таймаута), поэтому курсы берём
кроссами через рубль по ЦБ РФ, а Brent и газ — зарубежными фьючерсами с Sina.
"""
from __future__ import annotations

import re
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}
USD_CODE = "R01235"   # доллар в справочнике ЦБ РФ


@dataclass(frozen=True)
class Spec:
    name: str            # колонка панели X_<name>
    source: str          # cbr | sina | sina_foreign | jin10 | eastmoney | eastmoney_d | nbs | ppi
    key: str             # id ряда в источнике
    kind: str            # price — в моделях как лог-доходности; macro — как уровень
    desc: str
    lag_days: int = 0    # только для помесячных рядов без даты публикации
    transform: str = ""  # nbs: cum_yoy — накопленное с начала года → помесячный рост, % г/г; "" — как есть


SPECS = [
    # валюты (официальные курсы ЦБ РФ, кроссы через рубль): цель в долларах, DCE в юанях;
    # покупатели на Достыке — Казахстан и Россия; Индия — крупный импортёр ПВХ; EUR/USD — сила доллара
    Spec("USDCNY", "cbr", "R01375", "price", "юаней за доллар"),
    Spec("USDINR", "cbr", "R01270", "price", "рупий за доллар"),
    Spec("EURUSD", "cbr", "R01239", "price", "долларов за евро"),
    Spec("USDRUB", "cbr", "R01235", "price", "рублей за доллар"),
    Spec("USDKZT", "cbr", "R01335", "price", "тенге за доллар"),
    # энергия: зарубежные фьючерсы, ближний контракт (Sina)
    Spec("BRENT", "sina_foreign", "OIL", "price", "нефть Brent, ICE, $/барр."),
    Spec("GAS_NG", "sina_foreign", "NG", "price", "газ Henry Hub, NYMEX, $/MMBtu"),
    # китайские фьючерсы, главный контракт: себестоимость карбидного ПВХ, химия, спрос стройки
    Spec("FUT_J", "sina", "J0", "price", "кокс, DCE"),
    Spec("FUT_JM", "sina", "JM0", "price", "коксующийся уголь, DCE"),
    Spec("FUT_SF", "sina", "SF0", "price", "ферросилиций, ZCE (электроёмкое, те же регионы, что карбид)"),
    Spec("FUT_MA", "sina", "MA0", "price", "метанол, ZCE (в Китае в основном из угля)"),
    Spec("FUT_SH", "sina", "SH0", "price", "каустическая сода, ZCE (сопродукт ПВХ, с 09.2023)"),
    Spec("FUT_PP", "sina", "PP0", "price", "полипропилен, DCE"),
    Spec("FUT_L", "sina", "L0", "price", "полиэтилен LLDPE, DCE"),
    Spec("FUT_EG", "sina", "EG0", "price", "этиленгликоль, DCE (этиленовая цепочка)"),
    Spec("FUT_RB", "sina", "RB0", "price", "арматура, SHFE (стройка)"),
    Spec("FUT_FG", "sina", "FG0", "price", "стекло, ZCE (стройка, сдача жилья)"),
    # макро Китая: jin10 датирует релизы днём публикации; *_CONS — консенсус-прогноз перед релизом
    Spec("PMI_NBS", "jin10", "macro_china_pmi_yearly", "macro", "PMI обрабатывающей промышленности, NBS"),
    Spec("PMI_CX", "jin10", "macro_china_cx_pmi_yearly", "macro", "PMI обрабатывающей промышленности, Caixin"),
    Spec("PPI_YOY", "jin10", "macro_china_ppi_yearly", "macro", "цены производителей, % г/г"),
    Spec("M2_YOY", "jin10", "macro_china_m2_yearly", "macro", "денежная масса M2, % г/г"),
    Spec("EXP_YOY", "jin10", "macro_china_exports_yoy", "macro", "экспорт в долларах, % г/г"),
    Spec("IP_YOY", "jin10", "macro_china_industrial_production_yoy", "macro", "промышленное производство, % г/г"),
    Spec("RE_CLIMATE", "eastmoney", "macro_china_real_estate", "macro",
         "индекс деловой активности в недвижимости (国房景气指数), NBS", lag_days=25),
    # стройка Китая — главный потребитель ПВХ (трубы, профиль, пол). Eastmoney: индекс цен стройматериалов, ежедневно
    Spec("BUILD_MAT", "eastmoney_d", "macro_china_construction_index", "price", "индекс стройматериалов (建材指数), Eastmoney"),
    # NBS (data.stats.gov.cn), помесячно: ключ «путь в каталоге|regex строки». Даты публикации нет — NBS выпускает
    # месяц около 15–17 числа следующего, январь отдельно не публикует (вместе с февралём в марте): берём +20 дней
    Spec("RE_STARTS", "nbs", "房地产 > 房地产施工、竣工面积|新开工.*累计值", "macro",
         "новое строительство (площадь), % г/г за месяц", lag_days=20, transform="cum_yoy"),
    Spec("RE_COMPLETED", "nbs", "房地产 > 房地产施工、竣工面积|竣工面积_累计值", "macro",
         "ввод жилья и коммерческой недвижимости (площадь), % г/г за месяц", lag_days=20, transform="cum_yoy"),
    Spec("RE_SALES", "nbs", "房地产 > 新建商品房销售面积|销售面积_累计值", "macro",
         "продажи новостроек (площадь), % г/г за месяц", lag_days=20, transform="cum_yoy"),
    Spec("RE_INVEST", "nbs", "房地产 > 房地产开发投资情况|^房地产投资__?累计值", "macro",
         "инвестиции в девелопмент, % г/г за месяц", lag_days=20, transform="cum_yoy"),
    Spec("CEMENT", "nbs", "工业 > 工业主要产品产量 > 水泥|_同比增长", "macro", "выпуск цемента, % г/г", lag_days=20),
    Spec("GLASS_OUT", "nbs", "工业 > 工业主要产品产量 > 平板玻璃|_同比增长", "macro", "выпуск плоского стекла, % г/г",
         lag_days=20),
    Spec("REBAR_OUT", "nbs", "工业 > 工业主要产品产量 > 钢筋|_同比增长", "macro", "выпуск арматуры, % г/г", lag_days=20),
    Spec("PLASTIC_OUT", "nbs", "工业 > 工业主要产品产量 > 塑料制品|_同比增长", "macro",
         "выпуск пластмассовых изделий (трубы, профиль, плёнка), % г/г", lag_days=20),
    # спот 100ppi (生意社) и базис к главному контракту, юани; запрос на каждую неделю — последний торговый день ≤ пятницы
    Spec("PVC_SPOT", "ppi", "V|spot_price", "price", "ПВХ, спот Китай (100ppi), юань/т"),
    Spec("PVC_BASIS", "ppi", "V|dom_basis_rate", "macro", "базис ПВХ: спот / главный контракт DCE − 1"),
    Spec("SH_SPOT", "ppi", "SH|spot_price", "price", "каустическая сода, спот (100ppi)"),
    Spec("SH_BASIS", "ppi", "SH|dom_basis_rate", "macro", "базис каустической соды к главному контракту ZCE"),
    Spec("J_SPOT", "ppi", "J|spot_price", "price", "кокс, спот (100ppi)"),
    Spec("CAUSTIC_OUT", "nbs", "工业 > 工业主要产品产量 > 烧碱（折100％）|_同比增长", "macro",
         "выпуск каустической соды (хлор-щелочное производство — сопродукт ПВХ), % г/г", lag_days=20),
]
GROUPS = sorted({s.source for s in SPECS})
STALE_DAYS = {"price": 14, "macro": 75}   # значение старше — не используем (ряд оборвался)


# ---------- загрузка ----------

@lru_cache(maxsize=16)
def _cbr_one(code: str, start: str) -> pd.Series:
    """Официальный курс ЦБ РФ: рублей за 1 единицу валюты (номинал бывает 10 и 100 — делим на него)."""
    import requests

    end = pd.Timestamp.today()
    params = {"date_req1": pd.Timestamp(start).strftime("%d/%m/%Y"), "date_req2": end.strftime("%d/%m/%Y"),
              "VAL_NM_RQ": code}
    r = requests.get("https://www.cbr.ru/scripts/XML_dynamic.asp", params=params, headers=UA, timeout=30)
    r.raise_for_status()
    rows = {}
    for rec in ET.fromstring(r.content).iter("Record"):
        nominal = float(rec.findtext("Nominal").replace(",", "."))
        rows[pd.to_datetime(rec.get("Date"), format="%d.%m.%Y")] = float(rec.findtext("Value").replace(",", ".")) / nominal
    return pd.Series(rows).sort_index()


def _cbr(spec: Spec, start: str) -> pd.DataFrame:
    """Кросс-курс к доллару через рубль: единиц валюты за доллар (для EURUSD — долларов за евро)."""
    s = _cbr_one(spec.key, start)
    if spec.key != USD_CODE:
        usd = _cbr_one(USD_CODE, start)
        s = (s / usd if spec.name == "EURUSD" else usd / s).dropna()
    return pd.DataFrame({"date": s.index, "value": s.to_numpy(), "available": s.index})


def _sina(spec: Spec, start: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.futures_main_sina(symbol=spec.key)
    out = pd.DataFrame({"date": pd.to_datetime(df["日期"]), "value": pd.to_numeric(df["收盘价"], errors="coerce")})
    return out[out["date"] >= start].assign(available=lambda d: d["date"])


def _sina_foreign(spec: Spec, start: str) -> pd.DataFrame:
    import akshare as ak

    df = ak.futures_foreign_hist(symbol=spec.key)
    out = pd.DataFrame({"date": pd.to_datetime(df["date"]), "value": pd.to_numeric(df["close"], errors="coerce")})
    return out[out["date"] >= start].assign(available=lambda d: d["date"])


def _jin10(spec: Spec, start: str) -> list[tuple[str, pd.DataFrame]]:
    import akshare as ak

    df = getattr(ak, spec.key)()
    d = pd.to_datetime(df["日期"])
    out = []
    for name, col in [(spec.name, "今值"), (spec.name + "_CONS", "预测值")]:
        x = pd.DataFrame({"date": d, "value": pd.to_numeric(df[col], errors="coerce"), "available": d})
        out.append((name, x[(x["date"] >= start)].dropna(subset=["value"])))
    return out


def _eastmoney_daily(spec: Spec, start: str) -> pd.DataFrame:
    import akshare as ak

    df = getattr(ak, spec.key)()
    out = pd.DataFrame({"date": pd.to_datetime(df["日期"]), "value": pd.to_numeric(df["最新值"], errors="coerce")})
    return out[out["date"] >= start].assign(available=lambda d: d["date"])


def nbs_months(table: pd.DataFrame) -> pd.DataFrame:
    """Таблица NBS (строки — показатели, столбцы — «2026年6月») → столбцы-показатели по началу месяца."""
    months = [pd.Timestamp(int(y), int(m), 1) for y, m in (re.fullmatch(r"(\d{4})年(\d{1,2})月", str(c)).groups()
                                                         for c in table.columns)]
    out = table.T.apply(pd.to_numeric, errors="coerce")
    out.index = months
    return out.sort_index()


def cum_to_yoy(cum: pd.Series) -> pd.Series:
    """Накопленное с начала года → рост за месяц, % г/г.

    Первый опубликованный месяц года (обычно февраль: январь NBS отдельно не публикует) — сумма с начала года;
    рост считаем только против того же месяца прошлого года с тем же числом охваченных месяцев.
    """
    cum = cum.dropna().sort_index()
    year = cum.index.year
    first = pd.Series(year, index=cum.index).diff().fillna(1).ne(0).to_numpy()
    single = cum.diff().where(~first, cum)
    covered = pd.Series(np.where(first, cum.index.month, 1), index=cum.index)
    prev = single.reindex(cum.index - pd.DateOffset(years=1)).to_numpy()
    prev_cov = covered.reindex(cum.index - pd.DateOffset(years=1)).to_numpy()
    yoy = 100 * (single.to_numpy() / prev - 1)
    return pd.Series(np.where(prev_cov == covered.to_numpy(), yoy, np.nan), index=cum.index)


@lru_cache(maxsize=16)
def _nbs_table(path: str) -> pd.DataFrame:
    import akshare as ak

    return nbs_months(ak.macro_china_nbs_nation(kind="月度数据", path=path, period="2011-"))


def _nbs(spec: Spec, start: str) -> pd.DataFrame:
    path, pattern = spec.key.split("|", 1)
    table = _nbs_table(path)
    rows = [c for c in table.columns if re.search(pattern, c) and "累计增长" not in c]
    if len(rows) != 1:
        raise ValueError(f"в «{path}» под «{pattern}» строк {len(rows)}: {list(table.columns)}")
    s = table[rows[0]]
    if spec.transform == "cum_yoy":
        s = cum_to_yoy(s)
    s = s.dropna()
    month_end = s.index.to_period("M").to_timestamp(how="end").normalize()
    out = pd.DataFrame({"date": month_end, "value": s.to_numpy()})
    out["available"] = out["date"] + pd.Timedelta(days=spec.lag_days)
    return out[out["date"] >= start]


@lru_cache(maxsize=2)
def _ppi_table(start: str) -> pd.DataFrame:
    """Спот и базис 100ppi по всем товарам на последний торговый день каждой недели (пт, иначе чт, ср)."""
    import akshare as ak

    rows = []
    fridays = pd.date_range(pd.Timestamp(start), pd.Timestamp.today().normalize(), freq="W-FRI")
    for i, fri in enumerate(fridays, 1):
        for d in (fri, fri - pd.Timedelta(days=1), fri - pd.Timedelta(days=2)):
            try:
                df = ak.futures_spot_price(date=d.strftime("%Y%m%d"))
            except Exception:
                df = None
            if df is not None and len(df):
                rows.append(df.assign(date=d))
                break
            time.sleep(0.3)
        if i % 50 == 0:
            print(f"    100ppi: {i}/{len(fridays)} недель", flush=True)
        time.sleep(0.3)
    return pd.concat(rows, ignore_index=True)


def _ppi(spec: Spec, start: str) -> pd.DataFrame:
    symbol, col = spec.key.split("|")
    t = _ppi_table(max(start, "2018-01-01"))
    t = t[t["symbol"] == symbol]
    v = pd.to_numeric(t[col], errors="coerce")
    if col.endswith("_rate"):
        v = 100 * v
    return pd.DataFrame({"date": pd.to_datetime(t["date"]), "value": v.to_numpy(), "available": pd.to_datetime(t["date"])})


def _eastmoney(spec: Spec, start: str) -> pd.DataFrame:
    import akshare as ak

    df = getattr(ak, spec.key)()
    month_end = pd.to_datetime(df["日期"]).dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    out = pd.DataFrame({"date": month_end, "value": pd.to_numeric(df["最新值"], errors="coerce")})
    out["available"] = out["date"] + pd.Timedelta(days=spec.lag_days)
    return out[out["date"] >= start]


_FETCH = {"cbr": _cbr, "sina": _sina, "sina_foreign": _sina_foreign, "jin10": _jin10, "eastmoney": _eastmoney,
          "eastmoney_d": _eastmoney_daily, "nbs": _nbs, "ppi": _ppi}


def fetch_external(out_path: str | Path, groups=None, start: str = "2010-01-01", pause: float = 1.0) -> pd.DataFrame:
    """Скачивает ряды из SPECS (только указанные группы источников) и обновляет длинный файл.

    Ряды, которые не скачались, остаются в файле как были — можно перезапустить с --only.
    """
    out_path = Path(out_path)
    old = pd.read_csv(out_path, parse_dates=["date", "available"]) if out_path.exists() else None
    specs = [s for s in SPECS if not groups or s.source in groups]
    got, failed = [], []
    t0 = time.time()
    for i, spec in enumerate(specs, 1):
        tag = f"  [{i}/{len(specs)}] {spec.name:11s} {spec.source}:{spec.key}"
        try:
            res = _FETCH[spec.source](spec, start)
        except Exception as e:
            failed.append(spec.name)
            print(f"{tag}: ошибка {type(e).__name__}: {str(e)[:150]}", flush=True)
            continue
        for name, df in (res if isinstance(res, list) else [(spec.name, res)]):
            df = df.dropna(subset=["value"])
            if df.empty:
                print(f"{tag}: {name} — пусто", flush=True)
                continue
            got.append(df.assign(series=name))
            print(f"{tag}: {name} {len(df)} знач., {df['date'].min().date()} – {df['date'].max().date()}  "
                  f"({time.time() - t0:.0f} c)", flush=True)
        time.sleep(pause)
    if not got:
        raise RuntimeError("Ничего не скачалось")
    new = pd.concat(got, ignore_index=True)
    if old is not None:
        new = pd.concat([old[~old["series"].isin(new["series"].unique())], new], ignore_index=True)
    new = new[["series", "date", "available", "value"]].sort_values(["series", "date"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(out_path, index=False)
    if failed:
        warnings.warn(f"Не скачались: {', '.join(failed)} — повторите позже: run.py fetch-external --only ...")
    return new


# ---------- недельная сетка ----------

def kind_of(name: str) -> str:
    base = name.removesuffix("_CONS")
    return next((s.kind for s in SPECS if s.name == base), "price")


def weekly_external(path: str | Path | None, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """X_<имя> на каждую неделю: последнее значение, известное к концу недели (available ≤ w + 6 дней)."""
    if not path or not Path(path).exists():
        return pd.DataFrame(index=weeks)
    ext = pd.read_csv(path, parse_dates=["date", "available"]).dropna(subset=["value"])
    left = pd.DataFrame({"week": weeks, "cutoff": weeks + pd.Timedelta(days=6)}).sort_values("cutoff")
    cols = {}
    for name, g in ext.groupby("series"):
        g = g.sort_values(["available", "date"]).drop_duplicates("available", keep="last")
        m = pd.merge_asof(left, g[["available", "date", "value"]], left_on="cutoff", right_on="available",
                          direction="backward")
        stale = (m["cutoff"] - m["date"]).dt.days > STALE_DAYS[kind_of(name)]
        cols[f"X_{name}"] = pd.Series(m["value"].where(~stale).to_numpy(), index=m["week"])
    return pd.DataFrame(cols).reindex(weeks)
