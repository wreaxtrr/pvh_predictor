"""Синтетический датасет в формате оргов — чтобы пайплайн работал до получения настоящих данных.

Ряды повторяют каталог из ТЗ (S001 нафта, S019 ПВХ CFR Shanghai, ...), зависимости заложены
правдоподобные: этилен идёт за нафтой с лагом, ПВХ — за этиленом и «карбидом», внутренний
китайский ПВХ (S010) опережает экспортный на неделю. К реальным ценам цифры отношения не имеют.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import EXCEL_EPOCH, week_start

D, W, M = "ежедневно", "еженедельно", "ежемесячно"
# sid: (частота, старт, nomenclature_ru, prod_version, port_name_ru, country, location, basis, currency, measure_unit)
SPECS = {
    "S001": (D, "2011-01-03", "Нафта", "Naphtha FOB Rotterdam", "Роттердам", "Нидерланды", "Rotterdam", "FOB", "USD", "USD/Tonne"),
    "S002": (D, "2011-01-03", "Нафта", "Naphtha CIF NWE", "(н/д)", "Северо-Западная Европа", "NWE", "CIF", "USD", "USD/Tonne"),
    "S003": (D, "2021-01-04", "Нефть", "Brent (скользящее среднее)", "(н/д)", "Мир", "ICE", "FOB", "USD", "USD/bl"),
    "S007": (W, "2020-01-06", "Этилен", "Ethylene CFR Shanghai", "Shanghai", "Китай", "Shanghai", "CFR", "USD", "USD/Tonne"),
    "S010": (W, "2018-01-01", "ПВХ SG-5", "PVC SG-5 EXW China", "(н/д)", "Китай", "China", "EXW", "CNY", "CNY/Tonne"),
    "S019": (W, "2020-01-06", "ПВХ", "PVC Pipe Grade CFR Shanghai", "Shanghai", "Китай", "Shanghai", "CFR", "USD", "USD/Tonne"),
    "S030": (W, "2020-01-06", "ПВХ", "PVC K57 FD Cheshire", "(н/д)", "Великобритания", "Cheshire", "FD", "Euro", "EUR/Tonne"),
    "S040": (W, "2018-01-01", "Прочие", "Шумовой ряд 1", "(н/д)", "(н/д)", "(н/д)", "FOB", "USD", "USD/Tonne"),
    "S041": (W, "2018-01-01", "Прочие", "Шумовой ряд 2", "(н/д)", "(н/д)", "(н/д)", "FOB", "USD", "USD/Tonne"),
    "S050": (M, "2018-01-01", "Нафта 65 (ARGUS)", "Naphtha 65 ARGUS", "(н/д)", "Европа", "NWE", "CIF", "USD", "USD/Tonne"),
    "S082": (W, "2024-01-01", "ПВХ-С марка К-67", "PVC K-67 CFR Saint Petersburg", "Санкт-Петербург", "Россия", "Saint Petersburg", "CFR", "USD", "USD/Tonne"),
}
META = ["frequency", "nomenclature_ru", "prod_version", "port_name_ru", "country", "location", "basis", "currency", "measure_unit"]


def make_synthetic_long(start: str = "2011-01-03", end: str = "2026-06-29", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    n = len(days)
    oil = pd.Series(np.cumsum(rng.normal(0, 0.016, n)) + 0.25 * np.sin(np.arange(n) / 380), index=days)
    carbide = pd.Series(np.cumsum(rng.normal(0, 0.007, n)), index=days)

    def weekly(s):
        return s.groupby(week_start(s.index)).last()

    oil_w, carb_w = weekly(oil), weekly(carbide)
    nw = len(oil_w)
    woy = oil_w.index.isocalendar().week.to_numpy(dtype=float)
    season = 0.03 * np.sin(2 * np.pi * woy / 52.18 - 1.0)

    def ar_noise(sigma, phi=0.7):
        e = rng.normal(0, sigma, nw)
        out = np.zeros(nw)
        for i in range(1, nw):
            out[i] = phi * out[i - 1] + e[i]
        return out

    def lag(s, k):
        return s.shift(k).bfill()

    naph_w = oil_w + ar_noise(0.02)
    eth_w = 0.8 * lag(naph_w, 2) + ar_noise(0.03)
    pvc_dom = 0.4 * lag(eth_w, 1) + 0.6 * carb_w + season + ar_noise(0.015)
    pvc_sh = lag(pvc_dom, 1) + rng.normal(0, 0.008, nw)
    pvc_eu = 0.5 * lag(pvc_sh, 4) + 0.5 * lag(naph_w, 2) + ar_noise(0.015)
    pvc_spb = lag(pvc_sh, 3) + rng.normal(0, 0.01, nw)

    naph_d = oil + rng.normal(0, 0.01, n)
    monthly = naph_d.groupby(naph_d.index.to_period("M")).mean()
    month_end = naph_d.groupby(naph_d.index.to_period("M")).apply(lambda s: s.index.max())
    naph_m = pd.Series(monthly.to_numpy(), index=pd.DatetimeIndex(month_end.to_numpy()))

    log_series = {
        "S001": naph_d,
        "S002": naph_d + rng.normal(0, 0.004, n),
        "S003": oil.rolling(20, min_periods=1).mean(),
        "S007": eth_w,
        "S010": pvc_dom,
        "S019": pvc_sh,
        "S030": pvc_eu,
        "S040": pd.Series(np.cumsum(rng.normal(0, 0.02, nw)), index=oil_w.index),
        "S041": pd.Series(np.cumsum(rng.normal(0, 0.02, nw)), index=oil_w.index),
        "S050": naph_m,
        "S082": pvc_spb,
    }

    frames = []
    for sid, s in log_series.items():
        freq, s_start, *meta = SPECS[sid]
        s = s[s.index >= pd.Timestamp(s_start)]
        dates = s.index
        if freq == W:  # цель датирована понедельником, остальные недельные — пятницей
            dates = dates + pd.Timedelta(days=0 if sid in ("S019", "S082") else 4)
        price = np.exp(s.to_numpy() - s.mean()) * rng.uniform(0.5, 2.0)  # «анонимизация» масштаба
        df = pd.DataFrame({"date": dates, "price": np.round(price, 4)})
        df = df[df["date"] <= pd.Timestamp(end)]
        if sid == "S019":  # пара пропущенных недель, как в жизни
            df = df.drop(index=df.sample(3, random_state=seed).index)
        df["series_id"] = sid
        df["scenario"] = "факт"
        for col, val in zip(META, [freq, *meta]):
            df[col] = val
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["report_date"] = (out["date"] - EXCEL_EPOCH).dt.days
    out["report_date_iso"] = out["date"].dt.strftime("%Y-%m-%d")
    cols = ["series_id", "report_date", "report_date_iso", "scenario", *META, "price"]
    return out[cols].sort_values(["series_id", "report_date"]).reset_index(drop=True)
