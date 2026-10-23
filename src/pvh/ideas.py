"""Каталог идей для лаборатории (src/pvh/idea_lab.py): гипотеза + функция признаков.

Плацебо помечены placebo=True: заведомо не связаны с ценой ПВХ, нужны, чтобы проверить фильтр.
Все признаки считаются только по прошлому (сдвиги, скользящие окна, ffill).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .models import direct as D
from .models.direct import log_price

# Китайский Новый год (первый день) — публичный календарь
CNY = pd.to_datetime(["2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16", "2019-02-05", "2020-01-25",
                      "2021-02-12", "2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17",
                      "2027-02-06"])


@dataclass
class Idea:
    name: str
    hypothesis: str
    features: Callable
    placebo: bool = False
    pooled: bool = False
    extra: dict = field(default_factory=dict)


def _lp(panel, col):
    return log_price(panel, col) if col in panel.columns else pd.Series(np.nan, index=panel.index)


def f_returns(cols, ks=(4, 13), prefix=""):
    def f(panel, sid):
        out = {}
        for c in cols:
            lp = _lp(panel, c)
            for k in ks:
                out[f"{prefix}{c}_r{k}"] = lp - lp.shift(k)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_noise(seed=12345):
    def f(panel, sid):
        rng = np.random.default_rng(seed)
        return pd.DataFrame({"noise": rng.normal(size=len(panel))}, index=panel.index)
    return f


def f_moon():
    def f(panel, sid):
        days = (panel.index - pd.Timestamp("2000-01-06 18:14")).total_seconds() / 86400.0
        ph = 2 * np.pi * (days % 29.530589) / 29.530589
        return pd.DataFrame({"moon_sin": np.sin(ph), "moon_cos": np.cos(ph)}, index=panel.index)
    return f


def f_cny():
    """Недели до и после Китайского Нового года: перед праздником закупки, после — рестарт заводов."""
    def f(panel, sid):
        idx = panel.index
        after = np.full(len(idx), 99.0)
        before = np.full(len(idx), 99.0)
        for d in CNY:
            w = (idx - d).days / 7.0
            after = np.where((w >= 0) & (w < after), w, after)
            before = np.where((w < 0) & (-w < before), -w, before)
        return pd.DataFrame({"post_cny": (after < 6).astype(float), "pre_cny": (before < 4).astype(float)}, index=idx)
    return f


def f_month():
    def f(panel, sid):
        m = panel.index.month.to_numpy()
        return pd.DataFrame({"m_sin": np.sin(2 * np.pi * m / 12), "m_cos": np.cos(2 * np.pi * m / 12)}, index=panel.index)
    return f


def f_long_revert(n=156):
    def f(panel, sid):
        lp = log_price(panel, sid)
        return pd.DataFrame({f"dev_{n}": lp - lp.rolling(n, min_periods=n // 2).mean()}, index=panel.index)
    return f


def f_ratio(a, b, window=52):
    """Отношение двух цен (в логах) относительно нормы за год — относительная дороговизна."""
    def f(panel, sid):
        r = _lp(panel, a) - _lp(panel, b)
        return pd.DataFrame({f"{a}_{b}_dev": r - r.rolling(window, min_periods=window // 2).mean(),
                             f"{a}_{b}_chg4": r - r.shift(4)}, index=panel.index)
    return f


def f_level_z(cols, window=52, chg=4):
    def f(panel, sid):
        out = {}
        for c in cols:
            if c not in panel.columns:
                continue
            s = panel[c].ffill(limit=4)
            out[f"{c}_z"] = (s - s.rolling(window, min_periods=window // 2).mean()) / s.rolling(window, min_periods=window // 2).std()
            out[f"{c}_d{chg}"] = s - s.shift(chg)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_log_volume(col, window=52):
    def f(panel, sid):
        v = np.log(panel[col].where(panel[col] > 0)) if col in panel.columns else pd.Series(np.nan, index=panel.index)
        return pd.DataFrame({f"{col}_spike": v - v.rolling(window, min_periods=window // 2).mean(),
                             f"{col}_chg4": v - v.shift(4)}, index=panel.index)
    return f


def f_stale():
    """Сколько недель цена не менялась: чем дольше стоит, тем вероятнее шаг (но куда — не знает)."""
    def f(panel, sid):
        lp = log_price(panel, sid)
        moved = (lp.diff().abs() > 1e-9).astype(float).where(lp.notna())
        grp = moved.cumsum()
        stale = moved.groupby(grp).cumcount().astype(float)
        last_dir = np.sign(lp.diff().where(moved > 0)).ffill()
        return pd.DataFrame({"stale": stale.where(lp.notna()), "stale_x_dir": stale * last_dir}, index=panel.index)
    return f


def f_global_pvc(pool):
    """Мировой цикл ПВХ: средний импульс по всем рынкам ПВХ (кроме цели)."""
    def f(panel, sid):
        cols = [c for c in pool if c in panel.columns and c != sid]
        if not cols:
            return pd.DataFrame(index=panel.index)
        L = pd.concat([log_price(panel, c) for c in cols], axis=1)
        return pd.DataFrame({"glob_r4": (L - L.shift(4)).mean(axis=1), "glob_r13": (L - L.shift(13)).mean(axis=1)},
                            index=panel.index)
    return f


def f_curve_slope(curve_path):
    """Наклон фьючерсной кривой ПВХ (дальний − ближний контракт) на каждую неделю: контанго/бэквордация."""
    def f(panel, sid):
        from .external.futures import load_curve

        cur = load_curve(str(curve_path))
        vals = {}
        for wk in panel.index:
            snap = cur[(cur["date"] <= wk + pd.Timedelta(days=6)) & (cur["date"] > wk - pd.Timedelta(days=8))]
            if snap.empty:
                continue
            last = snap[snap["date"] == snap["date"].max()]
            last = last[last["maturity"] > last["date"]].sort_values("maturity")
            if len(last) >= 3:
                vals[wk] = np.log(last["close"].iloc[2]) - np.log(last["close"].iloc[0])
        return pd.DataFrame({"curve_slope": pd.Series(vals)}, index=panel.index)
    return f


def catalog(cfg: dict) -> list[Idea]:
    g = cfg.get("group_ids", {})
    pool = cfg.get("models", {}).get("pool", [])
    from .config import resolve

    curve = resolve(cfg["models"]["futures_curve"])
    return [
        # --- плацебо
        Idea("placebo_noise", "случайный шум (должен провалиться)", f_noise(), placebo=True),
        Idea("placebo_moon", "фаза Луны (должна провалиться)", f_moon(), placebo=True),
        Idea("placebo_btc", "импульс биткоина (должен провалиться)", f_returns(["x_fx_BTC"]), placebo=True),
        Idea("placebo_gold", "импульс золота (вряд ли связан)", f_returns(["x_fut_AU0_close"]), placebo=True),
        # --- Китай
        Idea("china_basis", "базис спот−фьючерс ПВХ в Китае: дорогой спот к фьючерсу → спот снизится → Достык за ним",
             f_level_z(["x_spot_V_basis_rate"])),
        Idea("china_momentum", "тренд китайского спота за 4/13 недель продолжается и доходит до Достыка",
             f_returns(["x_spot_V_usd"])),
        Idea("china_cny_spot", "догоняние спота Китая в юанях (без пересчёта курса)",
             D.f_catch_up(["x_spot_V_spot"])),
        Idea("curve_slope", "наклон фьючерсной кривой (контанго — рынок ждёт роста)", f_curve_slope(curve)),
        Idea("fut_oi", "приток открытого интереса во фьючерс ПВХ — растёт интерес крупных денег",
             f_log_volume("x_fut_V0_oi")),
        Idea("fut_volume", "всплеск объёма торгов фьючерсом ПВХ — сигнал разворота", f_log_volume("x_fut_V0_volume")),
        # --- себестоимость и смежные продукты
        Idea("cost_coal", "себестоимость карбидного ПВХ: уголь, кокс, метанол — спред Достыка к ним",
             D.f_cost(["x_fut_JM0_close", "x_fut_J0_close", "x_fut_MA0_close"])),
        Idea("pvc_pp_ratio", "ПВХ относительно полипропилена в Китае: дорогой ПВХ → замещение → снижение",
             f_ratio("x_spot_V_spot", "x_spot_PP_spot")),
        Idea("caustic", "каустическая сода: дорогая сода → заводы грузятся → ПВХ дешевеет",
             f_returns(["x_fut_SH0_close"])),
        Idea("construction", "стройка Китая: арматура и стекло ведут спрос на ПВХ",
             f_returns(["x_fut_RB0_close", "x_fut_FG0_close"])),
        Idea("oil_long", "сырьё с длинным лагом: изменения нафты за 8/13/26 недель",
             f_returns(g.get("costs", ["S001"])[:1], ks=(8, 13, 26))),
        Idea("asia_cfr", "догоняние азиатских цен ПВХ (CFR Хошимин, Гаосюн, Шанхай)",
             D.f_catch_up(g.get("asia", []))),
        Idea("copper", "медь — индикатор мировой экономики", f_returns(["x_fut_CU0_close"])),
        Idea("china_crude", "китайская нефть INE (в юанях)", f_returns(["x_fut_SC0_close"])),
        # --- спрос и валюта
        Idea("fx_demand", "тенге и рубль: слабая валюта покупателя → меньше спрос на импорт",
             f_returns(["x_fx_USDKZT", "x_fx_USDRUB"])),
        Idea("fx_cny", "юань: слабый юань → дешевле экспорт из Китая", f_returns(["x_fx_DEXCHUS"])),
        # --- календарь и форма ряда
        Idea("cny_calendar", "Китайский Новый год: закупки до, рестарт заводов после", f_cny()),
        Idea("month_season", "сезонность месяца (стройсезон весна–осень)", f_month()),
        Idea("long_revert", "откат к средней за 3 года", f_long_revert(156)),
        Idea("stale_price", "давно стоящая цена — вероятнее шаг в сторону последнего движения", f_stale()),
        Idea("global_pvc", "мировой цикл ПВХ: средний импульс 34 рынков", f_global_pvc(pool)),
        Idea("big_players_chg", "изменение позиций топ-20 брокеров за неделю и 4 недели",
             f_level_z(["x_pos_V_top20_net_share"], chg=1)),
        # --- новости (если скачаны)
        Idea("news_chlor_alkali", "новости о хлор-щёлочи и карбиде: всплеск и тон",
             D.f_news(["chlor_alkali"])),
        Idea("news_rail", "новости о ж/д Казахстан–Китай (Достык, Хоргос): всплеск и тон", D.f_news(["kz_china_rail"])),
        Idea("news_china_power", "новости об энергоограничениях в Китае", D.f_news(["china_power"])),
        Idea("news_all", "все доступные новостные ниши вместе", D.f_news(cfg.get("news_niches", []))),
    ]
