"""Группы признаков для ночного перебора (scripts/night_lab.py, scripts/night_lab2.py).

Каждая группа — функция (panel, target) → DataFrame признаков на неделю t, использующая только прошлое;
перед прогоном каждая проходит autolab.causality_check. Плацебо — группы с префиксом placebo_.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ideas as I
from .models import direct as D


def ret(cols, ks=(1, 4)):
    return I.f_returns(cols, ks=ks)


def big(cols, ks=(1, 4), k=2.0):
    return D.f_big_moves(cols, k=k, ks=ks)


def f_rw_gap(seed):
    def f(panel, sid):
        rng = np.random.default_rng(seed)
        p2 = panel.copy()
        p2["x_rw"] = np.exp(np.cumsum(rng.normal(0, 0.02, len(panel))))
        return D.f_big_gaps(["x_rw"])(p2, sid)
    return f


def f_vol(panel, sid):
    lp = D.log_price(panel, sid)
    r = lp.diff()
    return pd.DataFrame({"vol13": r.rolling(13, min_periods=8).std(), "vol52": r.rolling(52, min_periods=26).std()},
                        index=panel.index)


def f_dispersion(pool):
    def f(panel, sid):
        cols = [c for c in pool if c in panel]
        L = pd.concat([D.log_price(panel, c).diff(4) for c in cols], axis=1)
        return pd.DataFrame({"pvc_disp4": L.std(axis=1), "pvc_up_share4": (L > 0).mean(axis=1)}, index=panel.index)
    return f


def batch1_groups(cfg: dict, target: str) -> dict:
    """Группы первой ночи (680 прогонов)."""
    g = cfg["group_ids"]
    ext, oil, costs, china_orgs, asia = g["china_external"], g["oil"], g["costs"], g["china"], g["asia"]
    pool = cfg["models"]["pool"]
    return {
        # --- Китай и связи
        "catch_up": D.f_catch_up(ext), "catch_up_asym": D.f_catch_up_asym(ext), "big_gaps": D.f_big_gaps(ext),
        "big_gaps_k1": D.f_big_gaps(ext, k=1.0), "big_gaps_k2": D.f_big_gaps(ext, k=2.0),
        "china_big": big(ext), "china_big15": big(ext, k=1.5), "china_smooth": D.f_smooth_catch_up(ext),
        "spot_ret": ret(["x_spot_V_usd"], (1, 2, 4)), "fut_ret": ret(["x_fut_V0_usd"], (1, 2, 4)),
        "far_catch_up": D.f_catch_up(["x_fut_far_usd"]), "basis": I.f_level_z(["x_spot_V_basis_rate"]),
        "china_orgs": D.f_catch_up(china_orgs), "asia": D.f_catch_up(asia), "china_cny": D.f_catch_up(["x_spot_V_spot"]),
        "spot_big": big(["x_spot_V_usd"]), "fut_big": big(["x_fut_V0_usd"]),
        # --- выше по цепочке
        **{f"up_{s}": ret([f"x_fut_{s}0_close"]) for s in ["PP", "L", "MA", "JM", "J", "SH", "SA", "FG", "RB", "SC", "CU"]},
        **{f"upbig_{s}": big([f"x_fut_{s}0_close"]) for s in ["PP", "L", "MA", "JM", "J", "SH", "SC"]},
        "spot_pp_ratio": I.f_ratio("x_spot_V_spot", "x_spot_PP_spot"), "spot_l_ratio": I.f_ratio("x_spot_V_spot", "x_spot_L_spot"),
        # --- сырьё и нефть
        "brent_ret": ret(oil, (1, 4, 13)), "brent_big": big(oil, ks=(4,)), "naphtha_ret": ret(costs[:1], (1, 4, 13)),
        "naphtha_big": big(costs[:1], ks=(4,)), "ethylene_ret": ret(costs[1:2], (1, 4, 13)), "ethylene_big": big(costs[1:2], ks=(4,)),
        "cost_spread": D.f_cost(costs), "cost_shock": D.f_big_moves(costs, ks=(4,)),
        # --- валюты, позиции, новости
        "fx_cny": ret(["x_fx_DEXCHUS"]), "fx_kzt": ret(["x_fx_USDKZT"]), "fx_rub": ret(["x_fx_USDRUB"]),
        "fx_big": big(["x_fx_USDKZT", "x_fx_USDRUB", "x_fx_DEXCHUS"]),
        "positions": I.f_level_z(["x_pos_V_top20_net_share"], chg=1),
        **{f"news_{n}": D.f_news([n]) for n in ["pvc", "chlor_alkali", "kz_china_rail", "china_power"]},
        # --- свой ряд
        "mom": D.f_momentum(4), "mom13": D.f_momentum(13), "rsi": D.f_rsi(14), "macd": D.f_macd(), "boll": D.f_bollinger(),
        "breakout": D.f_breakout(20), "trend": D.f_trend(13), "levels": D.f_support_resistance(52, 4), "stale": I.f_stale(),
        "shock": D.f_post_shock(), "mean_rev": D.f_mean_revert(), "long_rev": I.f_long_revert(156), "vol": f_vol,
        "own_big": big([target]),
        # --- календарь и мир ПВХ
        "month": I.f_month(), "cny": I.f_cny(), "global_pvc": I.f_global_pvc(pool), "pvc_disp": f_dispersion(pool),
        # --- плацебо
        **{f"placebo_noise{k}": I.f_noise(5000 + k) for k in range(20)},
        "placebo_moon": I.f_moon(), "placebo_btc": ret(["x_fx_BTC"]), "placebo_gold": ret(["x_fut_AU0_close"]),
        **{f"placebo_rwgap{k}": f_rw_gap(900 + k) for k in range(5)},
        "placebo_gold_big": big(["x_fut_AU0_close"]),
    }


# ---------------- вторая ночь: новые источники и структурные идеи

def f_week_of_month():
    """Неделя месяца (по понедельнику недели): повышения на Достыке сосредоточены в 1-й неделе месяца
    (30% недель против 14% в 4-й) — похоже на пересмотр прайс-листов в начале месяца."""
    def f(panel, sid):
        wom = (panel.index.day - 1) // 7 + 1
        return pd.DataFrame({f"wom{k}": (wom == k).astype(float) for k in (1, 2, 3, 4)}, index=panel.index)
    return f


def f_week_of_month_next():
    """Будет ли следующая неделя первой неделей месяца (календарь известен заранее)."""
    def f(panel, sid):
        nxt = panel.index + pd.Timedelta(days=7)
        return pd.DataFrame({"next_wom1": (nxt.day <= 7).astype(float),
                             "next_wom4p": (nxt.day >= 22).astype(float)}, index=panel.index)
    return f


def f_monthly_ffill(cols, limit=8):
    """Месячные ряды (STEO): последнее известное значение и его пересмотр относительно прошлого выпуска."""
    def f(panel, sid):
        out = {}
        for c in cols:
            if c not in panel:
                continue
            s = panel[c]
            rel = s.dropna()
            out[c] = s.ffill(limit=limit)
            out[f"{c}_rev"] = rel.diff().reindex(panel.index).ffill(limit=limit)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_steo_gap(oil_col):
    """Насколько текущая цена Brent ниже/выше оценки EIA на месяц выпуска: эксперты видят «справедливую» нефть."""
    def f(panel, sid):
        if "x_steo_brent_now" not in panel or oil_col not in panel:
            return pd.DataFrame(index=panel.index)
        est = np.log(panel["x_steo_brent_now"]).ffill(limit=8)
        oil = np.log(panel[oil_col].where(panel[oil_col] > 0)).ffill(limit=2)
        return pd.DataFrame({"steo_gap": est - oil}, index=panel.index)
    return f


def f_weather_anom(cols):
    """Аномалия температуры/осадков к климатической норме той же недели года (норма — только прошлые годы)."""
    def f(panel, sid):
        out = {}
        woy = panel.index.isocalendar().week.to_numpy()
        for c in cols:
            if c not in panel:
                continue
            s = panel[c]
            norm = s.groupby(woy).transform(lambda v: v.shift(1).expanding(min_periods=3).mean())
            a = s - norm
            out[f"{c}_anom"] = a
            out[f"{c}_anom4"] = a.rolling(4, min_periods=3).mean()
        return pd.DataFrame(out, index=panel.index)
    return f


def f_cold_snap(col, thr=-15.0):
    """Сильные морозы на границе (Алашанькоу): риск сбоев на железной дороге и перегрузе."""
    def f(panel, sid):
        if col not in panel:
            return pd.DataFrame(index=panel.index)
        s = panel[col]
        return pd.DataFrame({"cold": (s < thr).astype(float).where(s.notna()),
                             "cold4": (s < thr).astype(float).where(s.notna()).rolling(4, min_periods=3).sum()},
                            index=panel.index)
    return f


def f_golden_week():
    """Золотая неделя в Китае (1–7 октября): до и после праздника."""
    def f(panel, sid):
        idx = panel.index
        gw = pd.to_datetime([f"{y}-10-01" for y in range(idx.year.min(), idx.year.max() + 2)])
        before = np.full(len(idx), 99.0)
        after = np.full(len(idx), 99.0)
        for d in gw:
            w = (idx - d).days / 7.0
            after = np.where((w >= 0) & (w < after), w, after)
            before = np.where((w < 0) & (-w < before), -w, before)
        return pd.DataFrame({"pre_gw": (before < 4).astype(float), "post_gw": (after < 4).astype(float)}, index=idx)
    return f


def f_level_ret(cols, ks=(1, 4, 13), limit=4):
    """Изменения уровня (не лог) для рядов, которые бывают отрицательными (спреды доходностей, ONI)."""
    def f(panel, sid):
        out = {}
        for c in cols:
            if c not in panel:
                continue
            s = panel[c].ffill(limit=limit)
            for k in ks:
                out[f"{c}_d{k}"] = s - s.shift(k)
        return pd.DataFrame(out, index=panel.index)
    return f


def f_regime_china(ext):
    """Взаимодействие: разрыв с Китаем × направление последнего движения Китая (догоняем быстрее, когда Китай
    идёт в ту же сторону, что и разрыв)."""
    def f(panel, sid):
        cu = D.f_catch_up(ext)(panel, sid)
        sp = D.log_price(panel, ext[0]).diff(2)
        return pd.DataFrame({"gap_x_china2": cu["gap_dev"] * sp, "gap_x_sign": cu["gap_dev"] * np.sign(sp)},
                            index=panel.index)
    return f


def f_shock_age(target):
    """Сколько недель прошло с последнего крупного (>2σ за 4 недели) движения цели и куда оно было."""
    def f(panel, sid):
        lp = D.log_price(panel, target)
        r4 = lp.diff(4)
        sd = r4.rolling(156, min_periods=52).std().shift(1)
        hit = (r4.abs() > 2 * sd)
        grp = hit.cumsum()
        age = hit.groupby(grp).cumcount().astype(float).where(grp > 0)
        sign = np.sign(r4.where(hit)).ffill()
        return pd.DataFrame({"shock_age": np.minimum(age, 52) / 52, "shock_sign_decay": sign * np.exp(-age / 8)},
                            index=panel.index)
    return f


def batch2_groups(cfg: dict, target: str) -> dict:
    g = cfg["group_ids"]
    ext, oil = g["china_external"], g["oil"]
    wx_t = ["x_wx_almaty_temp", "x_wx_alashankou_temp", "x_wx_urumqi_temp"]
    wx_p = ["x_wx_almaty_precip", "x_wx_alashankou_precip", "x_wx_urumqi_precip"]
    steo = ["x_steo_brent_chg1m", "x_steo_brent_chg3m", "x_steo_brent_chg6m"]
    return {
        # --- календарь
        "wom": f_week_of_month(), "wom_next": f_week_of_month_next(), "golden_week": f_golden_week(),
        # --- фрахт
        "frt_bdi": ret(["x_frt_BDI"], (1, 4, 13)), "frt_wci": ret(["x_frt_WCI"], (1, 4, 13)),
        "frt_big": big(["x_frt_BDI", "x_frt_WCI"], ks=(4,)), "frt_level": I.f_level_z(["x_frt_BDI", "x_frt_WCI"]),
        # --- экспертный прогноз нефти (EIA STEO)
        "steo": f_monthly_ffill(steo), "steo_short": f_monthly_ffill(steo[:2]), "steo_gap": f_steo_gap(oil[0]),
        # --- погода на маршруте Китай → Казахстан
        "wx_temp": f_weather_anom(wx_t), "wx_precip": f_weather_anom(wx_p), "wx_cold": f_cold_snap("x_wx_alashankou_temp"),
        # --- мировой фон
        "vix": I.f_level_z(["x_w_VIXCLS"]), "vix_ret": ret(["x_w_VIXCLS"]), "usd_broad": ret(["x_w_DTWEXBGS"], (1, 4, 13)),
        "yields": f_level_ret(["x_w_DGS10", "x_w_T10Y2Y"]), "gas_hh": ret(["x_w_DHHNGSP"], (1, 4, 13)),
        "enso": f_level_ret(["x_w_ONI"], ks=(4, 13), limit=8),
        # --- структура рынка
        "chlor_ratio": I.f_ratio("x_fut_V0_close", "x_fut_SH0_close"), "coke_ratio": I.f_ratio("x_fut_V0_close", "x_fut_J0_close"),
        "coal_ratio": I.f_ratio("x_fut_V0_close", "x_fut_JM0_close"), "pp_fut_ratio": I.f_ratio("x_fut_V0_close", "x_fut_PP0_close"),
        "regime_china": f_regime_china(ext), "shock_age": f_shock_age(target),
        "steel_ratio": I.f_ratio("x_fut_V0_close", "x_fut_RB0_close"), "glass_soda": I.f_ratio("x_fut_FG0_close", "x_fut_SA0_close"),
        # --- плацебо второй ночи
        **{f"placebo_noise2_{k}": I.f_noise(7000 + k) for k in range(10)},
        "placebo_wx_far": f_weather_anom(["x_wx_urumqi_precip"]),  # осадки в Урумчи — заведомо слабая связь
    }
