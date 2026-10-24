"""Сигналы для закупщика: «что сейчас происходит на рынке и куда это обычно ведёт цену Достыка».

Каждый сигнал — крупное по построению событие (порог в σ за прошлый год, как в моделях big_gaps/pressure_plus),
известное к концу недели t. Направление — куда сигнал толкает цену Достыка. Историческая проверка:
для каждого эпизода (первое срабатывание после ≥2 недель тишины) смотрим, куда пошла цена через k недель.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models.direct import f_catch_up, log_price

HORIZONS = (1, 2, 4, 8, 13)


def _z(r: pd.Series, window: int = 52) -> pd.Series:
    return r / r.rolling(window, min_periods=window // 2).std()


def compute_signals(panel: pd.DataFrame, target: str, groups: dict) -> pd.DataFrame:
    """Таблица неделя × сигнал: направление (+1/−1/0) и сила (в σ)."""
    ext, oil, costs = groups["china_external"], groups["oil"], groups["costs"]
    china = pd.concat([log_price(panel, c) for c in ext if c in panel], axis=1).mean(axis=1, skipna=False)
    cu = f_catch_up(ext)(panel, target)
    gap_z = _z(cu["gap_dev"]) if "gap_dev" in cu else pd.Series(np.nan, index=panel.index)
    strength = {
        "Китай: резкое движение за неделю": _z(china.diff(1)),
        "Китай: резкое движение за 2 недели": _z(china.diff(2)),
        "Фьючерс DCE: резкое движение за неделю": _z(log_price(panel, "x_fut_V0_usd").diff(1)) if "x_fut_V0_usd" in panel else None,
        "Достык дорог/дёшев к Китаю (разрыв)": -gap_z,
        "Нефть Brent: резкое движение за 4 недели": _z(log_price(panel, oil[0]).diff(4)) if oil else None,
        "Сырьё (нафта, этилен): шок за 4 недели": pd.concat([_z(log_price(panel, c).diff(4)) for c in costs if c in panel],
                                                           axis=1).mean(axis=1) if costs else None,
    }
    thr = {"Достык дорог/дёшев к Китаю (разрыв)": 1.5}
    out = {}
    for name, z in strength.items():
        if z is None:
            continue
        k = thr.get(name, 2.0)
        out[(name, "сила")] = z
        out[(name, "направление")] = np.sign(z).where(z.abs() > k, 0.0).where(z.notna())
    sig = pd.DataFrame(out)
    # Комбинация: Китай резко сдвинулся за 2 недели, и разрыв указывает туда же
    a = sig[("Китай: резкое движение за 2 недели", "направление")]
    g = np.sign(-gap_z).where(gap_z.abs() > 1.0, 0.0)
    sig[("Китай + разрыв в одну сторону", "направление")] = a.where((a != 0) & (a == g), 0.0)
    sig[("Китай + разрыв в одну сторону", "сила")] = sig[("Китай: резкое движение за 2 недели", "сила")]
    return sig


def episodes(direction: pd.Series, quiet: int = 2) -> pd.Series:
    """Оставить только первое срабатывание эпизода: до него ≥quiet недель без сигнала в ту же сторону."""
    d = direction.fillna(0.0)
    prev = pd.concat([d.shift(i) for i in range(1, quiet + 1)], axis=1)
    fresh = ~prev.eq(d, axis=0).any(axis=1)
    return d.where((d != 0) & fresh, 0.0)


def evaluate(panel: pd.DataFrame, target: str, sig: pd.DataFrame, split="2024-01-01") -> pd.DataFrame:
    lp = log_price(panel, target)
    rows = []
    for name in sig.columns.get_level_values(0).unique():
        ep = episodes(sig[(name, "направление")])
        for period, mask in (("2017–23", (ep.index >= "2017-01-01") & (ep.index < split)), ("2024–26", ep.index >= split)):
            e = ep[mask & (ep != 0)]
            row = {"сигнал": name, "период": period, "эпизодов": len(e)}
            for k in HORIZONS:
                r = (lp.shift(-k) - lp).reindex(e.index)
                moved = r.notna() & (r.abs() > 1e-3)
                hit = (np.sign(r[moved]) == e[moved]).mean() if moved.any() else np.nan
                row[f"угадал за {k} нед, %"] = 100 * hit
                row[f"сдвиг в сторону сигнала за {k} нед, %"] = 100 * (e * r).mean() if r.notna().any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def current_alerts(sig: pd.DataFrame, when) -> pd.DataFrame:
    row = sig.loc[:when].iloc[-1]
    names = sig.columns.get_level_values(0).unique()
    out = pd.DataFrame({"сигнал": names,
                        "направление": [row[(n, "направление")] for n in names],
                        "сила, σ": [row[(n, "сила")] for n in names]})
    out["статус"] = np.where(out["направление"] > 0, "толкает вверх", np.where(out["направление"] < 0, "толкает вниз", "спокойно"))
    out.insert(0, "неделя", sig.loc[:when].index[-1].date())
    return out


def calendar_note(panel: pd.DataFrame, target: str, week) -> dict:
    """Неделя месяца для недели week и как часто в такие недели цена росла/падала (по истории до week).
    Повышения на Достыке сосредоточены в 1-й неделе месяца — похоже на пересмотр прайс-листов."""
    lp = log_price(panel, target)
    r = lp.diff().loc[: pd.Timestamp(week) - pd.Timedelta(days=1)].dropna()
    wom = (r.index.day - 1) // 7 + 1
    k = (pd.Timestamp(week).day - 1) // 7 + 1
    m = wom == k
    return {"неделя": pd.Timestamp(week).date(), "неделя месяца": int(k),
            "рост в такие недели, %": 100 * float((r[m] > 1e-3).mean()), "снижение в такие недели, %": 100 * float((r[m] < -1e-3).mean()),
            "рост в среднем, %": 100 * float((r > 1e-3).mean()), "снижение в среднем, %": 100 * float((r < -1e-3).mean())}
