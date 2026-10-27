"""Графики и таблицы для ноутбука сравнения моделей (и для презентации).

Все функции принимают записи бэктеста (backtest_records.csv): model, origin, h, week_start,
forecast, actual, last_value. Цвета — по ролям: модель — синий, naive — серый пунктир, факт — чёрный.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import smape

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"
MODEL = "#2a78d6"
ALT = "#eb6834"
GOOD, BAD = "#1baf7a", "#e34948"

# Периоды для сравнения «в каких режимах рынка модель выигрывает»
REGIMES = [
    ("2017–2019 спокойно", "2017-01-01", "2019-12-31"),
    ("2020–2021 ковид и бум", "2020-01-01", "2021-12-31"),
    ("2022 падение", "2022-01-01", "2022-12-31"),
    ("2023–2025 штиль", "2023-01-01", "2025-12-31"),
    ("2026 шок", "2026-01-01", "2026-07-05"),
]

# Показательные даты отсечки (берём ближайшие из сетки бэктеста)
SHOWCASE = [
    ("бум 2021", "2021-03-01"),
    ("падение 2022", "2022-06-06"),
    ("штиль 2024", "2024-06-03"),
    ("канун шока", "2026-02-16"),
    ("пик шока", "2026-03-16"),
    ("откат (псевдо-holdout)", "2026-03-30"),
]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "font.size": 9.5, "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 110,
    })


def per_origin(records: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, o), g in records.groupby(["model", "origin"]):
        g = g.sort_values("h")
        rows.append({"model": m, "origin": o, "smape": smape(g["actual"], g["forecast"])})
    return pd.DataFrame(rows)


def per_h(records: pd.DataFrame) -> pd.DataFrame:
    r = records.dropna(subset=["actual", "forecast"])
    e = 200 * (r["forecast"] - r["actual"]).abs() / (r["forecast"].abs() + r["actual"].abs())
    return r.assign(err=e).groupby(["model", "h"])["err"].mean().unstack("h")


def summary_table(records: pd.DataFrame, baseline: str = "naive") -> pd.DataFrame:
    po = per_origin(records)
    wide = po.pivot(index="origin", columns="model", values="smape")
    ph = per_h(records)
    out = pd.DataFrame({
        "sMAPE": wide.mean(),
        "медиана": wide.median(),
        "h1": ph[1], "h4": ph[4], "h13": ph[13],
        "лучше naive, % дат": (wide.lt(wide[baseline], axis=0).mean() * 100),
        "выигрыш к naive, п.п.": wide[baseline].mean() - wide.mean(),
    })
    for name, a, b in REGIMES:
        sel = (wide.index >= a) & (wide.index <= b)
        out[name] = wide[sel].mean()
    return out.sort_values("sMAPE").round(2)


def regime_gain(records: pd.DataFrame, baseline: str = "naive") -> pd.DataFrame:
    """Выигрыш к naive (п.п. sMAPE) по периодам: >0 — модель лучше."""
    wide = per_origin(records).pivot(index="origin", columns="model", values="smape")
    out = {}
    for name, a, b in REGIMES:
        sel = (wide.index >= a) & (wide.index <= b)
        out[name] = wide.loc[sel, baseline].mean() - wide[sel].mean()
    return pd.DataFrame(out)


def horizon_gain(records: pd.DataFrame, baseline: str = "naive", groups=((1, 2), (3, 6), (7, 13))) -> pd.DataFrame:
    ph = per_h(records)
    out = {}
    for a, b in groups:
        cols = [h for h in ph.columns if a <= h <= b]
        out[f"h{a}–{b}"] = ph.loc[baseline, cols].mean() - ph[cols].mean(axis=1)
    return pd.DataFrame(out)


def nearest_origins(records: pd.DataFrame, picks=SHOWCASE) -> list[tuple[str, pd.Timestamp]]:
    origins = pd.DatetimeIndex(sorted(records["origin"].unique()))
    out = []
    for label, d in picks:
        i = np.argmin(np.abs((origins - pd.Timestamp(d)).days))
        out.append((label, origins[i]))
    return out


def plot_paths(records: pd.DataFrame, panel_y: pd.Series, model: str, baseline: str = "naive", history_weeks: int = 26):
    """6 показательных дат: история, факт, прогноз модели и naive."""
    picks = nearest_origins(records)
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.6), sharey=False)
    for ax, (label, o) in zip(axes.flat, picks):
        hist = panel_y.loc[o - pd.Timedelta(weeks=history_weeks): o].dropna()
        fut = records[(records["model"] == model) & (records["origin"] == o)].sort_values("week_start")
        base = records[(records["model"] == baseline) & (records["origin"] == o)].sort_values("week_start")
        ax.plot(hist.index, hist.values, color=INK_2, lw=1.5)
        ax.plot(fut["week_start"], fut["actual"], color=INK, lw=2, label="факт")
        ax.plot(base["week_start"], base["forecast"], color=MUTED, lw=1.5, ls="--", label=baseline)
        ax.plot(fut["week_start"], fut["forecast"], color=MODEL, lw=2, label=model)
        ax.axvline(o, color=MUTED, lw=1, ls=":")
        e_m = smape(fut["actual"], fut["forecast"])
        e_b = smape(base["actual"], base["forecast"])
        ax.set_title(f"{label}: {o.date()}", loc="left")
        ax.text(0.02, 0.04, f"sMAPE {model}: {e_m:.1f}   naive: {e_b:.1f}", transform=ax.transAxes,
                color=INK_2, fontsize=8.5)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    axes.flat[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle(f"{model}: прогноз против факта на показательных датах", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def plot_horizon(records: pd.DataFrame, model: str, baseline: str = "naive"):
    ph = per_h(records)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(ph.columns, ph.loc[baseline], color=MUTED, ls="--", label=baseline)
    ax.plot(ph.columns, ph.loc[model], color=MODEL, marker="o", ms=4, label=model)
    ax.set_xlabel("горизонт, недель")
    ax.set_ylabel("sMAPE, %")
    ax.set_xticks(range(1, int(ph.columns.max()) + 1))
    ax.set_title("Ошибка по горизонтам (среднее по датам отсечки)", loc="left")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_gain_over_time(records: pd.DataFrame, model: str, baseline: str = "naive", window: int = 13):
    """Выигрыш к naive по датам отсечки (скользящее среднее): выше нуля — модель лучше."""
    wide = per_origin(records).pivot(index="origin", columns="model", values="smape")
    gain = (wide[baseline] - wide[model]).rolling(window, min_periods=4, center=True).mean()
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.axhline(0, color=INK_2, lw=1)
    ax.fill_between(gain.index, 0, gain.clip(lower=0), color=GOOD, alpha=0.35, lw=0)
    ax.fill_between(gain.index, 0, gain.clip(upper=0), color=BAD, alpha=0.35, lw=0)
    ax.plot(gain.index, gain, color=INK_2, lw=1.2)
    ax.set_ylabel("п.п. sMAPE")
    ax.set_title(f"Выигрыш к naive во времени (среднее за {window} дат)", loc="left")
    fig.tight_layout()
    return fig


def plot_final(df: pd.DataFrame, panel_y: pd.Series, origin, model: str, history_weeks: int = 52):
    """Боевой прогноз от даты отсечки с интервалами 80/95%."""
    hist = panel_y.loc[pd.Timestamp(origin) - pd.Timedelta(weeks=history_weeks): origin].dropna()
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(hist.index, hist.values, color=INK, lw=1.8, label="история")
    if {"lo_95", "hi_95"} <= set(df.columns):
        ax.fill_between(df["week_start"], df["lo_95"], df["hi_95"], color=MODEL, alpha=0.12, lw=0, label="95%")
        ax.fill_between(df["week_start"], df["lo_80"], df["hi_80"], color=MODEL, alpha=0.22, lw=0, label="80%")
    ax.plot(df["week_start"], df["forecast"], color=MODEL, lw=2, label=model)
    ax.axvline(pd.Timestamp(origin), color=MUTED, lw=1, ls=":")
    ax.set_title(f"Боевой прогноз от {pd.Timestamp(origin).date()}", loc="left")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.tight_layout()
    return fig


def plot_gain_heatmap(table: pd.DataFrame, title: str):
    """Тепловая карта выигрыша к naive: зелёный — лучше, красный — хуже, серый центр — как naive."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", [BAD, "#f1f0ec", GOOD])
    v = table.to_numpy(dtype=float)
    lim = np.nanmax(np.abs(v)) or 1.0
    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * table.shape[1], 0.6 + 0.3 * table.shape[0]))
    ax.imshow(v, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=20, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=INK)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


# Группа и одна строка «что это» для каждой модели — в заголовки ноутбука и отчёт
MODEL_INFO = {
    "naive": ("бейзлайн", "последнее известное значение на все 13 недель"),
    "drift": ("бейзлайн", "продолжение среднего наклона всей истории (бенчмарк оргов)"),
    "holt": ("бейзлайн", "Holt с линейным трендом в уровнях (бенчмарк оргов)"),
    "ar_x": ("бейзлайн", "AR + экзогенные: прошлые изменения цели, Китая и нафты (бенчмарк оргов)"),
    "ses": ("одномерная", "экспоненциальное сглаживание без тренда"),
    "holt_damped": ("одномерная", "Holt с затухающим трендом, в логарифмах"),
    "theta": ("одномерная", "Theta-метод (сильный классический метод на дальних горизонтах)"),
    "arima": ("одномерная", "ARIMA(p,1,q) по AIC из малой сетки, последние 5 лет"),
    "mean_revert": ("одномерная", "откат к скользящим средним 13/26 недель"),
    "catch_up_china": ("драйверы", "Достык догоняет Китай: разрыв к CFR Shanghai/Ex-Nanjing и их свежие изменения"),
    "cost_spread": ("драйверы", "себестоимость: нафта и этилен, отклонение спреда ПВХ−сырьё от нормы"),
    "post_shock": ("шоки", "откат после шока: отклонение от доударного уровня и его затухание (обучение на 35 рядах ПВХ)"),
    "ind_mom4": ("индикаторы", "импульс за 4 недели"),
    "ind_mom13": ("индикаторы", "импульс за 13 недель"),
    "ind_ma_cross": ("индикаторы", "пересечение скользящих средних 4/13"),
    "ind_macd": ("индикаторы", "гистограмма MACD 12/26/9"),
    "ind_rsi": ("индикаторы", "RSI(14), перекупленность/перепроданность"),
    "ind_bollinger": ("индикаторы", "положение в полосах Боллинджера (20, 2σ)"),
    "ind_breakout": ("индикаторы", "пробой канала Дончиана за 20 недель"),
    "ta_trend": ("тех. анализ", "направление и качество тренда: наклон × R² за 13 недель"),
    "ta_levels": ("тех. анализ", "расстояние до поддержки и сопротивления (экстремумы за год)"),
    "ridge_direct": ("ML", "Ridge на лагах, волатильности и драйверах"),
    "lgbm_direct": ("ML", "LightGBM на лагах, волатильности и драйверах (только Достык)"),
    "lgbm_pool": ("ML", "LightGBM, обученный на Достыке и 34 рядах ПВХ"),
    "catch_up_spot": ("внешние", "догоняние китайского спота/фьючерса ПВХ в долларах (100ppi, Sina)"),
    "big_players": ("внешние", "позиции топ-20 брокеров по фьючерсу ПВХ (Sina)"),
    "lgbm_ext": ("внешние", "LightGBM + сода, кокс, метанол, юань, тенге"),
    "futures_drift": ("внешние", "наклон фьючерсной кривой ПВХ на дату отсечки"),
    "news": ("новости", "всплески и тон новостей по 7 нишам (GDELT): ПВХ, недвижимость Китая, хлор-щёлочь, нефть, ж/д КЗ–Китай, энергоограничения, антидемпинг"),
    "catch_up_asym": ("структурные", "догоняние китайского спота/фьючерса с разной скоростью вверх и вниз"),
    "pressure": ("структурные", "ступенчатая цена: вероятность шага вверх/вниз и его размер от давления Китая; Китай дальше стоит"),
    "pressure_fut": ("структурные", "то же, но путь Китая — из фьючерсной кривой DCE на дату отсечки"),
    "pressure_med": ("структурные", "pressure, но медиана 500 симулированных траекторий (под sMAPE)"),
    "pressure_fut_med": ("структурные", "pressure_fut, медиана 500 траекторий"),
    "analogs": ("структурные", "медианный путь 15 самых похожих исторических ситуаций по 35 рядам ПВХ"),
    "cost_shock": ("лаборатория идей", "себестоимость только при крупных скачках нафты и этилена (>2σ за 4 недели)"),
    "catch_up_china_big": ("лаборатория идей", "догоняние Китая + только крупные движения китайского спота и фьючерса (>2σ)"),
    "catch_up_china_oil_big": ("лаборатория идей", "то же + крупные движения нефти Brent за 4 недели (мартовский шок 2026 был нефтяным)"),
    "big_gaps": ("лаборатория идей", "реагирует только на крупные разрывы с Китаем (> 1.5σ), отдельно вверх и вниз"),
    "catch_up_smooth": ("лаборатория идей", "догоняние к сглаженному Китаю (средняя за 3 недели)"),
    "pressure_plus": ("лаборатория идей", "pressure + крупные движения Китая и нефти + крупные разрывы — лучшая модель шагов"),
    "band_tar": ("лаборатория идей", "пороговая модель передачи цены: вне коридора издержек Достык возвращается к Китаю, вверх и вниз с разной скоростью"),
    "blend_gaps_pressure": ("лаборатория идей", "смесь двух независимых лучших подходов: big_gaps и pressure_plus пополам"),
    "horizon_blend": ("сдача", "разные модели на разных неделях: неделя 1 — специалист week1_strong, к 4-й плавно до пары big_gaps + pressure_plus"),
    "horizon_blend_naive": ("лаборатория идей", "прежняя сдача: неделя 1 — naive, к 4-й плавно до пары"),
    "week1_strong": ("неделя 1", "классификатор направления шага на сильных сигналах; сдвигается, только если сторона вероятнее 50%"),
    "ens_regime": ("ансамбль", "веса по прошлым датам с похожей волатильностью (штиль/турбулентность)"),
    "ens_equal": ("ансамбль", "равные веса всех кандидатов"),
    "ens_topk": ("ансамбль", "в каждой группе горизонтов 3 лучших по прошлому, поровну"),
    "ens_inv": ("ансамбль", "веса ∝ 1/ошибка² по группам горизонтов, наполовину стянуты к равным"),
}


def align_external(panel: pd.DataFrame, ext_col: str, target_col: str, since=None) -> dict:
    """Подогнать внешнюю котировку к нашему ряду (цены оргов анонимизированы — сравнимы только с точностью до масштаба).

    scale = медиана отношения target / ext на общем участке (только история до отсечки — другой в панели нет).
    Возвращает подогнанный ряд и связи по недельным лог-изменениям: corr на лагах 0..4
    (лаг k > 0 — внешний ряд ведёт наш на k недель).
    """
    a = panel[target_col].ffill(limit=2)
    b = panel[ext_col].ffill(limit=2)
    both = a.notna() & b.notna() & (a > 0) & (b > 0)
    if since is not None:
        both &= panel.index >= pd.Timestamp(since)
    if both.sum() < 26:
        return {}
    scale = float(np.exp(np.median(np.log(a[both]) - np.log(b[both]))))
    ra, rb = np.log(a).diff(), np.log(b).diff()
    lags = {}
    for k in range(0, 5):
        m = both & ra.notna() & rb.shift(k).notna()
        lags[k] = float(np.corrcoef(ra[m], rb.shift(k)[m])[0, 1]) if m.sum() > 26 else np.nan
    lvl = np.corrcoef(np.log(a[both]), np.log(b[both]))[0, 1]
    return {"scaled": b * scale, "scale": scale, "corr_level": float(lvl), "corr_ret_lag": lags,
            "n": int(both.sum()), "start": panel.index[both][0], "end": panel.index[both][-1]}


def plot_aligned(panel: pd.DataFrame, target_col: str, cols: dict[str, str], since="2019-01-01"):
    """Наш ряд и подогнанные под него внешние котировки на одном графике (одна ось — масштаб уже общий)."""
    fig, ax = plt.subplots(figsize=(11, 4))
    y = panel[target_col].loc[since:]
    ax.plot(y.index, y.values, color=INK, lw=2, label=f"{target_col} (наш)")
    colors = [MODEL, ALT, "#1baf7a", "#6250d6"]
    rows = []
    for (label, col), c in zip(cols.items(), colors):
        r = align_external(panel, col, target_col, since)
        if not r:
            continue
        s = r["scaled"].loc[since:]
        ax.plot(s.index, s.values, color=c, lw=1.5, label=label)
        best = max(r["corr_ret_lag"], key=lambda k: abs(r["corr_ret_lag"][k]) if np.isfinite(r["corr_ret_lag"][k]) else -1)
        rows.append({"котировка": label, "колонка": col, "масштаб": round(r["scale"], 6),
                     "корр. уровней (лог)": round(r["corr_level"], 3),
                     **{f"корр. изм., лаг {k}": round(v, 3) for k, v in r["corr_ret_lag"].items()},
                     "лучший лаг": best, "недель": r["n"]})
    ax.set_title(f"Сторонние котировки, подогнанные под {target_col}", loc="left")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


def dm_table(records: pd.DataFrame, models, baseline: str = "naive", lag: int = 6) -> pd.DataFrame:
    """Тест Диболда–Мариано против baseline по sMAPE на датах отсечки (HAC-дисперсия: 13-недельные окна
    с шагом 2 недели перекрываются). t < −2 — выигрыш статистически значим."""
    w = per_origin(records).pivot(index="origin", columns="model", values="smape")
    rows = []
    for m in models:
        d = (w[m] - w[baseline]).dropna().to_numpy()
        n, mu = len(d), d.mean()
        e = d - mu
        s = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
        rows.append({"модель": m, f"Δ sMAPE к {baseline}": mu, "t": mu / np.sqrt(s / n),
                     "худшее окно": d.max(), "лучшее окно": d.min()})
    return pd.DataFrame(rows).set_index("модель").round(3)


def plot_final_ensemble(df: pd.DataFrame, panel_y: pd.Series, origin, members: dict, title: str,
                        history_weeks: int = 39, label: str = "ансамбль (сдача)", members_label: str = "члены ансамбля"):
    """Боевой прогноз ансамбля: интервалы, прогнозы всех членов (тонкие серые) и позиции стратегии."""
    o = pd.Timestamp(origin)
    hist = panel_y.loc[o - pd.Timedelta(weeks=history_weeks): o].dropna()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [4, 1]})
    ax.plot(hist.index, hist.values, color=INK, lw=1.8, label="история")
    ax.fill_between(df["week_start"], df["lo_95"], df["hi_95"], color=MODEL, alpha=0.10, lw=0, label="95%")
    ax.fill_between(df["week_start"], df["lo_80"], df["hi_80"], color=MODEL, alpha=0.20, lw=0, label="80%")
    for m, f in members.items():
        ax.plot(df["week_start"], f, color=MUTED, lw=0.8, alpha=0.8)
    ax.plot([], [], color=MUTED, lw=0.8, label=members_label)
    ax.plot(df["week_start"], df["forecast"], color=MODEL, lw=2.4, label=label)
    ax.axvline(o, color=MUTED, ls=":")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    pos = df["position"].to_numpy()
    ax2.bar(df["week_start"], pos, width=5, color=[GOOD if p > 0 else BAD if p < 0 else MUTED for p in pos])
    ax2.set_yticks([-1, 0, 1], ["продаём", "вне рынка", "покупаем"])
    ax2.set_ylim(-1.4, 1.4)
    ax2.set_title("Стратегия: позиция на неделю", loc="left", fontsize=10)
    ax2.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.tight_layout()
    return fig


CHAIN_NODES = {   # подпись → имя ряда оргов или внешняя колонка панели
    "Brent": "Ice Brent month 1 weekly avg", "Нафта": "Нафта CIF NWE, $/тн", "Этилен Китай": "Ethylene CFR Shanghai",
    "Коксующийся уголь": "x_fut_JM0_close", "Кокс": "x_fut_J0_close", "Метанол": "x_fut_MA0_close",
    "Каустик": "x_fut_SH0_close", "PP фьючерс": "x_fut_PP0_close", "Арматура": "x_fut_RB0_close",
    "ПВХ фьючерс Китай": "x_fut_V0_usd", "ПВХ спот Китай": "x_spot_V_usd",
    "ПВХ Ex-Nanjing": "PVC Semi Rigid Grade K67 Ex-Nanjing", "ПВХ CFR Shanghai": "PVC Pipe Grade CFR Shanghai",
    "USD/CNY": "x_fx_DEXCHUS", "USD/KZT": "x_fx_USDKZT",
}


def lead_lag_network(panel: pd.DataFrame, nodes: dict[str, str], since="2019-01-01", max_lag: int = 4,
                     min_t: float = 3.0) -> pd.DataFrame:
    """Связи «A ведёт B»: корреляция недельных лог-изменений B(t) и A(t−k), k = 1..max_lag.
    Оставляем значимые (t > min_t), у которых обратная связь заметно слабее."""
    lp = pd.DataFrame({k: np.log(panel[v].where(panel[v] > 0)).ffill(limit=2) for k, v in nodes.items()
                       if v in panel.columns}).loc[since:]
    r = lp.diff()

    def corr(a, b, k):
        x, y = r[a].shift(k), r[b]
        m = x.notna() & y.notna()
        return (float(np.corrcoef(x[m], y[m])[0, 1]), int(m.sum())) if m.sum() > 52 else (np.nan, 0)

    rows = []
    for a in r.columns:
        for b in r.columns:
            if a == b:
                continue
            lags = {k: corr(a, b, k) for k in range(1, max_lag + 1)}
            k = max(lags, key=lambda j: abs(lags[j][0]) if np.isfinite(lags[j][0]) else -1)
            c, n = lags[k]
            back = max(abs(corr(b, a, j)[0]) for j in range(1, max_lag + 1))
            rows.append({"кто ведёт": a, "кого": b, "лаг, нед": k, "corr": c, "одновременно": corr(a, b, 0)[0],
                         "обратно": back, "t": abs(c) * np.sqrt(n), "недель": n})
    t = pd.DataFrame(rows)
    keep = (t["t"] > min_t) & (t["corr"].abs() > t["обратно"] + 0.05)
    return t[keep].sort_values("t", ascending=False).round(3).reset_index(drop=True)


def plot_horizon_weights(anchor="week1_strong", members=("big_gaps", "pressure_plus"), ramp_weeks=3, horizon=13):
    """Из чего состоит прогноз на каждой неделе (схема horizon_blend)."""
    h = np.arange(1, horizon + 1)
    w = np.clip((h - 1) / ramp_weeks, 0, 1)
    parts = {anchor: 1 - w, **{m: w / len(members) for m in members}}
    colors = [MUTED, MODEL, ALT]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    bottom = np.zeros(horizon)
    for (name, v), c in zip(parts.items(), colors):
        ax.bar(h, v, bottom=bottom, color=c, width=0.8, edgecolor=SURFACE, linewidth=2, label=name)
        bottom += v
    ax.set_xticks(h)
    ax.set_xlabel("неделя прогноза")
    ax.set_ylabel("доля в прогнозе")
    ax.set_ylim(0, 1.05)
    ax.set_title("Разные модели на разных неделях: из чего собран прогноз", loc="left")
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def shock_table(panel: pd.DataFrame, cols: dict, pre="2026-02-23", peak="2026-03-16", now=None) -> pd.DataFrame:
    """Насколько ряды выросли в мартовский шок и сколько отдали к дате отсечки."""
    p = panel[[c for c in cols.values() if c in panel]].ffill(limit=3)
    now = p.index[-2] if now is None else pd.Timestamp(now)
    pre, peak = pd.Timestamp(pre), pd.Timestamp(peak)
    rows = []
    for label, c in cols.items():
        if c not in p:
            continue
        a, b, n = p.loc[pre, c], p.loc[peak, c], p.loc[now, c]
        rows.append({"ряд": label, "рост в шок, %": 100 * (b / a - 1), "сейчас к доударному, %": 100 * (n / a - 1),
                     "отдано от хода, %": 100 * (b - n) / (b - a) if b != a else np.nan})
    return pd.DataFrame(rows).set_index("ряд").round(1)


def plot_shock(tab: pd.DataFrame, highlight: str = "Достык (цель)"):
    """Гантели: рост к пику и где ряд сейчас, относительно доударного уровня."""
    t = tab.sort_values("сейчас к доударному, %")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.2))
    y = np.arange(len(t))
    for i, (name, r) in enumerate(t.iterrows()):
        c = ALT if name == highlight else MODEL
        ax.plot([r["сейчас к доударному, %"], r["рост в шок, %"]], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter(r["рост в шок, %"], i, s=55, color=SURFACE, edgecolor=c, linewidth=2, zorder=2)
        ax.scatter(r["сейчас к доударному, %"], i, s=55, color=c, zorder=3)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(y, t.index)
    ax.set_xlabel("% к уровню до шока (23.02.2026)")
    ax.set_title("Мартовский шок: ○ пик (16.03), ● на дату отсечки (03.07)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_idea_cloud(ledger: pd.DataFrame, highlights: pd.DataFrame | None = None, lim=((-0.45, 0.6), (-0.8, 0.5))):
    """Облако идей фабрики: выигрыш к naive на 2017–23 (x) и на 2024–26 (y); слева внизу — лучше на обоих.
    highlights: таблица scripts/regime_fork.py (колонки «к naive 2017–23», «к naive 2024–26», индекс — вариант)."""
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for pl, color, name in ((False, MODEL, "идеи фабрики"), (True, ALT, "плацебо (шум, сдвиг по времени)")):
        d = ledger[ledger["плацебо"] == pl]
        d = d[d["к naive: dev"].between(*lim[0]) & d["к naive: conf"].between(*lim[1])]
        ax.scatter(d["к naive: dev"], d["к naive: conf"], s=5, color=color, alpha=0.18, linewidths=0,
                   label=f"{name}: {int((ledger['плацебо'] == pl).sum())}", rasterized=True)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.axvline(0, color=MUTED, linewidth=1)
    if highlights is not None:
        named = {"сдача (horizon_blend)": "сдача", "big_gaps": "big_gaps", "pressure_plus": "pressure_plus"}
        bold = highlights.drop(index=[k for k in named if k in highlights.index] + [k for k in ["naive"] if k in highlights.index])
        ax.scatter(bold["к naive 2017–23"], bold["к naive 2024–26"], s=55, color=SURFACE, edgecolor=INK_2, linewidth=2, zorder=4)
        if len(bold):
            cx, cy = bold["к naive 2017–23"].mean(), bold["к naive 2024–26"].min()
            ax.annotate("смелые варианты: сильнее реагируют на разрыв с Китаем —\nлучше на 2024–26, хуже на 2017–23",
                        (cx, cy), xytext=(cx - 0.05, cy - 0.17), fontsize=8.5, color=INK_2,
                        arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=1))
        for key, short in named.items():
            if key not in highlights.index:
                continue
            x, y = highlights.loc[key, ["к naive 2017–23", "к naive 2024–26"]]
            main = short == "сдача"
            ax.scatter([x], [y], s=95 if main else 60, color=INK if main else SURFACE, edgecolor=INK, linewidth=2, zorder=5)
            ax.annotate(short, (x, y), xytext=(-8, 8) if main else (8, 4), textcoords="offset points", ha="right" if main else "left",
                        fontsize=9, color=INK, fontweight="bold" if main else "normal", zorder=6)
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_xlabel("выигрыш к naive на 2017–23, п.п. sMAPE (левее — лучше)")
    ax.set_ylabel("выигрыш к naive на 2024–26, п.п. (ниже — лучше)")
    ax.set_title(f"{len(ledger) / 1000:.0f} тыс. идей фабрики: сдача — в углу «лучше на обоих периодах»", loc="left")
    leg = ax.legend(loc="upper left", fontsize=8.5, markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(0.8)
    fig.tight_layout()
    return fig


def accuracy_ceilings(records: pd.DataFrame, panel: pd.DataFrame, target: str, leaders, sub_model: str,
                      models=("horizon_blend", "big_gaps", "pressure_plus", "band_tar", "ens_inv", "naive", "theta")) -> pd.DataFrame:
    """Потолки точности: «оракулы» заглядывают в будущее — это не модели, а мерка, сколько вообще можно выиграть.
    Знание направления (размер шага — типичный по прошлому), выбор лучшей модели задним числом, знание будущего Китая."""
    from .autolab import DirectEngine, smape_matrix
    from .models.direct import log_price

    origins = pd.DatetimeIndex(sorted(records["origin"].unique()))

    def mat(m, col="forecast"):
        return records[records.model == m].pivot(index="origin", columns="h", values=col).reindex(origins).to_numpy()

    A, sub, naive = mat("naive", "actual"), mat(sub_model), mat("naive")
    H = A.shape[1]
    score = lambda F: float(np.nanmean(np.nanmean(smape_matrix(F, A), axis=1)))  # noqa: E731
    rows = [("сдача", score(sub)), ("naive", score(naive))]
    week = (origins - origins[0]).days.values // 7
    chg = np.log(A / naive)
    F = naive.copy()
    for i in range(len(origins)):
        for k in range(H):
            known = (week + k + 1 <= week[i]) & np.isfinite(chg[:, k])
            if known.sum() >= 10 and np.isfinite(chg[i, k]) and abs(chg[i, k]) > 1e-3:
                F[i, k] = naive[i, k] * np.exp(np.sign(chg[i, k]) * np.median(np.abs(chg[known, k])))
    rows.append(("знаем направление цены через h недель (размер — типичный)", score(F)))
    E = np.stack([np.nanmean(smape_matrix(mat(m), A), axis=1) for m in models if m in set(records["model"])])
    rows.append((f"на каждой дате задним числом — лучшая из {len(E)} моделей", float(np.nanmean(E.min(axis=0)))))
    eng = DirectEngine(panel, target, origins, H)
    china = pd.concat([log_price(panel, c) for c in leaders if c in panel], axis=1).mean(axis=1, skipna=False).ffill(limit=2)
    cv, ly = china.to_numpy(), eng.d.to_numpy()
    Fc = naive.copy()
    for k in range(2, H + 1):
        dy, dc = pd.Series(ly).shift(-k) - pd.Series(ly), pd.Series(cv).shift(-(k - 1)) - pd.Series(cv)
        ok = dy.notna() & dc.notna()
        beta = float((dy[ok] * dc[ok]).sum() / max(float((dc[ok] ** 2).sum()), 1e-9))
        for i, (t0, g) in enumerate(zip(eng.t0, eng.gap)):
            j = t0 + k + g - 1
            if j < len(cv) and np.isfinite(cv[j]) and np.isfinite(cv[t0]):
                Fc[i, k - 1] = naive[i, k - 1] * np.exp(beta * (cv[j] - cv[t0]))
    rows.append(("знаем будущую цену ПВХ в Китае (Достык идёт за ней с лагом неделю)", score(Fc)))
    return pd.DataFrame(rows, columns=["что знаем заранее", "sMAPE"]).set_index("что знаем заранее").round(2)
