"""Дашборд для защиты (трек C): streamlit run app/dashboard.py

Ползунок даты отсечки — «машина времени»: модель видит только прошлое, а на графике
сразу видно, как она ошиблась бы тогда. Плюс интервал, позиции стратегии и сценарии.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from pvh.config import load_config  # noqa: E402
from pvh.data import actuals_after, build_catalog, history_until, horizon_weeks  # noqa: E402
from pvh.intervals import apply_intervals, random_walk_quantiles  # noqa: E402
from pvh.leadlag import lead_lag_table  # noqa: E402
from pvh.metrics import pnl_report, smape, smape_at  # noqa: E402
from pvh.models import AVAILABLE, Context, build_model  # noqa: E402
from pvh.pipeline import has_real_data, load_data, output_dir  # noqa: E402
from pvh.scenarios import apply_scenario, driver_elasticity  # noqa: E402
from pvh.strategy import positions_from_forecast  # noqa: E402

st.set_page_config(page_title="ПВХ: прогноз цены", layout="wide")
cfg = load_config()


@st.cache_data(show_spinner="Загружаю данные…")
def get_data(synthetic: bool):
    long, panel = load_data(cfg, synthetic)
    return panel, build_catalog(long)


@st.cache_data(show_spinner="Считаю прогнозы…")
def get_forecasts(synthetic: bool, target: str, origin: pd.Timestamp, models: tuple[str, ...]):
    panel, _ = get_data(synthetic)
    ctx = Context(history_until(panel, origin), target, origin, cfg["horizon"])
    out = {}
    for name in models:
        try:
            out[name] = np.asarray(build_model(name, cfg).predict(ctx), dtype=float)
        except Exception as e:  # noqa: BLE001
            st.warning(f"{name}: {e}")
        ctx.cache.update(out)
    return out, float(ctx.y().iloc[-1])


@st.cache_data(show_spinner="Ищу опережающие ряды…")
def get_leadlag(synthetic: bool, target: str, origin: pd.Timestamp):
    panel, _ = get_data(synthetic)
    return lead_lag_table(history_until(panel, origin), target)


# ---------- боковая панель ----------
st.sidebar.title("Прогноз цены ПВХ")
has_real = has_real_data(cfg)
synthetic = st.sidebar.toggle("Синтетические данные", value=not has_real, disabled=not has_real,
                              help=None if has_real else "Настоящих данных ещё нет в data/")
panel, catalog = get_data(synthetic)
names = catalog.set_index("series_id")["name"].to_dict()

series_ids = list(panel.columns)
target = st.sidebar.selectbox("Целевой ряд", series_ids, index=series_ids.index(cfg["target"]) if cfg["target"] in series_ids else 0,
                              format_func=lambda s: f"{s} · {names.get(s, '')}")
y_full = panel[target].dropna()
weeks = list(panel.index[(panel.index >= y_full.index[0] + pd.Timedelta(weeks=52)) & (panel.index <= y_full.index[-1])])
default_origin = cfg["origin"] if cfg["origin"] in weeks else weeks[-1]
origin = st.sidebar.select_slider("Дата отсечки", options=weeks, value=default_origin,
                                  format_func=lambda d: d.strftime("%Y-%m-%d"))

default_models = [m for m in ["naive", "big_gaps", "pressure_plus", cfg["forecast"]["model"]] if m in AVAILABLE]
models = st.sidebar.multiselect("Модели", AVAILABLE, default=default_models)
if not models:
    st.stop()
main_model = st.sidebar.selectbox("Основная модель (интервал, стратегия)", models, index=len(models) - 1)

st.sidebar.subheader("Сценарий «что если»")
drivers = [d for d in cfg["models"]["drivers"] if d in panel.columns and d != target]
driver = st.sidebar.selectbox("Драйвер", drivers, format_func=lambda s: f"{s} · {names.get(s, '')}") if drivers else None
shock = st.sidebar.slider("Шок драйвера, %", -50, 50, 0, step=5) / 100

# ---------- расчёты ----------
H = cfg["horizon"]
fc, last = get_forecasts(synthetic, target, origin, tuple(models))
fweeks = horizon_weeks(origin, H)
actual = actuals_after(panel, target, origin, H)
has_actual = not np.isnan(actual).all()
hist = history_until(panel, origin)

qpath = output_dir(cfg, synthetic) / f"intervals_{main_model}.csv"
qtable = pd.read_csv(qpath, index_col="h") if qpath.exists() else random_walk_quantiles(hist[target].dropna(), H)
main_f = fc.get(main_model)

tab_fc, tab_sig, tab_bt, tab_ll, tab_data = st.tabs(["Прогноз", "Сигналы и сценарии", "Бэктест", "Связи рядов", "Данные"])

with tab_fc:
    st.subheader(f"{target} · {names.get(target, '')}")
    if synthetic:
        st.caption("Синтетические данные — для проверки пайплайна, не для выводов.")
    fig = go.Figure()
    h_show = hist[target].dropna().iloc[-156:]
    fig.add_scatter(x=h_show.index, y=h_show.values, name="история", line=dict(color="#444", width=2))
    if has_actual:
        fig.add_scatter(x=fweeks, y=actual, name="факт (проверка на истории)", line=dict(color="#444", width=2, dash="dot"))
    if main_f is not None:
        iv = apply_intervals(main_f, qtable)
        lo_c, hi_c = iv.columns[-2], iv.columns[-1]
        fig.add_scatter(x=fweeks, y=iv[hi_c], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=fweeks, y=iv[lo_c], fill="tonexty", line=dict(width=0), fillcolor="rgba(30,120,200,0.15)",
                        name=f"интервал {hi_c[3:]}% ({main_model})")
    for name, f in fc.items():
        fig.add_scatter(x=fweeks, y=f, name=name, line=dict(width=3 if name == main_model else 1.5))
    if driver and shock and main_f is not None:
        beta = driver_elasticity(hist, target, driver)
        fig.add_scatter(x=fweeks, y=apply_scenario(main_f, beta, shock), name=f"сценарий: {driver} {shock:+.0%}",
                        line=dict(dash="dash", width=2))
        st.caption(f"Эластичность {target} к {driver} по 13-недельным изменениям: {beta:.2f}")
    fig.add_vline(x=origin.strftime("%Y-%m-%d"), line=dict(color="gray", dash="dash"))
    fig.update_layout(height=520, hovermode="x unified", legend=dict(orientation="h", y=-0.15), margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    if has_actual:
        rows = []
        for name, f in fc.items():
            pos = positions_from_forecast(f, last, cfg["strategy"]["deadband"], cfg["strategy"]["mode"])
            p = pnl_report(pos, actual, last)
            rows.append({"модель": name, "sMAPE": smape(actual, f), **smape_at(actual, f),
                         "P&L, %": p["pnl_pct"], "buy&hold, %": p["pnl_buy_hold_pct"], "oracle, %": p["pnl_oracle_pct"]})
        st.markdown("**Качество прогноза на истории (выбрана прошлая дата отсечки)**")
        st.dataframe(pd.DataFrame(rows).sort_values("sMAPE").round(2), hide_index=True, width="stretch")

    if main_f is not None:
        pos = positions_from_forecast(main_f, last, cfg["strategy"]["deadband"], cfg["strategy"]["mode"])
        pf = go.Figure(go.Bar(x=fweeks, y=pos, marker_color=np.where(pos > 0, "#2a9d4b", np.where(pos < 0, "#c0392b", "#999"))))
        pf.update_layout(height=200, margin=dict(t=30), title=f"Позиции стратегии ({main_model}): +1 покупаем, −1 продаём",
                         yaxis=dict(tickvals=[-1, 0, 1]))
        st.plotly_chart(pf, width="stretch")

@st.cache_data(show_spinner="Считаю сигналы…")
def get_signals(synthetic: bool, target: str, origin: pd.Timestamp):
    from pvh.alerts import calendar_note, compute_signals, current_alerts, evaluate
    panel, _ = get_data(synthetic)
    h = history_until(panel, origin)
    sig = compute_signals(h, target, cfg["group_ids"])
    cal = calendar_note(h, target, origin + pd.Timedelta(weeks=1))
    return current_alerts(sig, h[target].last_valid_index()), evaluate(h, target, sig), cal


@st.cache_data(show_spinner="Пересчитываю прогноз по сценарию…")
def get_scenario(synthetic: bool, origin: pd.Timestamp, china: float, oil: float, costs: float):
    from pvh.scenario import scenario_table
    panel, _ = get_data(synthetic)
    c = dict(cfg, origin=origin)
    shocks = {k: v for k, v in (("china", china), ("oil", oil), ("costs", costs)) if v}
    return scenario_table(panel, c, cfg["forecast"]["model"], {"базовый": {}, "сценарий": shocks}).set_index("сценарий")


with tab_sig:
    if target != cfg["target"] or synthetic:
        st.info("Сигналы и сценарии настроены на целевой ряд из конфига и настоящие данные.")
    else:
        now, hist_ev, cal = get_signals(synthetic, target, origin)
        st.markdown(f"**Сигналы на неделю {now['неделя'].iloc[0]}** — крупные события рынка (порог в σ за прошлый год)")
        st.dataframe(now.drop(columns="неделя").round(2), hide_index=True, width="stretch")
        st.caption(f"Календарь: неделя {cal['неделя']} — {cal['неделя месяца']}-я неделя месяца; в такие недели цена росла в "
                   f"{cal['рост в такие недели, %']:.0f}% случаев и снижалась в {cal['снижение в такие недели, %']:.0f}% "
                   f"(в среднем {cal['рост в среднем, %']:.0f}% и {cal['снижение в среднем, %']:.0f}%). "
                   "Повышения чаще объявляют в начале месяца.")
        st.markdown("**Как такие сигналы срабатывали раньше** — доля эпизодов, где цена Достыка пошла в сторону сигнала")
        cols = ["сигнал", "период", "эпизодов"] + [c for c in hist_ev.columns if c.startswith("угадал за")]
        st.dataframe(hist_ev[cols].round(0), hide_index=True, width="stretch")
        st.markdown("**Что если** — сдвиг рынка на неделе отсечки; модель сдачи пересчитывает прогноз по тем же правилам")
        c1, c2, c3 = st.columns(3)
        china = c1.slider("Китай за неделю, %", -15, 15, 0)
        oil = c2.slider("Нефть, %", -40, 40, 0, step=5)
        costs = c3.slider("Нафта и этилен, %", -40, 40, 0, step=5)
        st.dataframe(get_scenario(synthetic, origin, china, oil, costs).round(2), width="stretch")

with tab_bt:
    out = output_dir(cfg, synthetic)
    if (out / "backtest_summary.csv").exists():
        st.markdown("**Лидерборд rolling-origin бэктеста** (среднее по датам отсечки)")
        st.dataframe(pd.read_csv(out / "backtest_summary.csv"), hide_index=True, width="stretch")
        po = pd.read_csv(out / "backtest_per_origin.csv", parse_dates=["origin"])
        fig = go.Figure()
        for name, g in po.groupby("model"):
            fig.add_scatter(x=g["origin"], y=g["smape"], name=name, mode="lines",
                            visible=True if name in models else "legendonly")
        fig.update_layout(height=420, title="sMAPE по датам отсечки — стабильна ли модель во времени",
                          hovermode="x unified", margin=dict(t=40))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info(f"Запустите `python run.py backtest{' --synthetic' if synthetic else ''}` — здесь появится лидерборд.")

with tab_ll:
    ll = get_leadlag(synthetic, target, origin)
    if ll.empty:
        st.info("Недостаточно пересечений рядов с целью.")
    else:
        ll = ll.assign(name=ll["series_id"].map(names))
        top = ll.head(15)
        fig = go.Figure(go.Bar(x=top["t_stat"], y=top["series_id"] + " · лаг " + top["best_lag"].astype(str),
                               orientation="h", text=top["best_corr"].round(2)))
        fig.update_layout(height=450, title=f"Какие ряды опережают {target} (выше — сильнее связь)",
                          yaxis=dict(autorange="reversed"), margin=dict(t=40))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ll.round(3), hide_index=True, width="stretch")

with tab_data:
    st.markdown(f"**{len(catalog)} рядов**, недельная панель {panel.index.min().date()} – {panel.index.max().date()}")
    cat = catalog.sort_values("start")
    fig = go.Figure()
    for _, r in cat.iterrows():
        fig.add_scatter(x=[r["start"], r["end"]], y=[r["series_id"]] * 2, mode="lines", line=dict(width=6),
                        showlegend=False, hovertext=f"{r['series_id']} · {r['name']} · {r['n_obs']} набл.", hoverinfo="text")
    fig.update_layout(height=max(300, 14 * len(cat)), title="Покрытие рядов во времени", margin=dict(t=40),
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(catalog, hide_index=True, width="stretch")
