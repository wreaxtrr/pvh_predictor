"""Собрать и выполнить notebooks/models_comparison.ipynb по результатам бэктеста.

    python run.py backtest            # записи бэктеста -> outputs/backtest_records.csv
    python scripts/make_model_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Сравнение моделей прогноза цены ПВХ (Достык)\n\n"
       "Все модели проверены одинаково: **rolling-origin бэктест** — каждые 2 недели с 2017 года модель "
       "обучается только на прошлом и прогнозирует 13 недель вперёд. Метрика — sMAPE по всему пути (как у оргов).\n\n"
       "Как читать:\n"
       "- **«выигрыш к naive»** — насколько sMAPE модели ниже, чем у naive (в п.п.); зелёный — лучше, красный — хуже;\n"
       "- для каждой модели: 6 показательных дат, ошибка по горизонтам, выигрыш во времени и боевой прогноз;\n"
       "- в конце — псевдо-holdout: последний полный 13-недельный отрезок перед отсечкой (откат после шока 2026)."),
    code("import sys, warnings\nwarnings.filterwarnings('ignore')\nsys.path.insert(0, '../src')\n"
         "import pandas as pd, numpy as np, matplotlib.pyplot as plt\n"
         "from pvh.config import load_config, resolve\nfrom pvh.pipeline import load_data, make_forecast\n"
         "from pvh.intervals import residual_quantiles\nfrom pvh import report as R\n"
         "R.style(); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)\n"
         "cfg = load_config(); long, panel = load_data(cfg)\n"
         "T, ORIGIN = cfg['target'], cfg['origin']\ny = panel[T]\n"
         "rec = pd.read_csv(resolve(cfg['paths']['outputs']) / 'backtest_records.csv', parse_dates=['origin', 'week_start'])\n"
         "print(f'Цель {T}: {cfg[\"target_name\"]}; отсечка {ORIGIN.date()}; дат бэктеста {rec.origin.nunique()} '\n"
         "      f'({rec.origin.min().date()} — {rec.origin.max().date()}); моделей {rec.model.nunique()}')"),
    md("## Сводка\n\nСреднее по всем датам отсечки; периоды — средний sMAPE внутри периода."),
    code("summary = R.summary_table(rec)\nsummary.insert(0, 'группа', [R.MODEL_INFO.get(m, ('', ''))[0] for m in summary.index])\nsummary"),
    code("fig = R.plot_gain_heatmap(R.horizon_gain(rec).loc[summary.index], 'Выигрыш к naive по группам горизонтов, п.п. sMAPE')"),
    code("fig = R.plot_gain_heatmap(R.regime_gain(rec).loc[summary.index], 'Выигрыш к naive по периодам рынка, п.п. sMAPE')"),
    md("## Финальная модель и стратегия\n\n"
       "**Прогноз** — `ens_inv`: ансамбль кандидатов с весами по группам горизонтов, подобранными только по "
       "прошлому. Точность — как у лучшей одиночной модели, но худшее окно вдвое мягче; конкретную модель задним "
       "числом не выбираем.\n\n**Стратегия** — шаговое правило по модели `pressure`: по рубрике жюри та же оценка, "
       "что у ансамбля, но выше P&L и ниже просадка. «Вне рынка» по рубрике даёт минимум баллов (P&L = 0).\n\n"
       "Честно: выигрыш у naive по точности статистически не значим (t ≈ −1.3) — рынок близок к случайному "
       "блужданию; ценность модели — в шоках и в направлении для стратегии."),
    code("R.dm_table(rec, ['ens_inv', 'ens_equal', 'ens_regime', 'pressure', 'pressure_fut', 'catch_up_spot', 'cost_spread'])"),
    code("from pvh.models import Context\nfrom pvh.data import history_until\nfrom pvh.pipeline import stack_forecast\n"
         "fm = cfg['forecast']['model']\nq = residual_quantiles(rec, fm)\n"
         "final, last = make_forecast(panel, cfg, fm, ORIGIN, T, q, rec)\n"
         "ctx = Context(history_until(panel, ORIGIN), T, ORIGIN, cfg['horizon'])\nstack_forecast(ctx, cfg, fm[4:], rec)\n"
         "members = {m: ctx.cache[m] for m in ctx.cache if not m.startswith('_')}\n"
         "R.plot_final_ensemble(final, y, ORIGIN, members, f'Сдача: {fm}, стратегия по {cfg[\"strategy\"][\"model\"]}'); plt.show()\n"
         "w = ctx.cache['_weights'].T; w.columns = ['h1–2', 'h3–6', 'h7–13']\n"
         "w['прогноз h13'] = [members[m][12] for m in w.index]; w.sort_values('прогноз h13').round(3)"),
    code("final[['week_start', 'horizon', 'forecast', 'lo_80', 'hi_80', 'lo_95', 'hi_95', 'position']].round(4)"),
    md("### Как выбиралось правило стратегии\n\n"
       "Баллы рубрики на каждой дате бэктеста (середины диапазонов): 2.5 — P&L ниже buy & hold или в минус; "
       "7.5 — лучше buy & hold, но просадка не ниже; 12.5 — лучше и по P&L, и по просадке."),
    code("from pvh.strategy_eval import evaluate, summarize\n"
         "ev = evaluate(rec, ['ens_inv', 'ens_equal', 'pressure', 'pressure_fut', 'catch_up_spot'], "
         "[m for m in cfg['stack']['candidates'] if m in set(rec.model)])\nsummarize(ev).head(15)"),
    md("## Лаборатория идей\n\n"
       "Цикл «идея → проверка → журнал» (docs/IDEAS_LOG.md). Правило «работает» зафиксировано до проверки: "
       "выигрыш и на 2017–2023, и отдельно на 2024–2026, сильнее, чем у 95% плацебо (случайный шум). "
       "Плацебо (фаза Луны, биткоин, золото, «Достык догоняет золото») все отсеялись — фильтр работает."),
    code("import os\nfor f, title in [('ideas_verdicts.csv', 'Новые признаки (A — сама, B — в ансамбле, C — поверх ядра)'),\n"
         "                 ('ensemble_ideas.csv', 'Как собирать прогноз (против сдачи ens_inv)'),\n"
         "                 ('variant_ideas.csv', 'Как модель учится (вариант против базовой модели)')]:\n"
         "    p = resolve(cfg['paths']['outputs']) / f\n"
         "    if p.exists():\n"
         "        t = pd.read_csv(p, index_col=0)\n"
         "        print(f'{title}: проверено {len(t)}, работает {t[\"вердикт\"].astype(str).str.startswith(\"работает\").sum()}')\n"
         "        display(t.drop(columns=[c for c in ['гипотеза'] if c in t]))"),
    md("## Сторонние котировки ПВХ, подогнанные под наши\n\n"
       "Цены оргов анонимизированы, поэтому внешний ряд сравним только с точностью до масштаба: умножаем его "
       "на коэффициент так, чтобы в среднем совпасть с нашим рядом (по истории до отсечки). "
       "Лаг k > 0 в таблице — внешний ряд **опережает** наш на k недель."),
    code("ext_pvc = {'Китай спот SG-5, USD (100ppi)': 'x_spot_V_usd', 'Фьючерс ПВХ DCE, USD (Sina)': 'x_fut_V0_usd',\n"
         "           'CFR Shanghai (данные оргов)': cfg['group_ids']['china'][0]}\n"
         "fig, tab = R.plot_aligned(panel, T, {k: v for k, v in ext_pvc.items() if v in panel}); plt.show(); tab"),
    md("### Связанные продукты: кто двигается раньше Достыка\n\n"
       "Корреляция недельных лог-изменений на лагах 0–4 (сырьё, побочные продукты, стройка, валюты). "
       "Уровни не сравниваем — у них общий тренд, и корреляция получается ложной."),
    code("rows = []\nfor c in [c for c in panel.columns if c.startswith('x_') and c.endswith(('_close', '_usd', '_spot')) or c.startswith('x_fx_')]:\n"
         "    r = R.align_external(panel, c, T, '2019-01-01')\n"
         "    if r: rows.append({'ряд': c, **{f'лаг {k}': v for k, v in r['corr_ret_lag'].items()}, 'недель': r['n']})\n"
         "rel = pd.DataFrame(rows).set_index('ряд')\nrel['макс |corr| при лаге≥1'] = rel[[f'лаг {k}' for k in range(1, 5)]].abs().max(axis=1)\n"
         "rel.sort_values('макс |corr| при лаге≥1', ascending=False).round(3)"),
    md("### Цепочка: как цена доходит до Достыка\n\n"
       "Связи «A ведёт B» по недельным изменениям с 2019 г. (значимые, обратная связь слабее). "
       "Главная цепочка: фьючерс ПВХ DCE → (1 нед.) спот ПВХ Китай → (1 нед.) Достык; уголь/кокс/метанол "
       "(себестоимость карбидного ПВХ) и полипропилен ведут китайский ПВХ на неделю."),
    code("from pvh.data import resolve_names\n"
         "nodes = {k: (v if v.startswith('x_') else (resolve_names(long, [v]) or [None])[0]) for k, v in R.CHAIN_NODES.items()}\n"
         "nodes['Достык'] = T\nnet = R.lead_lag_network(panel, {k: v for k, v in nodes.items() if v})\n"
         "print('Кто ведёт Достык:'); display(net[net['кого'] == 'Достык'])\nnet.head(30)"),
    md("## Модели по отдельности\n\nПорядок — по среднему sMAPE (лучшие сверху)."),
    code("def show(model):\n"
         "    grp, about = R.MODEL_INFO.get(model, ('', ''))\n"
         "    s = summary.loc[model]\n"
         "    print(f'{model} [{grp}] — {about}')\n"
         "    print(f\"sMAPE {s['sMAPE']:.2f} (naive {summary.loc['naive','sMAPE']:.2f}); h1 {s['h1']:.2f}, h4 {s['h4']:.2f}, \"\n"
         "          f\"h13 {s['h13']:.2f}; лучше naive на {s['лучше naive, % дат']:.0f}% дат\")\n"
         "    R.plot_paths(rec, y, model); plt.show()\n"
         "    R.plot_horizon(rec, model); plt.show()\n"
         "    R.plot_gain_over_time(rec, model); plt.show()\n"
         "    try:\n"
         "        q = residual_quantiles(rec, model)\n"
         "        df, last = make_forecast(panel, cfg, model, ORIGIN, T, q, rec)\n"
         "        R.plot_final(df, y, ORIGIN, model); plt.show()\n"
         "        print('Боевой прогноз, h=1/4/13:', ', '.join(f'{v:.4f}' for v in df.set_index('horizon').loc[[1,4,13],'forecast']),\n"
         "              f'(последняя цена {last:.4f})')\n"
         "    except Exception as e:\n"
         "        print('Боевой прогноз не построен:', e)"),
]

def model_cells(models):
    out = []
    for m in models:
        out.append(md(f"### {m}"))
        out.append(code(f"show({m!r})"))
    return out


def holdout_cells():
    return [
        md("## Псевдо-holdout: последние 13 недель перед отсечкой\n\n"
           "Дата отсечки 2026-03-30 → прогноз на апрель–июнь 2026 (откат после мартовского шока). "
           "Это обычная дата бэктеста, но самая похожая на то, что ждёт нас на настоящем holdout."),
        code("last = rec.origin.max()\nho = rec[rec.origin == last]\n"
             "tab = R.per_origin(ho).set_index('model')['smape'].sort_values()\n"
             "print(f'Дата отсечки {last.date()}'); tab.round(2).to_frame('sMAPE')"),
        code("top = [m for m in tab.index if m != 'naive'][:4]\n"
             "fig, ax = plt.subplots(figsize=(9, 4))\n"
             "h = y.loc[last - pd.Timedelta(weeks=26): last]\nax.plot(h.index, h.values, color=R.INK_2, lw=1.5)\n"
             "g = ho[ho.model == 'naive'].sort_values('week_start')\n"
             "ax.plot(g.week_start, g.actual, color=R.INK, lw=2.2, label='факт')\n"
             "ax.plot(g.week_start, g.forecast, color=R.MUTED, ls='--', label='naive')\n"
             "for m, c in zip(top, ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6']):\n"
             "    g = ho[ho.model == m].sort_values('week_start'); ax.plot(g.week_start, g.forecast, color=c, lw=1.8, label=m)\n"
             "ax.axvline(last, color=R.MUTED, ls=':'); ax.legend(fontsize=8.5); ax.set_title('Псевдо-holdout: лучшие 4 модели', loc='left'); plt.show()"),
    ]


def build(models):
    nb = nbf.v4.new_notebook()
    nb.cells = cells + model_cells(models) + holdout_cells()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    import pandas as pd
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from pvh import report as R
    from pvh.config import load_config, resolve

    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--records", help="CSV с записями бэктеста (по умолчанию outputs/backtest_records.csv)")
    ap.add_argument("--out", default=str(ROOT / "notebooks" / "models_comparison.ipynb"))
    ap.add_argument("--models", help="только эти модели (через запятую)")
    args = ap.parse_args()
    cfg = load_config()
    rec_path = args.records or str(resolve(cfg["paths"]["outputs"]) / "backtest_records.csv")
    rec = pd.read_csv(rec_path, parse_dates=["origin", "week_start"])
    models = args.models.split(",") if args.models else list(R.summary_table(rec).index)
    for i, c in enumerate(cells):
        if c.cell_type == "code" and "backtest_records.csv" in c.source:
            c.source = c.source.replace("resolve(cfg['paths']['outputs']) / 'backtest_records.csv'", repr(str(Path(rec_path).resolve())))
    nb = build(models)
    out = Path(args.out)
    # ядро всегда стартует из notebooks/, чтобы путь ../src работал и при сохранении ноутбука в другое место
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    nbf.write(nb, out)
    print(f"-> {out}")
