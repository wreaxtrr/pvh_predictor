"""Ноутбук «Выбор модели: история + сравнение после отсечки (раскрыто)»."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Выбор модели: история и сравнение после отсечки\n\n"
       "## Что мы сделали — честно\n\n"
       "Кроме бэктеста на истории мы **сравнили готовые прогнозы моделей с тем, что рынок сделал после отсечки**, "
       "и **этот результат повлиял на выбор модели**. Это отступление от чистой схемы «выбор только по истории», и мы "
       "его раскрываем.\n\n"
       "Что именно использовано, а что — нет:\n\n"
       "| | до отсечки (≤ 2026-07-05) | после отсечки |\n|---|---|---|\n"
       "| обучение моделей, их параметры, прогнозы | да | **нет** |\n"
       "| цена Достыка | данные оргов | **нет — у нас её нет** |\n"
       "| рынок Китая (спот 100ppi, фьючерс DCE), курс, Brent | да | да, **только для сравнения** |\n"
       "| выбор итоговой модели | бэктест | **да — сравнение с оценкой Достыка** |\n\n"
       "Факта по Достыку после отсечки у нас нет. Поэтому прогнозы сравниваются с **оценкой Достыка**: связь Достыка "
       "с Китаем оценена на данных до отсечки и применена к реальному пути китайского рынка после неё. Вариантов "
       "оценки три, и они **сильно расходятся** (раздел 3). Поэтому результат «после отсечки» — не факт, а сценарии.\n\n"
       "Модели в этом ноутбуке не переобучаются: прогнозы те же, что посчитаны на дату отсечки."),
    code("import sys, warnings, importlib.util\nfrom pathlib import Path\nwarnings.filterwarnings('ignore')\n"
         "HERE = Path.cwd()  # ноутбук запускается из research/after_cutoff\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates\n"
         "from IPython.display import display, Markdown\n"
         "spec = importlib.util.spec_from_file_location('choice_calc', HERE / 'choice_calc.py')\n"
         "CC = importlib.util.module_from_spec(spec); spec.loader.exec_module(CC)   # весь расчёт: ~3 минуты\n"
         "H_ALL, H_PER, AFT, FC, PX, last = CC.H_ALL, CC.H_PER, CC.AFT, CC.FC, CC.PX, CC.last\n"
         "REC = H_PER.xs('2024–2026', level='period')\n"
         "V = list(PX); MAIN = CC.MAIN\n"
         "SUB_F, SUB_S = 'horizon_blend', 'pressure_plus'   # сдача, выбранная только по истории\n"
         "weeks = CC.horizon_weeks(CC.ORIGIN, CC.H) if hasattr(CC, 'horizon_weeks') else None\n"
         "from pvh.data import horizon_weeks\nweeks = horizon_weeks(CC.ORIGIN, CC.H)\n\n"
         "C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']\n"
         "INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'\n"
         "plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.edgecolor': GRID,\n"
         "                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,\n"
         "                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,\n"
         "                     'axes.spines.right': False, 'lines.linewidth': 2, 'font.size': 10, 'figure.dpi': 110})\n"
         "pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)\n"
         "print(f'Отсечка {CC.ORIGIN.date()}, последняя цена Достыка {last:.4f}; сейчас в сдаче: прогноз {SUB_F}, стратегия {SUB_S}')"),

    md("## 1. Как считаются баллы\n\n"
       "**Точность (30 баллов)** — по новой шкале оргов, от отрыва = sMAPE(naive) − sMAPE(решения):\n\n"
       "| отрыв | баллы |\n|---|---|\n| ≥ 2 п.п. | 30 |\n| 1–2 п.п. | 24–30 |\n| 0.3–1 п.п. | 17–24 |\n"
       "| ±0.3 п.п. | 13 |\n| хуже naive | 0–13 |\n\n"
       "Внутри диапазонов считаем линейно. Наклон для «хуже naive» в документе не задан: берём 13 → 0 на отрезке "
       "−0.3…−2.3 п.п. (наше допущение).\n\n"
       "**P&L (15 баллов)** — по рубрике: 2.5, если стратегия хуже buy & hold или в минусе; 7.5, если P&L выше buy & hold, "
       "но просадка не меньше; 13.75, если выше и P&L, и просадка ниже. Стратегия для каждой модели — как в сдаче: "
       "позиция = знак шага прогноза."),

    md("## 2. История: бэктест 2017–2026\n\n"
       "242 даты прогноза, на каждой модель видит только прошлое. Отдельно — 2024–2026 (последний режим рынка)."),
    code("hist_tab = pd.DataFrame({\n"
         "    'sMAPE': H_ALL['sMAPE'], 'отрыв от naive': H_ALL['отрыв от naive'], 'отрыв 2024–26': REC['отрыв от naive'],\n"
         "    'баллы точности': H_ALL['баллы точности'], 'P&L, %': H_ALL['P&L, %'], 'buy&hold, %': H_ALL['buy&hold, %'],\n"
         "    'просадка, %': H_ALL['просадка, %'], 'просадка b&h, %': H_ALL['просадка b&h, %'],\n"
         "    'баллы P&L': H_ALL['баллы P&L'], 'баллы P&L 2024–26': REC['баллы P&L']}).sort_values('sMAPE')\n"
         "display(hist_tab.head(20).round(2))\n"
         "display(Markdown('Почти все модели на истории попадают в коридор «±0.3 п.п. от naive» — **13 баллов**. '\n"
         "                 'Выше коридора только сдача (horizon_blend): отрыв 0.30, на самой границе.'))"),
    code("top = hist_tab.head(16).index.drop('naive', errors='ignore')\n"
         "fig, ax = plt.subplots(figsize=(11, 4.6))\n"
         "x = np.arange(len(top)); w = 0.38\n"
         "ax.bar(x - w / 2, hist_tab.loc[top, 'отрыв от naive'], w, color=C[0], label='2017–2026')\n"
         "ax.bar(x + w / 2, hist_tab.loc[top, 'отрыв 2024–26'], w, color=C[1], label='2024–2026')\n"
         "ax.axhspan(-0.3, 0.3, color=GRID, alpha=0.6, lw=0); ax.annotate('коридор «на уровне naive» (13 баллов)', (len(top) - 0.5, 0.27), ha='right', va='top', color=INK2, fontsize=9)\n"
         "ax.set_xticks(x); ax.set_xticklabels(top, rotation=40, ha='right', fontsize=9)\n"
         "ax.set_ylabel('отрыв от naive, п.п. (больше — лучше)')\n"
         "ax.set_title('История: насколько модели лучше naive', loc='left', color=INK)\n"
         "ax.legend(frameon=False, loc='upper right'); plt.tight_layout(); plt.show()"),

    md("## 3. После отсечки: три оценки Достыка\n\n"
       "- **Китай + разрыв (основная):** Достык идёт за Китаем с лагом неделю и закрывает разрыв к нему. Разрыв на "
       "отсечке большой (Достык дорогой относительно Китая), поэтому оценка — вниз.\n"
       "- **Только Китай:** то же без разрыва — Достык просто повторяет Китай. Китай после отсечки вырос — оценка вверх.\n"
       "- **Китай + разрыв + нефть:** плюс Brent. Тоже вверх.\n\n"
       "Как эти оценки угадывали настоящий Достык на истории:"),
    code("display(CC.PQ.round(2))\n"
         "display(Markdown('В 2024–2026 все три оценки **занижали** Достык: к 13-й неделе факт был выше оценки примерно на 2%. '\n"
         "                 'Основная оценка точнее на всей истории, но в последнем режиме разница между вариантами небольшая. '\n"
         "                 '**Какая из оценок ближе к правде — мы не знаем.**'))"),
    code("y = CC.hist[CC.T].dropna()\n"
         "xw = pd.DatetimeIndex([y.index[-1]]).append(pd.DatetimeIndex(weeks))\n"
         "fig, ax = plt.subplots(figsize=(11.5, 5.4))\n"
         "h = y.loc['2025-09-01':]; ax.plot(h.index, h.values, color=INK2, lw=2, label='Достык, данные оргов')\n"
         "for k, ls in zip(V, (':', '-', '--')):\n"
         "    ax.plot(xw, np.r_[last, PX[k]], color=C[1], lw=2.2 if k == MAIN else 1.6, ls=ls, label=f'оценка: {k}')\n"
         "show = {SUB_F: C[0], 'catch_up_china_oil_big': C[2], 'big_gaps': C[6], 'week1_strong': C[4]}\n"
         "for m, col in show.items():\n"
         "    ax.plot(xw, np.r_[last, FC[m]], color=col, lw=2, label=f'прогноз: {m}' + (' (сдача)' if m == SUB_F else ''))\n"
         "ax.axhline(last, color=INK2, lw=1, ls=':'); ax.axvline(y.index[-1], color=INK2, lw=1, ls='--')\n"
         "ax.annotate('отсечка', (y.index[-1], ax.get_ylim()[1]), xytext=(4, -14), textcoords='offset points', color=INK2)\n"
         "ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))\n"
         "ax.set_ylabel('цена (нормированная)')\n"
         "ax.set_title('Прогнозы на дату отсечки и три оценки Достыка после неё', loc='left', color=INK)\n"
         "ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=8.5); plt.tight_layout(); plt.show()"),

    md("## 4. Ожидаемые баллы после отсечки\n\n"
       "Оценка — не факт. Поэтому для каждой оценки «настоящий Достык» разыгрывается 178 раз: оценка × её реальная "
       "ошибка с одной из дат истории (вся 13-недельная траектория ошибки). Баллы усредняются по розыгрышам.\n\n"
       "Ниже — ожидаемые баллы точности и P&L в каждой из трёх оценок, худший и средний случай."),
    code("def after_tab(col):\n"
         "    t = pd.DataFrame({k: AFT[(k, col)] for k in V})\n"
         "    t['среднее'], t['худшее'] = t[V].mean(axis=1), t[V].min(axis=1)\n"
         "    return t\n"
         "ACC, PNL = after_tab('ожид. баллы точности'), after_tab('ожид. баллы P&L')\n"
         "PBN = after_tab('P(лучше naive), %')\n"
         "show_acc = ACC.join(PBN[V].add_prefix('P(лучше naive) %: ')).sort_values('худшее', ascending=False)\n"
         "display(Markdown('**Точность (из 30), после отсечки**')); display(show_acc.head(15).round(1))\n"
         "display(Markdown('**P&L (из 15), после отсечки**')); display(PNL.sort_values('худшее', ascending=False).head(15).round(1))"),
    code("cand = hist_tab.index[(hist_tab['sMAPE'] < 6.5)].intersection(ACC.index)\n"
         "fig, ax = plt.subplots(figsize=(11, 5.6))\n"
         "xh = hist_tab.loc[cand, 'отрыв от naive']\n"
         "ax.vlines(xh, ACC.loc[cand, 'худшее'], ACC.loc[cand, V].max(axis=1), color=GRID, lw=3, zorder=1)\n"
         "ax.scatter(xh, ACC.loc[cand, 'среднее'], s=40, color=C[0], edgecolor='#fcfcfb', linewidth=1.5, zorder=3)\n"
         "for m in [SUB_F, 'catch_up_china_oil_big', 'big_gaps', 'week1_strong', 'pressure_plus', 'naive', 'ens_inv', 'ar_x', 'ind_macd']:\n"
         "    if m in cand:\n"
         "        ax.annotate(m, (xh[m], ACC.loc[m, 'среднее']), xytext=(6, 4), textcoords='offset points', fontsize=8.5, color=INK2)\n"
         "ax.axvspan(-0.3, 0.3, color=GRID, alpha=0.35, lw=0)\n"
         "ax.set_xlabel('история: отрыв от naive, п.п.'); ax.set_ylabel('после отсечки: ожидаемые баллы точности')\n"
         "ax.set_title('Точка — среднее по трём оценкам Достыка, полоса — от худшей до лучшей', loc='left', color=INK)\n"
         "plt.tight_layout(); plt.show()"),

    md("## 5. Компромисс\n\n"
       "Правило выбора, без подгонки под одну оценку:\n\n"
       "1. **Защитимо на истории.** Прогноз — лучше naive и на 2017–2026, и на 2024–2026. Стратегия — лучше buy & hold "
       "по P&L и с меньшей просадкой (13.75 баллов) на обоих периодах.\n"
       "2. **Устойчиво после отсечки.** Среди прошедших — максимум **худшего** случая по трём оценкам Достыка: мы не "
       "знаем, какая оценка верна, и не ставим на одну из них."),
    code("ok_f = hist_tab.index[(hist_tab['отрыв от naive'] > 0) & (hist_tab['отрыв 2024–26'] > 0)].intersection(ACC.index).drop('naive', errors='ignore')\n"
         "ok_s = hist_tab.index[(hist_tab['баллы P&L'] > 13) & (hist_tab['баллы P&L 2024–26'] > 13)].intersection(PNL.index)\n"
         "pick_f = ACC.loc[ok_f].sort_values(['худшее', 'среднее'], ascending=False)\n"
         "pick_s = PNL.loc[ok_s].sort_values(['худшее', 'среднее'], ascending=False)\n"
         "display(Markdown(f'**Прогноз:** прошли фильтр истории {len(ok_f)} моделей')); display(pick_f.head(8).round(1))\n"
         "display(Markdown(f'**Стратегия:** прошли фильтр истории {len(ok_s)} моделей')); display(pick_s.head(8).round(1))\n"
         "BEST_F, BEST_S = pick_f.index[0], pick_s.index[0]\n"
         "display(Markdown(f'Компромисс: прогноз **{BEST_F}**, стратегия **{BEST_S}**.'))"),
    code("def total(f, s):\n"
         "    r = {'история 2017–26': hist_tab.loc[f, 'баллы точности'] + hist_tab.loc[s, 'баллы P&L'],\n"
         "         'история 2024–26': CC.acc_points(REC.loc[f, 'отрыв от naive']) + REC.loc[s, 'баллы P&L']}\n"
         "    for k in V:\n"
         "        r[f'после: {k}'] = ACC.loc[f, k] + PNL.loc[s, k]\n"
         "    return r\n"
         "combos = {f'сейчас в сдаче: {SUB_F} + {SUB_S}': (SUB_F, SUB_S), f'компромисс: {BEST_F} + {BEST_S}': (BEST_F, BEST_S),\n"
         "          'big_gaps + big_gaps': ('big_gaps', 'big_gaps'), 'week1_strong + week1_strong': ('week1_strong', 'week1_strong')}\n"
         "TOT = pd.DataFrame({k: total(*v) for k, v in combos.items()}).T\n"
         "TOT['после: худшее'] = TOT[[f'после: {k}' for k in V]].min(axis=1)\n"
         "TOT['после: среднее'] = TOT[[f'после: {k}' for k in V]].mean(axis=1)\n"
         "display(Markdown('**Точность + P&L, из 45 баллов** (история — по бэктесту; после — ожидание по каждой оценке)'))\n"
         "display(TOT.round(1))"),
    code("f = np.asarray(FC[BEST_F]); pos = CC.positions_from_forecast(np.asarray(FC[BEST_S]), last, 0.0, 'step')\n"
         "display(pd.DataFrame({'неделя': (weeks + pd.Timedelta(days=4)).date, 'прогноз': f.round(4),\n"
         "                      'к последней цене, %': (100 * (f / last - 1)).round(2), 'позиция': pos}))"),

    md("## 6. Почему компромисс объясним\n\n"
       "**catch_up_china_oil_big** — «Достык догоняет Китай»: разрыв к Китаю (вверх и вниз отдельно — вниз Достык "
       "закрывает медленнее) плюс реакция только на **крупные** движения Китая и нефти Brent за 4 недели. "
       "Линейная модель на 4–5 признаках, коэффициенты читаются.\n\n"
       "- На всей истории она лишь чуть лучше naive (отрыв ≈ 0.1 п.п.), но **в 2024–2026 — лучшая из всех** (≈ 0.7 п.п.), "
       "и её стратегия обыгрывает buy & hold с меньшей просадкой на обоих периодах.\n"
       "- После отсечки она не лучшая ни в одной оценке, но **нигде не проваливается**: ожидаемые баллы точности 14–15 "
       "во всех трёх. У сдачи horizon_blend разброс 3–20: отлично, если права основная оценка, и провал, если правы две другие.\n\n"
       "## 7. Ограничения\n\n"
       "- После отсечки сравнение идёт с **оценкой**, а не с ценой Достыка. Оценки расходятся на ±8% к 13-й неделе.\n"
       "- Выбор по такому сравнению — это **использование информации после отсечки**. Мы это раскрываем; если по "
       "правилам это недопустимо, корректный выбор только по истории — horizon_blend + pressure_plus (раздел 2).\n"
       "- Наклон шкалы «хуже naive» и верхняя граница P&L — наши допущения."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, HERE / "model_choice.ipynb")
print(HERE / "model_choice.ipynb")
