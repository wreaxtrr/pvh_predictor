"""Общий ноутбук команды: лучшие модели Владислава и Кирилла на одном бэктесте, сочетания, выбор."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = r'''import importlib.util, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
HERE = Path.cwd()  # ноутбук запускается из research/after_cutoff
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm
from IPython.display import display, Markdown
spec = importlib.util.spec_from_file_location('team_calc', HERE / 'team_calc.py')
TC = importlib.util.module_from_spec(spec); spec.loader.exec_module(TC)   # весь расчёт: ~1 минута
HIST, AFTER, FC, PX, last, weeks = TC.HIST, TC.AFTER, TC.FC, TC.PX, TC.last, TC.weeks
V = list(PX)
BEST = 'blend: catch_up_china_oil_big + driver_ridge'
KEY = ['horizon_blend', 'catch_up_china_oil_big', 'driver_ridge', BEST, 'naive']

C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
COL = {'horizon_blend': C[0], 'catch_up_china_oil_big': C[2], 'driver_ridge': C[1], BEST: C[6],
       'blend: horizon_blend + driver_ridge': C[3], 'big_gaps': C[4], 'naive': '#52514e'}
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.edgecolor': GRID,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 2, 'font.size': 10, 'figure.dpi': 110})
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
print(f'Отсечка {TC.ORIGIN.date()}, последняя цена Достыка {last:.4f}; дат бэктеста {len(TC.sc.origins)} '
      f'({TC.sc.origins[0].date()} … {TC.sc.origins[-1].date()})')'''

cells = [
    md("# Лучшие модели команды: один бэктест, одно сравнение, один выбор\n\n"
       "Цель — ПВХ SG-5 DAP Достык, 13 недель от отсечки. Здесь собраны лучшие модели обоих участников, "
       "пересчитанные **на одних и тех же 242 датах** бэктеста (2017–2026), и их сочетания.\n\n"
       "| раздел | что |\n|---|---|\n"
       "| 1 | модели команды |\n| 2 | история: точность и баллы |\n| 3 | по горизонтам и по годам |\n"
       "| 4 | стратегия |\n| 5 | прогнозы на дату отсечки |\n| 6 | после отсечки (раскрываем) |\n"
       "| 7 | итоговая таблица и выбор |\n| 8 | прогноз выбранной модели и файл сдачи |\n| 9 | ограничения |\n\n"
       "**Раскрываем:** раздел 6 сравнивает готовые прогнозы с рынком Китая после отсечки (цены Достыка после "
       "отсечки у нас нет). Модели обучаются только на данных до отсечки. Подробности — `README.md` в этой папке."),
    code(SETUP),

    md("## 1. Модели команды\n\n"
       "| модель | автор | идея |\n|---|---|---|\n"
       "| `horizon_blend` | Владислав | неделя 1 — специалист по первой неделе, к 4-й неделе плавно переходит в среднее `big_gaps` и `pressure_plus` (сейчас в сдаче) |\n"
       "| `catch_up_china_oil_big` | Владислав | «Достык догоняет Китай»: разрыв к споту и фьючерсу Китая + только крупные (> 2σ) скачки Китая и нефти |\n"
       "| `big_gaps` | Владислав | реагирует только на крупные разрывы с Китаем (> 1.5σ) |\n"
       "| `pressure_plus` | Владислав | «давление» Китая на цену шагами + крупные движения и разрывы (стратегия в сдаче) |\n"
       "| `week1_strong` | Владислав | классификатор «изменится ли цена на 1-й неделе» |\n"
       "| `driver_ridge` | Кирилл | naive + сжатая ridge-поправка от доходностей главного контракта DCE за 1/2/4 недели, α = 3 |\n"
       "| `drv_dce_a1` | Кирилл | то же, сжатие слабее (α = 1) |\n"
       "| `blend: A + B` | команда | среднее двух прогнозов в логарифмах; два сочетания заданы заранее |\n\n"
       "Модели Кирилла перенесены из ветки kirill-dev без изменений (`src/pvh/models/drivers.py`); драйвер — "
       "тот же ряд (закрытие главного контракта DCE V0). Проверено: если испортить все данные после даты прогноза, "
       "прогноз не меняется.\n\n"
       "Бейзлайны: `naive` (планка оргов) и `holt` (их ориентир)."),

    md("## 2. История: точность и баллы\n\n"
       "Отрыв = sMAPE(naive) − sMAPE(модели), п.п., больше — лучше. 2017–2023 — период отбора, 2024–2026 — проверка. "
       "t ≈ — грубая значимость с поправкой на перекрытие соседних дат. Баллы — по новой шкале оргов "
       "(±0.3 п.п. от naive = 13 баллов)."),
    code(r'''t = HIST[['автор', 'sMAPE', 'отрыв', 'отрыв 2017–23', 'отрыв 2024–26', 't (≈)', 'лучше naive, % дат',
          'баллы точности', 'баллы точности 2024–26']].sort_values('sMAPE')
display(t.round(2))
fig, ax = plt.subplots(figsize=(11.5, 4.6))
order = t.index.drop(['naive'])
x = np.arange(len(order)); w = 0.38
ax.bar(x - w / 2, t.loc[order, 'отрыв 2017–23'], w, color=C[0], label='2017–2023 (отбор)', edgecolor=SURF)
ax.bar(x + w / 2, t.loc[order, 'отрыв 2024–26'], w, color=C[1], label='2024–2026 (проверка)', edgecolor=SURF)
ax.axhspan(-0.3, 0.3, color=GRID, alpha=0.5, lw=0)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([o.replace('blend: ', 'blend:\n') for o in order], rotation=35, ha='right', fontsize=8.5)
ax.set_ylabel('отрыв от naive, п.п.'); ax.legend(frameon=False, loc='upper right')
ax.set_title('Отрыв от naive по периодам (серая полоса — «на уровне naive»)', loc='left', color=INK)
plt.tight_layout(); plt.show()'''),
    code(r'''b = HIST.loc[BEST]
display(Markdown(
    f'**Лучшая на истории — смесь `catch_up_china_oil_big` + `driver_ridge`:** sMAPE {b["sMAPE"]:.2f} '
    f'(сдача horizon_blend {HIST.loc["horizon_blend", "sMAPE"]:.2f}, naive {HIST.loc["naive", "sMAPE"]:.2f}), '
    f'лучше naive на обоих периодах ({b["отрыв 2017–23"]:+.2f} и {b["отрыв 2024–26"]:+.2f} п.п.). '
    f'Две модели смотрят на разное — разрыв к Китаю и импульс фьючерса — и их ошибки частично гасят друг друга. '
    f'Значимость слабая (t ≈ {b["t (≈)"]:.1f}): выигрыш у naive у всех моделей небольшой.'))'''),

    md("## 3. По горизонтам и по годам"),
    code(r'''def skill_by_h(m):
    F = TC.MATS[m]; F = np.where(np.isfinite(F) & (F > 0), F, TC.NV)
    e = np.nanmean(200 * np.abs(F - TC.A) / (np.abs(F) + np.abs(TC.A)), axis=0)
    en = np.nanmean(200 * np.abs(TC.NV - TC.A) / (np.abs(TC.NV) + np.abs(TC.A)), axis=0)
    return en - e
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
for m in KEY[:-1]:
    ax[0].plot(range(1, 14), skill_by_h(m), color=COL[m], lw=2.4 if m == BEST else 1.6, marker='o', ms=3.5, label=m)
ax[0].axhline(0, color=INK2, lw=0.8); ax[0].set_xlabel('горизонт, недель'); ax[0].set_ylabel('отрыв от naive, п.п.')
ax[0].set_title('По горизонтам', loc='left', color=INK); ax[0].legend(frameon=False, fontsize=8)
yr = TC.PER_ORIGIN[KEY[:-1]].groupby(TC.PER_ORIGIN.index.year).mean()
v = yr.T.to_numpy(); lim = np.nanmax(np.abs(v))
im = ax[1].imshow(v, cmap='RdBu', norm=TwoSlopeNorm(0, -lim, lim), aspect='auto'); ax[1].grid(False)
ax[1].set_yticks(range(len(yr.columns))); ax[1].set_yticklabels([c.replace('blend: ', '') for c in yr.columns], fontsize=8)
ax[1].set_xticks(range(len(yr.index))); ax[1].set_xticklabels(yr.index, fontsize=8)
for i in range(v.shape[0]):
    for j in range(v.shape[1]):
        ax[1].text(j, i, f'{v[i, j]:+.1f}', ha='center', va='center', fontsize=7, color=INK if abs(v[i, j]) < 0.6 * lim else SURF)
ax[1].set_title('По годам: отрыв от naive (синий — лучше)', loc='left', color=INK)
plt.tight_layout(); plt.show()'''),

    md("## 4. Стратегия\n\n"
       "Два правила позиции: **step** — знак шага прогноза (у Владислава), **level** — знак прогноза относительно "
       "последней цены (у Кирилла). Баллы — по рубрике: 13.75, если P&L выше buy & hold и просадка ниже."),
    code(r'''s = HIST[['P&L step, %', 'просадка step, %', 'баллы P&L step', 'баллы P&L step 2024–26',
          'P&L level, %', 'просадка level, %', 'баллы P&L level', 'баллы P&L level 2024–26']].copy()
s.loc['buy & hold'] = [HIST['buy&hold, %'].iloc[0], HIST['просадка b&h, %'].iloc[0], np.nan, np.nan,
                       HIST['buy&hold, %'].iloc[0], HIST['просадка b&h, %'].iloc[0], np.nan, np.nan]
display(s.round(2))
display(Markdown('Правило level на истории зарабатывает больше почти у всех моделей; у выбранной смеси оба правила '
                 'дают верхний диапазон баллов на обоих периодах.'))'''),

    md("## 5. Прогнозы на дату отсечки"),
    code(r'''y = TC.hist[TC.T].dropna()
xw = pd.DatetimeIndex([y.index[-1]]).append(pd.DatetimeIndex(weeks))
fig, ax = plt.subplots(figsize=(11.5, 4.8))
yy = y.loc['2025-09-01':]; ax.plot(yy.index, yy.values, color=INK2, lw=2, label='Достык, данные оргов')
for m in KEY[:-1] + ['big_gaps']:
    ax.plot(xw, np.r_[last, FC[m]], color=COL[m], lw=2.6 if m == BEST else 1.6, label=m)
ax.axhline(last, color=INK2, lw=1, ls=':', label='naive'); ax.axvline(y.index[-1], color=INK2, lw=1, ls='--')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.set_title('Прогнозы моделей команды на 13 недель', loc='left', color=INK); ax.legend(frameon=False, loc='upper left', fontsize=8.5)
plt.tight_layout(); plt.show()
display(pd.DataFrame({m: 100 * (FC[m][[0, 3, 7, 12]] / last - 1) for m in HIST.index}, index=['неделя 1, %', 'неделя 4, %', 'неделя 8, %', 'неделя 13, %']).T.round(1))'''),

    md("## 6. После отсечки (раскрываем)\n\n"
       "Цены Достыка после отсечки у нас нет. Три оценки Достыка по реальному рынку Китая после отсечки "
       "(подробно — `dostyk_estimate.ipynb`, `model_choice.ipynb`):\n\n"
       "- **только Китай** — Достык повторяет Китай: к 13-й неделе ≈ +8%;\n"
       "- **Китай + разрыв (основная)** — плюс закрытие разрыва к Китаю: ≈ −2%;\n"
       "- **Китай + разрыв + нефть** — ≈ +7%.\n\n"
       "Для каждой оценки «настоящий Достык» разыгрывается по её реальным ошибкам на истории; в таблице — ожидаемые "
       "баллы точности (из 30) и P&L (из 15), стратегия step."),
    code(r'''st = AFTER.xs('step', level='стратегия')
ta = pd.DataFrame({k: st[(k, 'точность')] for k in V}); tp = pd.DataFrame({k: st[(k, 'P&L')] for k in V})
tot = ta + tp
out = pd.concat({'точность': ta, 'P&L': tp, 'сумма': tot}, axis=1)
out[('сумма', 'худшее')] = tot.min(axis=1); out[('сумма', 'среднее')] = tot.mean(axis=1)
display(out.sort_values(('сумма', 'худшее'), ascending=False).round(1))'''),

    md("## 7. Итоговая таблица и выбор\n\n"
       "Точность + P&L, из 45. История — по бэктесту (весь период и 2024–2026); после отсечки — худший случай из трёх "
       "оценок Достыка. Правило выбора: **лучшая сумма на истории среди моделей, которые после отсечки даже в худшей "
       "оценке Достыка не хуже naive**."),
    code(r'''board = pd.DataFrame({
    'автор': HIST['автор'],
    'история 2017–26': HIST['баллы точности'] + HIST['баллы P&L step'],
    'история 2024–26': HIST['баллы точности 2024–26'] + HIST['баллы P&L step 2024–26'],
    'после: худшее': out[('сумма', 'худшее')], 'после: среднее': out[('сумма', 'среднее')]})
NAIVE_AFTER = board.loc['naive', 'после: худшее']
board['после отсечки не хуже naive'] = board['после: худшее'] >= NAIVE_AFTER - 1e-9
board = board.sort_values(['после отсечки не хуже naive', 'история 2017–26', 'история 2024–26'], ascending=False)
display(board.round(1))
fig, ax = plt.subplots(figsize=(10, 5.4))
for m, r in board.iterrows():
    if m == 'naive':
        continue
    ax.scatter(r['история 2017–26'], r['после: худшее'], s=90 if m == BEST else 45, color=COL.get(m, '#a9a8a3'),
               edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.annotate(m.replace('blend: ', 'blend:\n'), (r['история 2017–26'], r['после: худшее']), xytext=(6, 4),
                textcoords='offset points', fontsize=8, color=INK2)
ax.set_xlim(board['история 2017–26'].min() - 1, board['история 2017–26'].max() + 5)
ax.set_xlabel('история: точность + P&L (из 45)'); ax.set_ylabel('после отсечки: худший случай (из 45)')
ax.set_title('Справа вверху — хорошо и на истории, и после отсечки', loc='left', color=INK)
plt.tight_layout(); plt.show()'''),
    code(r'''r = board.loc[BEST]
display(Markdown(
    f'**Выбор команды: `{BEST}`.**\n\n'
    f'- На истории — лучшая точность из всех моделей (sMAPE {HIST.loc[BEST, "sMAPE"]:.2f}) и лучше naive на обоих периодах; '
    f'стратегия обыгрывает buy & hold с меньшей просадкой на обоих периодах.\n'
    f'- После отсечки не хуже naive даже в худшей оценке Достыка ({r["после: худшее"]:.1f} из 45 против {NAIVE_AFTER:.1f} у naive; '
    f'у сдачи horizon_blend — {board.loc["horizon_blend", "после: худшее"]:.1f}). Одиночная catch_up_china_oil_big после отсечки '
    f'чуть надёжнее ({board.loc["catch_up_china_oil_big", "после: худшее"]:.1f}), но на истории заметно слабее '
    f'({board.loc["catch_up_china_oil_big", "история 2017–26"]:.1f} против {r["история 2017–26"]:.1f}).\n'
    f'- Объединяет две независимые идеи: разрыв Достыка к Китаю (Владислав) и импульс фьючерса DCE (Кирилл).\n'
    f'- Спорный вклад нефти в catch_up_china_oil_big (см. `catch_up_china_oil_big.ipynb`, раздел 4) в смеси '
    f'уменьшен вдвое: прогноз на 13-й неделе {100 * (FC[BEST][-1] / last - 1):+.1f}% вместо '
    f'{100 * (FC["catch_up_china_oil_big"][-1] / last - 1):+.1f}%.'))'''),

    md("## 8. Прогноз выбранной модели и файл сдачи\n\n"
       "80%-интервал — эмпирические квантили ошибок этой же смеси на бэктесте по каждому горизонту. "
       "Позиция — правило step."),
    code(r'''F = TC.MATS[BEST]; E = np.log(TC.A / F)
lo, hi = np.nanquantile(E, 0.1, axis=0), np.nanquantile(E, 0.9, axis=0)
cov = np.nanmean((E >= lo) & (E <= hi))
f = FC[BEST]; pos = TC.positions_from_forecast(f, last, 0.0, 'step')
sub = pd.DataFrame({'week_start': (weeks + pd.Timedelta(days=4)).strftime('%Y-%m-%d'), 'horizon': range(1, 14),
                    'forecast': f.round(4), 'forecast_lower': (f * np.exp(lo)).round(4),
                    'forecast_upper': (f * np.exp(hi)).round(4), 'position': pos})
fig, ax = plt.subplots(figsize=(11.5, 4.6))
yy = y.loc['2025-09-01':]; ax.plot(yy.index, yy.values, color=INK2, lw=2, label='Достык, данные оргов')
ax.fill_between(weeks, sub['forecast_lower'], sub['forecast_upper'], color=COL[BEST], alpha=0.15, lw=0, label='80%-интервал')
ax.plot(xw, np.r_[last, f], color=COL[BEST], lw=2.6, label=BEST)
ax.axhline(last, color=INK2, lw=1, ls=':'); ax.axvline(y.index[-1], color=INK2, lw=1, ls='--')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.set_title('Прогноз команды на 13 недель', loc='left', color=INK); ax.legend(frameon=False, loc='upper left')
plt.tight_layout(); plt.show()
display(Markdown(f'На истории факт внутри 80%-интервала в **{100 * cov:.0f}%** случаев (интервал оценён на тех же данных).'))
display(sub)'''),

    md("## 9. Ограничения\n\n"
       "- Выигрыш у naive у всех моделей небольшой и статистически слабый (t ≈ 1): Достык «залипает» — около половины "
       "недель цена не меняется.\n"
       "- Сочетаний проверено два, оба заданы заранее; выбор между ними сделан на тех же данных, поэтому оценка смеси "
       "слегка оптимистична.\n"
       "- Раздел 6 — сравнение с **оценками** Достыка, а не с фактом; оценки расходятся на ±8% к 13-й неделе. Выбор с "
       "учётом раздела 6 — использование информации после отсечки, мы его раскрываем.\n"
       "- **Chronos-2** (Кирилл, `notebooks/05_chronos.ipynb` в его ветке) здесь не пересчитан: нужен torch. По его бэктесту "
       "без дообучения нейросеть naive не обгоняет (5.80 против 5.79); правило «живой рынок → Chronos-2» даёт −0.11 п.п. "
       "к driver_ridge, но почти целиком на трёх эпизодах."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, HERE / "best_models.ipynb")
print(HERE / "best_models.ipynb")
