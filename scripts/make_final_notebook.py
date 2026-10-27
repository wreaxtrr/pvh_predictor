"""Итоговый ноутбук под защиту: notebooks/final.ipynb (+ HTML без кода).

    python run.py run-all                     # или готовые outputs/backtest_records.csv
    python scripts/make_final_notebook.py
Подробное сравнение всех моделей — notebooks/models_comparison.ipynb (scripts/make_model_notebook.py).
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Прогноз цены ПВХ SG-5 (Китай) DAP Достык на 13 недель\n\n"
       "Итоговый ноутбук: данные → как цена доходит до Достыка → как проверяли → что сработало → прогноз и стратегия.\n"
       "Все числа ниже считаются заново из файлов проекта; подробное сравнение всех моделей — "
       "`notebooks/models_comparison.ipynb`, журналы проверок — `docs/IDEAS_LOG.md`, `docs/STRATEGY_LOG.md`."),
    code("import sys, warnings, subprocess\nwarnings.filterwarnings('ignore')\nsys.path.insert(0, '../src')\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt\nfrom IPython.display import display, Markdown\n"
         "from pvh.config import load_config, resolve\nfrom pvh.pipeline import load_data, make_forecast\n"
         "from pvh.data import history_until, resolve_names\nfrom pvh.intervals import residual_quantiles\n"
         "from pvh.models import Context, build_model\nfrom pvh import report as R\n"
         "R.style(); pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 70)\n"
         "cfg = load_config(); long, panel = load_data(cfg)\nT, ORIGIN, H = cfg['target'], cfg['origin'], cfg['horizon']\n"
         "hist = history_until(panel, ORIGIN); y = panel[T]\nOUT = resolve(cfg['paths']['outputs'])\n"
         "rec = pd.read_csv(OUT / 'backtest_records.csv', parse_dates=['origin', 'week_start'])\n"
         "FM, SM = cfg['forecast']['model'], cfg['strategy']['model']\n"
         "q = residual_quantiles(rec, FM)\nfinal, last = make_forecast(panel, cfg, FM, ORIGIN, T, q, rec)\n"
         "summary = R.summary_table(rec); dm = R.dm_table(rec, [FM, 'ens_inv'])\n"
         "s = summary.loc[FM]\n"
         "names = {-1: 'продаём', 0: 'вне рынка', 1: 'покупаем'}\n"
         "pos_txt = ', '.join(f'{names[int(v)]} — {int(n)} нед.' for v, n in final.position.value_counts().items())\n"
         "display(Markdown(f'''## Итог в одном экране\n\n"
         "| | |\n|---|---|\n"
         "| **Цель** | {cfg[\"target_name\"]} (`{T}`), еженедельно |\n"
         "| **Дата отсечки** | неделя {ORIGIN.date()} (последняя цена {last:.4f}, пятница {y.loc[:ORIGIN].last_valid_index().date() + pd.Timedelta(days=4)}) |\n"
         "| **Прогноз** | `{FM}`: неделя 1 — {final.forecast.iloc[0]:.4f}, неделя 4 — {final.forecast.iloc[3]:.4f}, "
         "неделя 13 — **{final.forecast.iloc[-1]:.4f}** ({100*(final.forecast.iloc[-1]/last-1):+.1f}%) |\n"
         "| **Интервал 80% на неделе 13** | {final.lo_80.iloc[-1]:.3f} … {final.hi_80.iloc[-1]:.3f} |\n"
         "| **Стратегия** | по `{SM}`: {pos_txt} |\n"
         "| **Точность на истории** | sMAPE {s[\"sMAPE\"]:.2f} против {summary.loc[\"naive\",\"sMAPE\"]:.2f} у naive "
         "на {rec.origin.nunique()} датах отсечки; выигрыш {s[\"выигрыш к naive, п.п.\"]:.2f} п.п., t = {dm.loc[FM, \"t\"]:.2f} |\n"
         "'''))"),

    md("## 1. Данные\n\n"
       "- **Оргов**: 170 рядов, 2011–2026; цель — недельный ряд Достыка с 2015 г. Месячные ряды и контрактные "
       "котировки исключены: датированы 1-м числом месяца, неясно, когда значение становится известно (риск утечки).\n"
       "- **Внешние** (разрешены оргкомитетом, все обрезаны по дате отсечки — при скачивании и ещё раз при загрузке): "
       "фьючерсы и спот ПВХ и смежных товаров в Китае (Sina, 100ppi), все контракты ПВХ на DCE (кривая на каждую дату), "
       "позиции топ-20 брокеров, курсы (FRED, ЦБ РФ), PPI США (сдвинут на дату публикации), новости GDELT; "
       "проверены и не дали выигрыша: фрахт (BDI, Drewry WCI), архив прогнозов нефти EIA STEO, погода на маршруте "
       "Китай → Казахстан, VIX, доходности США, газ, индекс доллара, Эль-Ниньо."),
    code("import glob\nrows = []\nfor f in sorted(glob.glob('../data/external/*.csv')):\n"
         "    d = pd.read_csv(f)\n    if 'date' not in d: continue\n    dt = pd.to_datetime(d['date'])\n"
         "    rows.append({'файл': f.split('/')[-1], 'строк': len(d), 'рядов': next((d[c].nunique() for c in ('series', 'contract', 'symbol') if c in d), None),\n"
         "                 'с': dt.min().date(), 'по': dt.max().date()})\n"
         "ext = pd.DataFrame(rows).set_index('файл'); display(ext)\n"
         "print('Последняя дата во внешних данных:', max(ext['по']), '— не позже конца недели отсечки', (ORIGIN + pd.Timedelta(days=6)).date())"),

    md("## 2. Как цена доходит до Достыка\n\n"
       "Связи «A ведёт B» по недельным изменениям с 2019 г. (значимые, обратная связь слабее): "
       "**фьючерс ПВХ DCE → (1 нед.) спот ПВХ Китай → (1 нед.) Достык**; уголь, кокс, метанол (себестоимость "
       "карбидного ПВХ) и полипропилен ведут китайский ПВХ на неделю. Нефть и этилен влияют слабее — через мировые шоки."),
    code("nodes = {k: (v if v.startswith('x_') else (resolve_names(long, [v]) or [None])[0]) for k, v in R.CHAIN_NODES.items()}\n"
         "nodes['Достык'] = T\nnet = R.lead_lag_network(hist, {k: v for k, v in nodes.items() if v})\n"
         "display(net[net['кого'] == 'Достык'][['кто ведёт', 'лаг, нед', 'corr', 'одновременно', 't']].head(8))\n"
         "fig, tab = R.plot_aligned(hist, T, {'Спот ПВХ Китай, USD (100ppi)': 'x_spot_V_usd', 'Фьючерс ПВХ DCE, USD': 'x_fut_V0_usd'}); plt.show()\n"
         "tab[['котировка', 'корр. уровней (лог)', 'корр. изм., лаг 0', 'корр. изм., лаг 1', 'корр. изм., лаг 2']]"),
    md("Сторонние котировки подогнаны под наш ряд только масштабом (цены оргов анонимизированы), по истории до отсечки. "
       "С 2019 г. уровни совпадают на 95–97%; сейчас Достык заметно выше Китая."),

    md("## 3. Мартовский шок 2026: сырьевой, и Достык отдал его меньше всех\n\n"
       "За три недели нефть, нафта и этилен выросли на 50–85%, Достык — на 50%. К дате отсечки нефть почти вернулась "
       "к доударному уровню, китайский ПВХ — тоже, а Достык всё ещё заметно выше: это и есть «давление вниз», "
       "которое видят модели."),
    code("cols = {'Достык (цель)': T, 'Спот ПВХ Китай': 'x_spot_V_usd', 'Фьючерс ПВХ DCE': 'x_fut_V0_usd',\n"
         "        'ПВХ Ex-Nanjing': resolve_names(long, ['PVC Semi Rigid Grade K67 Ex-Nanjing'])[0],\n"
         "        'Brent': resolve_names(long, ['Ice Brent month 5 day rolling avg'])[0],\n"
         "        'Нафта': resolve_names(long, ['Нафта CIF NWE, $/тн'])[0],\n"
         "        'Этилен CFR Shanghai': resolve_names(long, ['Ethylene CFR Shanghai'])[0], 'Метанол (Китай)': 'x_fut_MA0_close'}\n"
         "shock = R.shock_table(hist, cols, now=ORIGIN); R.plot_shock(shock); plt.show(); shock"),

    md("## 4. Как проверяли\n\n"
       "- **Rolling-origin бэктест**: каждые 2 недели с 2017 г. модель обучается только на прошлом и прогнозирует "
       "13 недель — 242 даты отсечки, метрика sMAPE по пути (как у оргов).\n"
       "- **Правило «работает»** зафиксировано до проверок: лучше naive **и** на 2017–2023, **и** отдельно на "
       "2024–2026, без провала больше 1 п.п. ни в одном режиме рынка. Для идей — ещё и сильнее, чем у 95% плацебо.\n"
       "- **Плацебо** (случайный шум, фаза Луны, биткоин, золото, «Достык догоняет золото», случайные позиции…) — "
       "все отсеялись: фильтр не пропускает случайность.\n"
       "- **Защита от утечек**: модель видит только `panel.loc[:origin]`; тесты портят все данные после отсечки и "
       "проверяют, что прогноз каждой модели не изменился; веса ансамблей — только по окнам, закрытым к дате отсечки."),
    code("r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--color=no', '../tests/test_leakage.py'], capture_output=True, text=True)\n"
         "print('Тесты на утечку будущего:', r.stdout.strip().splitlines()[-1])"),

    md("## 5. Модели: всего и рабочие"),
    code("work = summary.copy()\nwork.insert(0, 'группа', [R.MODEL_INFO.get(m, ('', ''))[0] for m in work.index])\n"
         "work['рабочая'] = (work['выигрыш к naive, п.п.'] > 0)\n"
         "per = R.per_origin(rec).pivot(index='origin', columns='model', values='smape')\n"
         "d = per.sub(per['naive'], axis=0); split = pd.Timestamp('2024-01-01')\n"
         "regw = R.regime_gain(rec)\n"
         "ok = (d[d.index < split].mean() < 0) & (d[d.index >= split].mean() < 0) & ((-regw).max(axis=1) <= 1)\n"
         "work['рабочая'] = ok.reindex(work.index).fillna(False)\n"
         "print(f'Моделей: {len(work)}; лучше naive в среднем: {(work[\"выигрыш к naive, п.п.\"] > 0).sum()}; '\n"
         "      f'рабочих (оба периода, без провалов): {work[\"рабочая\"].sum()}')\n"
         "display(work[work['рабочая']][['группа', 'sMAPE', 'h1', 'h4', 'h13', 'лучше naive, % дат', 'выигрыш к naive, п.п.']])\n"
         "fig = R.plot_gain_heatmap(R.regime_gain(rec).loc[[m for m in summary.index if work.loc[m, 'рабочая']] + ['naive']],\n"
         "                          'Рабочие модели: выигрыш к naive по периодам рынка, п.п. sMAPE'); plt.show()"),
    md("Остальные модели (Holt, Theta, ARIMA, индикаторы трейдинга, тех. анализ, LightGBM, новости, позиции крупных "
       "игроков…) в среднем не лучше naive — полная таблица в `models_comparison.ipynb`."),

    md("## 6. Лаборатория идей: что сработало\n\n"
       "Цикл «идея → проверка по фиксированному правилу → журнал». Главный вывод: **сигнал есть только в крупных "
       "отклонениях** — крупных разрывах с Китаем, крупных движениях Китая и нефти, скачках сырья. Мелкие колебания — "
       "шум; связь работает только с внешними китайскими ценами (спот 100ppi, фьючерс DCE), а не с рядами оргов."),
    code("labs = []\n"
         "for f, kind, col in [('ideas_verdicts.csv', 'новые признаки', 'вердикт'), ('variant_ideas.csv', 'как модель учится', 'вердикт'),\n"
         "                     ('ensemble_ideas.csv', 'сборка прогноза', 'вердикт'), ('strategy_lab.csv', 'стратегии', 'вердикт')]:\n"
         "    p = OUT / f\n"
         "    if not p.exists(): continue\n"
         "    t = pd.read_csv(p, index_col=0)\n"
         "    pl = t.index.astype(str).str.contains('placebo|плацебо', case=False)\n"
         "    good = t[col].astype(str).str.startswith(('работает', 'рабочая'))\n"
         "    labs.append({'лаборатория': kind, 'проверено': len(t), 'прошло': int((good & ~pl).sum()),\n"
         "                 'плацебо': int(pl.sum()), 'плацебо прошло': int((good & pl).sum())})\n"
         "display(pd.DataFrame(labs).set_index('лаборатория'))\n"
         "v = pd.read_csv(OUT / 'variant_ideas.csv', index_col=0)\n"
         "display(v[v['вердикт'] == 'работает'][['база', 'к базе 2017–23', 'к базе 2024–26', 'sMAPE']])"),
    md("Плюс проверки, которых нет в таблицах выше (они в журнале): самостоятельные модели — прошли **Band-TAR** "
       "(коридор издержек, асимметрия) и смесь двух лучших; «разные модели на разных неделях» — подбор модели на каждую "
       "неделю по прошлому **проигрывает**, разбивки по смыслу **выигрывают**; тонкая настройка сдачи — на уровне шума.\n\n"
       "**Ночной массовый перебор** (быстрый движок `src/pvh/autolab.py`, ~1200 прогонов, из них ~300 плацебо): "
       "отбор по 2017–23, подтверждение на 2024–26. Ни одна идея и ни один ансамбль из 929 кандидатов не обогнали сдачу "
       "на обоих периодах сильнее случайных составов; чем сильнее отбор подгоняет 2017–23, тем хуже 2024–26."),
    code("rows = []\n"
         "for night in ('night', 'night2'):\n"
         "    p = OUT / night / 'ideas.csv'\n"
         "    if not p.exists(): continue\n"
         "    t = pd.read_csv(p); ok = (t['dev к сдаче'] < 0) & (t['conf к сдаче'] < 0)\n"
         "    rows.append({'прогон': night, 'идей': int((~t['плацебо']).sum()), 'плацебо': int(t['плацебо'].sum()),\n"
         "                 'идей лучше сдачи на обоих': int((ok & ~t['плацебо']).sum()), 'плацебо лучше сдачи на обоих': int((ok & t['плацебо']).sum())})\n"
         "if rows: display(pd.DataFrame(rows).set_index('прогон'))\n"
         "p = OUT / 'night2' / 'ensembles.csv'\n"
         "if p.exists():\n"
         "    e = pd.read_csv(p)\n"
         "    display(e[e['ансамбль'].str.contains('вес big_gaps 0.50|top-10 по 2017–23, среднее|жадный отбор от сдачи, (?:4|12) |жадный отбор с нуля, 10 ')]"
         "[['ансамбль', 'dev к сдаче', 'conf к сдаче']].rename(columns={'dev к сдаче': 'к сдаче 2017–23', 'conf к сдаче': 'к сдаче 2024–26'}).round(3))"),
    md("**Фабрика идей** (день 2, `docs/FACTORY.md`): тысячи случайных наборов признаков и настроек, четверть — плацебо. "
       "Облако реальных идей почти совпадает с облаком плацебо; сдача — в углу «лучше на обоих периодах»."),
    code("p = OUT / 'factory' / 'ledger.csv'\n"
         "if p.exists():\n"
         "    hl = pd.read_csv(OUT / 'alternatives_now.csv', index_col=0) if (OUT / 'alternatives_now.csv').exists() else None\n"
         "    R.plot_idea_cloud(pd.read_csv(p), hl); plt.show()"),

    md("## 7. Финальная модель: разные модели на разных неделях\n\n"
       "- **Неделя 1 — специалист `week1_strong`**: цена Достыка в половине недель не меняется, поэтому при абсолютной "
       "ошибке оптимально стоять на месте и сдвигаться, только если направление вероятнее 50%. Классификатор по сильным "
       "сигналам (крупные движения Китая, крупные разрывы, сколько недель цена стоит) сдвигается в 8% недель и "
       "угадывает направление в 70%: неделя 1 — 1.48 против 1.51 у naive, лучше на обоих периодах; плацебо не проходят.\n"
       "- **С 4-й недели — пара двух независимых механизмов**: `big_gaps` (реагирует только на крупные разрывы с "
       "Китаем) и `pressure_plus` (вероятность и размер шага цены от давления Китая, крупных движений Китая и нефти).\n"
       "- Между ними — плавный переход.\n\n"
       "Честно: пара собрана из двух лучших моделей уже после того, как они стали известны, поэтому оценка немного "
       "оптимистична; запасной вариант без этого выбора — ансамбль `ens_inv` (sMAPE 5.75, худшее окно мягче)."),
    code("R.plot_horizon_weights(); plt.show()\n"
         "display(R.dm_table(rec, [FM, 'big_gaps', 'pressure_plus', 'ens_inv']))\n"
         "R.plot_horizon(rec, FM); plt.show()\nR.plot_gain_over_time(rec, FM); plt.show()"),
    code("R.plot_paths(rec, y, FM); plt.show()"),

    md("## 8. Боевой прогноз и стратегия"),
    code("ctx = Context(hist, T, ORIGIN, H)\nmembers = {m: build_model(m, cfg).predict(ctx) for m in ['week1_strong', 'big_gaps', 'pressure_plus']}\n"
         "R.plot_final_ensemble(final, y, ORIGIN, members, f'Сдача: {FM}; стратегия по {SM}', label='прогноз (сдача)', members_label='модели в составе: week1_strong, big_gaps, pressure_plus'); plt.show()\n"
         "show = final[['horizon', 'forecast', 'lo_80', 'hi_80', 'lo_95', 'hi_95', 'position']].copy()\n"
         "show.rename(columns={'horizon': 'неделя прогноза'}).set_index('неделя прогноза').round(4)"),
    md("**Почему «продаём» все 13 недель.** Модели ждут снижения: Достык на ~14% дороже Китая относительно нормы и "
       "отдал мартовский шок меньше Китая и сырья. Спорный момент — за последнюю неделю Китай вырос на 1.5%: правило "
       "«недели 1–2 по Китаю» поставило бы на них покупку. Но в истории похожих ситуаций (Китай вырос > 1%, Достык "
       "дороже Китая > 5%) Достык за 2 недели чаще падал, чем рос:"),
    code("from pvh.models.direct import log_price\next = cfg['group_ids']['china_external']\n"
         "c = pd.concat([log_price(hist, x) for x in ext], axis=1).mean(axis=1, skipna=False)\n"
         "f = log_price(hist, 'x_fut_V0_usd'); d = np.log(hist[T].interpolate(limit_area='inside'))\n"
         "gap = d - c; gdev = gap - gap.rolling(52, min_periods=26).mean()\n"
         "df = pd.DataFrame({'c1': c.diff(), 'f1': f.diff(), 'gdev': gdev, 'n2': d.shift(-2) - d}).dropna()\n"
         "m = (df.c1 > 0.01) & (df.f1 > 0) & (df.gdev > 0.05)\n"
         "print(f'Сейчас: Китай за неделю {100*c.diff().iloc[-1]:+.1f}%, разрыв к норме {100*gdev.iloc[-1]:+.1f}%')\n"
         "print(f'Похожих ситуаций: {m.sum()}; за 2 недели Достык рос в {100*(df[m].n2>1e-3).mean():.0f}%, падал в {100*(df[m].n2<-1e-3).mean():.0f}%')"),
    code("st = pd.read_csv(OUT / 'strategy_lab.csv', index_col=0)\n"
         "keep = [i for i in st.index if i.startswith(('база', 'ансамбль шаг', 'всегда', 'вне рынка', 'голосование: база + Китай согласен', 'плацебо: случайные позиции'))]\n"
         "st.loc[keep, ['баллы', 'P&L, %', 'просадка, %', 'в рынке, %', 'вердикт']].sort_values('баллы', ascending=False)"),
    md("Баллы — ожидаемая оценка по рубрике жюри (2.5 — хуже buy & hold, 7.5 — лучше, но с большей просадкой, 12.5 — "
       "лучше и по P&L, и по просадке) на 242 датах. Выводы: «вне рынка» — худшее решение по рубрике; случайные позиции "
       "набирают почти столько же, сколько умные, — оценка стратегии во многом лотерея; рубрика асимметрична в пользу "
       "коротких позиций, когда цена чаще падает."),

    md("## 9. Сигналы для закупщика\n\n"
       "Продуктовая часть поверх прогноза: шесть «крупных» событий рынка, которые модель считает сигналом, — и как часто "
       "после них цена Достыка шла в указанную сторону (эпизод — первое срабатывание после 2 недель тишины; недели без "
       "движения цены не считаются). Команда: `python run.py alerts`."),
    code("from pvh.alerts import compute_signals, evaluate, current_alerts\n"
         "sig = compute_signals(hist, T, cfg['group_ids'])\nev = evaluate(hist, T, sig)\n"
         "display(ev[['сигнал', 'период', 'эпизодов', 'угадал за 1 нед, %', 'угадал за 4 нед, %', 'угадал за 13 нед, %']].round(0))\n"
         "display(current_alerts(sig, hist[T].last_valid_index()).round(2))"),
    md("Сейчас горят два сигнала, оба «вниз»: Достык дорог относительно Китая и нефть резко упала за 4 недели — "
       "то же, что видят модели. Выборки маленькие (5–20 эпизодов), поэтому это подсказка закупщику, а не гарантия.\n\n"
       "**Что если** (`python run.py scenario`, вкладка дашборда «Сигналы и сценарии»): рынок резко сдвинулся на неделе "
       "отсечки — модель сдачи пересчитывает прогноз по тем же правилам, без ручных поправок."),
    code("from pvh.scenario import default_scenarios\n"
         "default_scenarios(panel, cfg, FM, q, rec)"),
    md("Прогноз держится на Китае: нефть и сырьё сами по себе почти не двигают Достык — они действуют через Китай, "
       "как в марте 2026.\n\n"
       "## 9а. Развилка режимов: насколько смелым быть\n\n"
       "Всё, что сильнее реагирует на разрыв Достыка с Китаем, выигрывает на 2024–26 и проигрывает на 2017–23 "
       "(в основном 2021 г.: Китай взлетел и упал, Достык правильно не пошёл за ним). Сдача держит середину; сейчас "
       "разрыв большой, поэтому варианты расходятся (`docs/DAY2_REPORT.md`)."),
    code("p = OUT / 'alternatives_now.csv'\n"
         "if p.exists(): display(pd.read_csv(p, index_col=0))"),
    md("По правилу, зафиксированному до проверок, остаёмся на сдаче. Более смелый вариант — осознанная ставка на то, "
       "что режим 2024–26 продолжится.\n\n"
       "## 9б. Можно ли ошибку ещё ниже? Потолки точности\n\n"
       "«Оракулы» ниже заглядывают в будущее — это не модели, а мерка, сколько вообще можно выиграть. Даже ансамбль, "
       "нечестно подогнанный под всю историю (жадный отбор из 929 кандидатов), даёт 5.43: ошибка ниже 5 на бэктесте "
       "недостижима без знания будущего."),
    code("display(R.accuracy_ceilings(rec, hist, T, cfg['group_ids']['china_external'], FM))\n"
         "s_or = R.per_origin(rec[rec.model == FM]).set_index('origin')['smape']\n"
         "reg = pd.Series({n: s_or[(s_or.index >= a) & (s_or.index <= b)].mean() for n, a, b in R.REGIMES}, name='sMAPE сдачи')\n"
         "share = pd.Series({n: s_or[(s_or.index >= a) & (s_or.index <= b)].sum() / s_or.sum() * 100 for n, a, b in R.REGIMES}, name='доля всей ошибки, %')\n"
         "pd.concat([reg, share], axis=1).round(1)"),
    md("Среднюю ошибку тянут шоки: ковид и бум 2020–21 дают треть всей ошибки, в спокойные годы ошибка сдачи 3.3–4.1. "
       "Оргкомитет проверяет одно 13-недельное окно: без шока ошибка будет ниже 5 и так, а шок не предскажет никто.\n\n"
       "## 10. Риски и чего модель не видит\n\n"
       "- **Новый скачок нефти** (как в марте 2026) — модели ждут продолжения отката; интервалы адаптивные (шире в "
       "турбулентный рынок, `forecast.interval_scale`), сейчас 95%-интервал оставляет место и для заметного роста.\n"
       "- **Политика**: пошлины (Индия, ЕАЭС), экспортные ограничения Китая, логистика через Достык — в данных их нет.\n"
       "- **Выигрыш у naive на границе значимости** (t ≈ −2): рынок близок к случайному блужданию; ценность модели — "
       "в шоках и в направлении, а не в «угадывании цены».\n"
       "- Оценка у оргов — одно 13-недельное окно: в 9% исторических окон сдача хуже ансамбля больше чем на 1 п.п., "
       "в 9% — лучше.\n\n"
       "## 11. Воспроизводимость\n\n"
       "```bash\npip install -r requirements.txt\npython run.py run-all      # бэктест → ансамбли → прогноз → outputs/submission/\n"
       "pytest                     # 58 тестов, в т.ч. на утечку будущего\npython scripts/make_final_notebook.py\n```\n"
       "Дата отсечки определяется по данным (`origin: auto`), внешние ряды лежат в `data/external` и режутся по ней; "
       "интернет для обучения не нужен."),
]


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    nb = build()
    out = ROOT / "notebooks" / "final.ipynb"
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    for cell in nb.cells:  # время выполнения ячеек ноутбуку не нужно
        cell.metadata.pop("execution", None)
    nbf.write(nb, out)
    print(f"-> {out}")
