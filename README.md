# Прогноз цены ПВХ — хакатон АО «Росхим»

Прогноз недельной цены ПВХ (по умолчанию S019, PVC CFR Shanghai) на 52 недели вперёд от даты отсечки,
стратегия «прогноз → позиция → P&L», дашборд для защиты.

Принцип: **честный rolling-origin бэктест → устойчивый ансамбль простых моделей → ML-поправка
на коротких горизонтах**. Ориентиры оргов на их holdout: Holt 4.41, naive 5.67, AR+экзогенные 6.92, drift 8.83 (sMAPE, %).

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; на Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# опционально — нейросеть Chronos-2 (torch под CPU, веса ~0.5 ГБ):
# pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-nn.txt

python run.py demo-data            # синтетика в формате оргов — пайплайн работает без настоящих данных
python run.py backtest --synthetic
python run.py forecast --synthetic
streamlit run app/dashboard.py
pytest
```

Без `--synthetic` все команды работают на настоящих данных из `data/`.

## Когда придут данные — чеклист

1. Разложить архив оргов как есть: `data/pvc_predictors_long.csv`, `data/series_catalog.csv`,
   `templates/forecast_template.csv`, `templates/strategy_template.csv`, `starter/`.
   Если есть только `.xlsb` — положить в `data/`, загрузчик прочитает его через `pyxlsb`.
2. `python run.py catalog` — сверить наши series_id с `data/series_catalog.csv`.
3. **Что такое origin.** У нас: неделя `origin` известна целиком, прогноз на `origin + 7·h`, h = 1..52.
   `forecast` предупредит, если даты в шаблоне оргов не совпадают — тогда поправить `config.yaml`.
4. **Месячные ряды.** Посмотреть, чем они датированы. Если среднее за месяц стоит 1-м числом —
   это заглядывание в будущее, такие ряды надо сдвигать на конец месяца + лаг публикации.
5. `python run.py backtest` → лидерборд в `outputs/backtest_summary.csv`.
6. Если в данных есть недели после отсечки (демо-режим): `python run.py holdout` и сверить
   naive/holt с цифрами оргов (5.67 / 4.41). Совпало — значит, метрику и недели считаем как они.
7. `python run.py leadlag` → какие ряды опережают цель → обновить `models.drivers` в `config.yaml`.
8. Сравнить наш `naive` с `starter/baseline.py` оргов.

## Команды

| Команда | Что делает | Результат |
|---|---|---|
| `python run.py demo-data` | синтетический датасет | `data/synthetic/` |
| `python run.py catalog` | ряды: частота, период, число наблюдений | `outputs/catalog.csv` |
| `python run.py backtest [--models a,b] [--step 4]` | rolling-origin бэктест, лидерборд, интервалы | `outputs/backtest_*.csv`, `outputs/intervals_*.csv` |
| `python run.py holdout` | оценка после боевой отсечки (если данные есть) | в консоль |
| `python run.py forecast [--model ensemble]` | боевой прогноз + файлы для сдачи | `outputs/submission/forecast.csv`, `strategy.csv` |
| `python run.py leadlag` | какие ряды опережают цель | `outputs/leadlag.csv` |
| `python run.py fetch-futures [--source sina\|dce] [--skip-main]` | фьючерсы DCE на ПВХ: главный контракт V0 и кривая (нужен `akshare`) | `data/external/dce_pvc_main.csv`, `data/external/dce_pvc_futures.csv` |
| `python run.py fetch-external [--only cbr,sina,sina_foreign,jin10,eastmoney,eastmoney_d,nbs,ppi]` | валюты, энергия, фьючерсы Китая, макро Китая (нужен `akshare`) | `data/external/external_long.csv` |
| `bash scripts/futures_curve.sh [dce]` | скачать кривую и сравнить модели с наклоном кривой | `outputs/curve/` |

Общие флаги: `--synthetic`, `--target S082`, `--origin 2025-07-28`, `--config path.yaml`, `--outputs outputs/exp1`.
С `--synthetic` всё пишется в `outputs/synthetic/`, чтобы прогноз по синтетике не уехал в сдачу.

## Модели

| Имя | Что это |
|---|---|
| `naive`, `drift`, `snaive` | последнее значение; линия по всей истории; сезонное случайное блуждание |
| `ses`, `holt`, `holt_log`, `holt_damped`, `theta` | экспоненциальное сглаживание и Theta (statsmodels); `holt` — в уровнях, как бенчмарк оргов |
| `comb` | среднее naive + holt_damped + theta в логарифмах |
| `ridge_direct`, `lgbm_direct` | direct-модели на лог-доходностях: своя модель на горизонт, признаки — лаги цели и драйверов, z-score спредов, сезонность; `models.pool` — «глобальная» модель на нескольких рядах ПВХ |
| `futures_drift` | последняя цена × наклон фьючерсной кривой DCE на дату отсечки |
| `driver_ridge` | naive + сжатая поправка от драйверов: своя ridge на каждый горизонт по доходностям главного контракта DCE за 1/2/4 недели (`models.driver_model`); варианты для абляции — `models.driver_variants` |
| `ensemble` | взвешенный ансамбль из `config.yaml`; вес ML-членов затухает с горизонтом (`fade`) |
| `stack` | naive × exp(Σ w·log(член/naive)), 0 ≤ w ≤ 1: веса минимизируют \|лог-ошибку\| на бэктесте по корзинам горизонтов (`stack` в конфиге). В бэктесте веса учатся только на прошлых отсечках; боевые — `outputs/stack_weights.csv` |
| `chronos2`, `chronos2_uni` | предобученная нейросеть Chronos-2 (Amazon, 2025) без дообучения: история цели и драйверов (`models.chronos`: DCE + открытый интерес / только цель) подаётся в контекст, прогноз — медиана. Опционально (`requirements-nn.txt`), в основной бэктест не входит: 5.80 против naive 5.79 и driver_ridge 5.66 — разбор в `notebooks/05_chronos.ipynb` |

Добавить модель: класс с `predict(ctx) -> np.ndarray` (или `_forecast` для `SeriesForecaster`)
в `src/pvh/models/`, строка в `_FACTORIES` в `src/pvh/models/__init__.py`, имя — в `backtest.models`.

## Внешние данные

Оргкомитет разрешил внешние данные (с указанием источников). Используем:

| Ряд в панели | Что это | Источник |
|---|---|---|
| `DCE_V`, `DCE_V_OI` | фьючерс на ПВХ Даляньской товарной биржи (DCE), главный контракт V0: закрытие и открытый интерес, последний торговый день недели | Sina Finance через [akshare](https://github.com/akfamily/akshare) (`futures_main_sina`) |
| `DCE_V_TS13` | наклон фьючерсной кривой V на 13 недель (МНК по контрактам в пределах года) | Sina (`futures_zh_daily_sina`, контракты с V1903 — торги с 2018 года) через akshare; сайт DCE (`get_futures_daily`, с 2009) закрыт антибот-защитой |
| `X_USDCNY`, `X_USDINR`, `X_EURUSD`, `X_USDRUB`, `X_USDKZT` | курсы юаня, рупии, рубля и тенге к доллару, доллары за евро — официальные курсы, кроссы через рубль | [ЦБ РФ](https://www.cbr.ru/development/SXML/) (R01375, R01270, R01239, R01235, R01335) |
| `X_BRENT`, `X_GAS_NG` | нефть Brent (ICE) и газ Henry Hub (NYMEX), ближний фьючерс, с 2016 года | Sina через akshare (`futures_foreign_hist`: OIL, NG). FRED с российских IP не отвечает |
| `X_FUT_*` | главные контракты: кокс, коксующийся уголь, ферросилиций, метанол, каустическая сода, PP, LLDPE, этиленгликоль, арматура, стекло | Sina через akshare (`futures_main_sina`) |
| `X_PMI_NBS`, `X_PMI_CX`, `X_PPI_YOY`, `X_M2_YOY`, `X_EXP_YOY`, `X_IP_YOY` (+ `_CONS` — консенсус-прогноз) | макро Китая по дате публикации | [jin10](https://datacenter.jin10.com) через akshare (`macro_china_*_yearly` и др.) |
| `X_RE_CLIMATE` | индекс деловой активности в недвижимости Китая (国房景气指数); даты релиза нет — считаем известным через 25 дней после конца месяца | Eastmoney через akshare (`macro_china_real_estate`) |
| `X_BUILD_MAT` | индекс цен стройматериалов (建材指数), ежедневно | Eastmoney через akshare (`macro_china_construction_index`) |
| `X_RE_STARTS`, `X_RE_COMPLETED`, `X_RE_SALES`, `X_RE_INVEST` | недвижимость Китая: новое строительство, ввод, продажи (площадь), инвестиции — помесячный рост % г/г из накопленных с начала года | Национальное бюро статистики Китая ([data.stats.gov.cn](https://data.stats.gov.cn)) через akshare (`macro_china_nbs_nation`); даты релиза нет — считаем известным через 20 дней после конца месяца (NBS публикует около 15–17 числа) |
| `X_CEMENT`, `X_GLASS_OUT`, `X_REBAR_OUT`, `X_PLASTIC_OUT`, `X_CAUSTIC_OUT` | выпуск цемента, плоского стекла, арматуры, пластмассовых изделий, каустической соды, % г/г | NBS через akshare, так же +20 дней |
| `X_PVC_SPOT`, `X_PVC_BASIS`, `X_SH_SPOT`, `X_SH_BASIS`, `X_J_SPOT` | спот ПВХ, каустической соды и кокса в Китае и базис (спот / главный контракт − 1, %), последний торговый день недели | 生意社 [100ppi.com](https://www.100ppi.com) через akshare (`futures_spot_price`) |

Внешние ряды попадают в недельную панель по дате торгов и обрезаются по отсечке так же, как данные оргов
(тест `test_futures_weekly_value_ignores_later_trades`). Макро — по дате **публикации**, а не по месяцу, к которому
относится значение: в неделю отсечки попадает только то, что уже вышло (тесты в `tests/test_external.py`).

## Защита от утечек (за них дисквалификация)

- Модель получает `Context.history = panel.loc[:origin]` — будущего в объекте просто нет.
- Тест `test_panel_slice_equals_point_in_time_cut`: срез недельной панели == панель, собранная только из данных по дату отсечки.
- Тест `test_future_does_not_change_forecast`: портим все данные после отсечки — прогноз каждой модели обязан не измениться. **Новую модель добавляйте в `FAST_MODELS` этого теста.**
- Бэктест идёт только по истории до боевой отсечки; holdout — отдельная команда.
- Внешние данные: на каждой дате — срез по дату публикации (см. `external/futures.py`).
- ИИ не используем как источник знаний о рынке после 2025-07-28: у LLM знания тянутся в 2026 год.

## Что сдаём

| Пункт ТЗ | Где |
|---|---|
| 1. Прогноз `week_start,horizon,forecast` | `outputs/submission/forecast.csv` (`python run.py forecast`) |
| 2. Код, воспроизводимый с нуля | этот репозиторий; `outputs/run_meta.json` — коммит, конфиг, md5 данных |
| 3. README | этот файл |
| 4. Отчёт 1–2 стр. | `docs/report.md` (TODO) |
| 5. Презентация 5 мин | TODO |
| 6. Стратегия `week_start,position` | `outputs/submission/strategy.csv` |
| 7. Демо (трек C) | `streamlit run app/dashboard.py` |

## Структура

```
config.yaml            параметры прогона
run.py                 CLI
src/pvh/
  data.py              загрузка, Excel-даты, series_id, недельная панель, отсечка
  features.py          признаки (только прошлое)
  models/              naive/ETS/Theta, direct ML, ансамбль, Chronos-2 (foundation.py), реестр
  backtest.py          rolling origin, метрики по датам, лидерборд
  metrics.py           sMAPE, горизонты 1/4/13, P&L
  strategy.py          прогноз → позиции
  intervals.py         интервалы по ошибкам бэктеста
  leadlag.py           поиск опережающих рядов
  scenarios.py         «что если» по эластичности к драйверу
  external/futures.py  фьючерсы DCE на ПВХ
  synthetic.py         синтетика в формате оргов
app/dashboard.py       Streamlit-дашборд
tests/                 метрики, утечки, сквозной прогон
docs/IDEAS.md          идеи и приоритеты
```

## Использование ИИ

ИИ-ассистенты разрешены регламентом. Каркас репозитория написан с помощью Claude; каждая часть
проверена тестами и разобрана командой. ИИ используется для кода, а не как источник прогноза.
