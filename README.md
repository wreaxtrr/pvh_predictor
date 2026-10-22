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
| `python run.py fetch-futures` | фьючерсы DCE на ПВХ (нужен `pip install akshare`) | `data/external/dce_pvc_futures.csv` |

Общие флаги: `--synthetic`, `--target S082`, `--origin 2025-07-28`, `--config path.yaml`.
С `--synthetic` всё пишется в `outputs/synthetic/`, чтобы прогноз по синтетике не уехал в сдачу.

## Модели

| Имя | Что это |
|---|---|
| `naive`, `drift`, `snaive` | последнее значение; линия по всей истории; сезонное случайное блуждание |
| `ses`, `holt`, `holt_log`, `holt_damped`, `theta` | экспоненциальное сглаживание и Theta (statsmodels); `holt` — в уровнях, как бенчмарк оргов |
| `comb` | среднее naive + holt_damped + theta в логарифмах |
| `ridge_direct`, `lgbm_direct` | direct-модели на лог-доходностях: своя модель на горизонт, признаки — лаги цели и драйверов, z-score спредов, сезонность; `models.pool` — «глобальная» модель на нескольких рядах ПВХ |
| `futures_drift` | последняя цена × наклон фьючерсной кривой DCE на дату отсечки |
| `ensemble` | взвешенный ансамбль из `config.yaml`; вес ML-членов затухает с горизонтом (`fade`) |

Добавить модель: класс с `predict(ctx) -> np.ndarray` (или `_forecast` для `SeriesForecaster`)
в `src/pvh/models/`, строка в `_FACTORIES` в `src/pvh/models/__init__.py`, имя — в `backtest.models`.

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
  models/              naive/ETS/Theta, direct ML, ансамбль, реестр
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
