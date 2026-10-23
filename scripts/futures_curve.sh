#!/usr/bin/env bash
# Кривая фьючерсов DCE на ПВХ: скачать и проверить бэктестом, помогает ли наклон кривой.
#
#   bash scripts/futures_curve.sh          # Sina: контракты с V1903 (торги с 2018 года), ~3–5 мин
#   bash scripts/futures_curve.sh dce      # сайт DCE: кривая с 2015 года, долго (запрос на каждый день);
#                                          # можно прервать и запустить снова — докачает с последнего месяца.
#                                          # Сайт закрыт антибот-защитой (HTTP 412) — скорее всего, не скачается
#   SKIP_FETCH=1 bash scripts/futures_curve.sh   # только бэктест по уже скачанному файлу
#
# Кривая -> data/external/dce_pvc_futures.csv (models.futures_curve), в панели появляется ряд DCE_V_TS13.
# Результаты сравнения -> outputs/curve/, основные outputs/ (и веса стека для сдачи) не трогаются.
# Главный контракт V0 не перекачивается (--skip-main): он уже в data/external/dce_pvc_main.csv.
set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${1:-sina}"
PY="${PYTHON:-python}"

if [[ -z "${SKIP_FETCH:-}" ]]; then
  "$PY" run.py fetch-futures --source "$SOURCE" --skip-main
fi

if [[ ! -s data/external/dce_pvc_futures.csv ]]; then
  echo "ВНИМАНИЕ: нет data/external/dce_pvc_futures.csv — drv_ts, drv_dce_ts и futures_drift будут пропущены" >&2
fi

# Те же отсечки, что в основном бэктесте. У Sina кривая с мая 2018: до этого признак пустой и drv_ts = naive.
FIRST="2018-01-01"

# drv_ts      — только наклон кривой;  drv_dce_ts — главный контракт + наклон (сравнить с driver_ridge);
# futures_drift — цена цели, сдвинутая по кривой без обучения (beta = 1).
"$PY" -W ignore run.py backtest --outputs outputs/curve --first-origin "$FIRST" \
  --models naive,theta,driver_ridge,drv_ts,drv_dce_ts,futures_drift

echo
echo "Если drv_dce_ts устойчиво лучше driver_ridge (smape, beats_naive_share, dm_p_vs_naive):"
echo "  1) config.yaml: models.driver_model.levels: [DCE_V_TS13]"
echo "  2) python run.py backtest && python run.py forecast   # пересчитать стек и файлы для сдачи"
