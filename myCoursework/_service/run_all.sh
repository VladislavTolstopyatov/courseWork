#!/bin/bash
# Полный пайплайн: baseline -> efficientnet -> dinov2 -> оценка -> интерпретация -> устойчивость.
set -u
cd "$(dirname "$0")"
PY=../.venv/Scripts/python.exe

run_stage () {  # run_stage <имя> <аргументы...>
  local name="$1"; shift
  echo "[chain] $(date +%T) старт: $name"
  PYTHONIOENCODING=utf-8 "$PY" -I -u "$@" > "../.venv/log_${name}.txt" 2>&1
  local rc=$?
  echo "[chain] $(date +%T) ${name}: rc=${rc}"
  if [ $rc -ne 0 ]; then
    echo "[chain] ОШИБКА на этапе $name — остановка"
    tail -n 20 "../.venv/log_${name}.txt"
    exit 1
  fi
}

run_stage baseline      train.py --model baseline
run_stage efficientnet  train.py --model efficientnet
run_stage extract       extract_features.py
run_stage dinov2        train.py --model dinov2
run_stage evaluate      evaluate.py
run_stage gradcam       gradcam.py
run_stage robustness    robustness.py

echo "[chain] ВСЁ ГОТОВО $(date +%T)"
