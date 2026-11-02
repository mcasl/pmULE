#!/bin/zsh
# Batería rápida de pmULE (sin cuadernos) con cada motor: PMULE_RS=0 | auto | force. Resultados en /tmp/suite_<modo>.txt
cd "$(dirname "$0")/../../src" || exit 1
for modo in 0 auto force; do
  PMULE_RS=$modo PYTHONPATH=${PMULE_RS_PATH:-/tmp/pmule_rs_wheel} ../.venv/bin/python -m pytest . -q -p no:cacheprovider --ignore=tests_ejercicios > /tmp/suite_$modo.txt 2>&1
  echo "modo $modo: $(tail -1 /tmp/suite_$modo.txt)" >> /tmp/suite_resumen.txt
done
echo FIN >> /tmp/suite_resumen.txt
