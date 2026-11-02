#!/bin/bash
# Baterías de pmULE en legio2 con los tres motores. Uso (en legio2): srun -p gvisResearch -c 4 --mem=8G bash tests_legio2.sh
cd ~/repos/pmULE/src || exit 1
PY=~/repos/pmULE/.venv/bin/python
$PY -c "import pytest, pmule_rs; print('pytest', pytest.__version__)" || exit 1
for modo in 0 auto force; do
  PMULE_RS=$modo $PY -m pytest . -q -p no:cacheprovider --ignore=tests_ejercicios > ~/tests_rs_$modo.txt 2>&1
  echo "modo $modo: $(tail -1 ~/tests_rs_$modo.txt)"
done
PMULE_RS_PATH=/nonexistent $PY -m pytest ../rust/tests -q -p no:cacheprovider > ~/tests_rs_oraculo.txt 2>&1
echo "oraculo + lags (rust/tests): $(tail -1 ~/tests_rs_oraculo.txt)"
echo TESTS_FIN
