#!/bin/bash
# Compila la rueda pmule_rs en legio2 e instala en los dos venv. Uso (en legio2): bash rueda_legio2.sh
set -e
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
cd ~/repos/pmULE/rust
rm -rf dist
maturin build --release --offline --interpreter python3 -o dist 2>&1 | tail -5
for V in ~/repos/pmULE/.venv ~/repos/proyecto_rutas/.venv; do
  python3 -m pip --python $V/bin/python install -q --force-reinstall --no-deps dist/*.whl 2>&1 | tail -2
  $V/bin/python -c "import pmule_rs; print('$V', pmule_rs.__file__)"
done
echo BUILD_OK
