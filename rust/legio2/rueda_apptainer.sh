#!/bin/bash
# Compila la rueda pmule_rs en legio2 dentro de un SIF (imagen oficial de maturin, manylinux2014),
# sin ~/.cargo ni ~/.rustup en Ceph: crates vendorizados en un único tar, target y fuentes en el
# disco local del nodo. A Ceph sólo llegan el SIF, el tar y la rueda.
#
# Uso (en legio2):
#   bash rueda_apptainer.sh vendor     # nodo de acceso (red): genera ~/contenedores/pmule-vendor.tar
#   bash rueda_apptainer.sh build      # dentro de un nodo (srun): compila y deja la rueda en rust/dist/
#   bash rueda_apptainer.sh instala    # descomprime la rueda en los venv (sin pip)
#   bash rueda_apptainer.sh todo       # vendor (si falta o cambió Cargo.lock) + srun build + instala
set -euo pipefail
SIF=${SIF:-$HOME/contenedores/pmule-build.sif}
VEND=${VEND:-$HOME/contenedores/pmule-vendor.tar}
RUST=${RUST:-$HOME/repos/pmULE/rust}
PY=/opt/python/cp312-cp312/bin/python
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/tmp}
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-/tmp/apt_cache_$USER}

vendor() {
  local W; W=$(mktemp -d /tmp/pmule_vend.XXXXXX)
  mkdir -p "$W/src"
  cp "$RUST/Cargo.toml" "$RUST/Cargo.lock" "$RUST/pyproject.toml" "$W/src/" 2>/dev/null || cp "$RUST/Cargo.toml" "$RUST/Cargo.lock" "$W/src/"
  cp -r "$RUST/src" "$W/src/src"
  apptainer exec --bind "$W:/w" --pwd /w/src "$SIF" sh -c 'RUSTUP_HOME=/root/.rustup CARGO_HOME=/w/ch cargo vendor --locked /w/vendor >/dev/null'
  tar -C "$W" -cf "$VEND" vendor
  sha256sum "$RUST/Cargo.lock" | cut -d' ' -f1 > "$VEND.lock"
  rm -rf "$W"
  echo "vendor OK: $(ls -l "$VEND" | awk '{print $5}') bytes"
}

build() {
  local W; W=$(mktemp -d "${TMPDIR:-/tmp}/pmule_build.XXXXXX")
  trap "rm -rf '$W'" EXIT
  mkdir -p "$W/src/.cargo"
  cp "$RUST/Cargo.toml" "$RUST/Cargo.lock" "$RUST/pyproject.toml" "$W/src/"
  cp -r "$RUST/src" "$W/src/src"
  tar -C "$W" -xf "$VEND"
  cat > "$W/src/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "vendored-sources"
[source.vendored-sources]
directory = "/w/vendor"
EOF
  mkdir -p "$W/out" "$RUST/dist"
  apptainer exec --bind "$W:/w" --pwd /w/src "$SIF" sh -c \
    "RUSTUP_HOME=/root/.rustup CARGO_HOME=/w/ch CARGO_TARGET_DIR=/w/target maturin build --release --offline --locked --interpreter $PY -o /w/out 2>&1 | tail -6"
  rm -f "$RUST"/dist/*.whl
  cp "$W"/out/*.whl "$RUST/dist/"
  ls -l "$RUST/dist"
}

instala() {
  local WHL; WHL=$(ls "$RUST"/dist/*.whl | head -1)
  for V in ~/repos/pmULE/.venv ~/repos/proyecto_rutas/.venv; do
    local SP; SP=$(ls -d "$V"/lib/python*/site-packages)
    rm -rf "$SP"/pmule_rs*
    python3 -m zipfile -e "$WHL" "$SP"
    "$V/bin/python" -c "import pmule_rs; print('$V', pmule_rs.__file__)"
  done
}

case "${1:-todo}" in
  vendor)  vendor ;;
  build)   build ;;
  instala) instala ;;
  todo)
    if [ ! -f "$VEND" ] || [ "$(sha256sum "$RUST/Cargo.lock" | cut -d' ' -f1)" != "$(cat "$VEND.lock" 2>/dev/null)" ]; then vendor; fi
    srun -p gvisResearch -c 4 --time=00:30:00 bash "$0" build
    instala ;;
  *) echo "uso: $0 vendor|build|instala|todo"; exit 1 ;;
esac
echo APPTAINER_OK
