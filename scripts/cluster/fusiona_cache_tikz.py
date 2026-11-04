#!/usr/bin/env python3
"""Mantenimiento de la caché de fotogramas TikZ en un único fichero SQLite (solo librería estándar).

La caché (``PMULE_TIKZ_CACHE=…/tikz.sqlite``, ver ``pmule._CacheTikzSqlite``) guarda una fila por
fotograma: ``fotogramas(clave TEXT PRIMARY KEY, svg BLOB)`` con el SVG comprimido con gzip. En el clúster
cada tarea del array escribe sus fotogramas nuevos en su propio ``nuevas/<job>_<tarea>.sqlite`` (sin
escritores concurrentes sobre Ceph) y este script los vuelca después al principal.

Uso:
    fusiona_cache_tikz.py fusiona PRINCIPAL NUEVAS_DIR   # vuelca nuevas/*.sqlite y los borra
    fusiona_cache_tikz.py importa PRINCIPAL CARPETA      # importa una carpeta de ``<clave>.svg.gz``
    fusiona_cache_tikz.py info PRINCIPAL                 # nº de fotogramas y tamaño
Añadir más es siempre ``INSERT OR IGNORE``: se puede repetir cualquier operación sin riesgo.
El esquema debe coincidir con ``_CacheTikzSqlite.TABLA`` de ``src/pmule.py``."""
import sqlite3
import sys
from pathlib import Path

TABLA = "CREATE TABLE IF NOT EXISTS fotogramas (clave TEXT PRIMARY KEY, svg BLOB NOT NULL) WITHOUT ROWID"


def _abre(principal) -> sqlite3.Connection:
    principal = Path(principal)
    principal.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(principal, timeout=120)
    con.execute(TABLA)
    con.commit()
    return con


def fusiona(principal, nuevas_dir, borrar=True) -> int:
    """Vuelca cada ``nuevas_dir/*.sqlite`` en ``principal``; devuelve las filas añadidas.
    Un fichero que falla no se borra y no impide los demás."""
    ficheros = sorted(Path(nuevas_dir).glob("*.sqlite")) if Path(nuevas_dir).is_dir() else []
    if not ficheros:
        return 0
    con = _abre(principal)
    total = 0
    try:
        for f in ficheros:
            try:
                con.execute("ATTACH DATABASE ? AS n", (str(f),))
                try:
                    antes = con.total_changes
                    con.execute("INSERT OR IGNORE INTO fotogramas SELECT clave, svg FROM n.fotogramas")
                    con.commit()
                    total += con.total_changes - antes
                finally:
                    con.execute("DETACH DATABASE n")
            except sqlite3.Error as e:
                con.rollback()
                print(f"aviso: no se pudo fusionar {f.name}: {e}", file=sys.stderr)
                continue
            if borrar:
                f.unlink()
    finally:
        con.close()
    return total


def importa(principal, carpeta, lote=1000) -> int:
    """Importa los ``<clave>.svg.gz`` de ``carpeta`` (los ficheros ya son gzip); devuelve las filas añadidas."""
    con = _abre(principal)
    total = 0
    try:
        pendientes = []
        for p in Path(carpeta).glob("*.svg.gz"):
            pendientes.append((p.name[:-len(".svg.gz")], p.read_bytes()))
            if len(pendientes) >= lote:
                antes = con.total_changes
                con.executemany("INSERT OR IGNORE INTO fotogramas VALUES (?, ?)", pendientes)
                con.commit()
                total += con.total_changes - antes
                pendientes = []
        if pendientes:
            antes = con.total_changes
            con.executemany("INSERT OR IGNORE INTO fotogramas VALUES (?, ?)", pendientes)
            con.commit()
            total += con.total_changes - antes
    finally:
        con.close()
    return total


def info(principal) -> str:
    con = _abre(principal)
    try:
        n, = con.execute("SELECT count(*) FROM fotogramas").fetchone()
    finally:
        con.close()
    return f"{n} fotogramas, {Path(principal).stat().st_size / 1e6:.1f} MB"


def main(argv) -> int:
    if len(argv) >= 4 and argv[1] == "fusiona":
        print(f"fusionados {fusiona(argv[2], argv[3])} fotogramas nuevos; {info(argv[2])}")
    elif len(argv) >= 4 and argv[1] == "importa":
        print(f"importados {importa(argv[2], argv[3])} fotogramas nuevos; {info(argv[2])}")
    elif len(argv) >= 3 and argv[1] == "info":
        print(info(argv[2]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
