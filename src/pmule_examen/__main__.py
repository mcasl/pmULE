"""Línea de comandos: ``python -m pmule_examen <orden> ...`` (se ejecuta desde ``src/``)."""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pmule_examen", description="Generación y corrección de exámenes en hoja cuadriculada.")
    sub = ap.add_subparsers(dest="orden", required=True)
    g = sub.add_parser("generar", help="enunciado, solución y hoja de respuestas desde una ficha")
    g.add_argument("ficha", type=Path)
    g.add_argument("--salida", type=Path, required=True)
    g.add_argument("--lyx", action="store_true", help="compila los PDF con LyX")
    a = ap.parse_args(argv)
    if a.orden == "generar":
        from .generar import genera_examen
        r = genera_examen(a.ficha, a.salida, lyx=a.lyx)
        print("enunciado:", r["enunciado"])
        print("solución: ", r["solucion"])
        for aviso in r["avisos"]:
            print("aviso:", aviso)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
