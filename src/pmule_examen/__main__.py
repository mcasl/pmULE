"""Línea de comandos: ``python -m pmule_examen <orden> ...`` (se ejecuta desde ``src/``).

Flujo: generar -> (escanear y transcribir) -> evaluar -> corregir -> puntuar -> informes. Contratos de ficheros en ``lote.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _imprime(avisos: list[str]) -> None:
    for a in avisos:
        print("aviso:", a)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pmule_examen", description="Generación y corrección de exámenes en hoja cuadriculada.")
    sub = ap.add_subparsers(dest="orden", required=True)

    g = sub.add_parser("generar", help="enunciado, solución y hoja de respuestas desde una ficha")
    g.add_argument("ficha", type=Path)
    g.add_argument("--salida", type=Path, required=True)
    g.add_argument("--lyx", action="store_true", help="compila los PDF con LyX")

    e = sub.add_parser("evaluar", help="compara lo leído de cada hoja con la solución y rellena esperado y estado")
    e.add_argument("ficha", type=Path)
    e.add_argument("leido", type=Path, help="TSV: alumno_n alumno casilla respuesta")
    e.add_argument("--salida", type=Path, required=True, help="respuestas.tsv")

    c = sub.add_parser("corregir", help="círculos rojos en las casillas incorrectas de cada escaneo")
    c.add_argument("ficha", type=Path)
    c.add_argument("respuestas", type=Path)
    c.add_argument("--pdf", type=Path, required=True, help="PDF del examen generado (la última página es la hoja de respuestas)")
    c.add_argument("--escaneos", type=Path, required=True)
    c.add_argument("--salida", type=Path, required=True)
    c.add_argument("--alumnos", type=int, nargs="*", help="solo estos números de alumno")

    p = sub.add_parser("puntuar", help="puntos por pregunta y nota; con --dibujar, también la mini tabla en cada hoja")
    p.add_argument("ficha", type=Path)
    p.add_argument("respuestas", type=Path)
    p.add_argument("--ajustes", type=Path)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--dibujar", action="store_true")
    p.add_argument("--pdf", type=Path)
    p.add_argument("--escaneos", type=Path)
    p.add_argument("--corregidas", type=Path)

    i = sub.add_parser("informes", help="rúbrica pública y carga de notas para Moodle")
    i.add_argument("ficha", type=Path)
    i.add_argument("--puntuaciones", type=Path, required=True)
    i.add_argument("--alumnos", type=Path, help="CSV n,nombre,apellidos,id,correo")
    i.add_argument("--salida", type=Path, required=True)

    a = ap.parse_args(argv)
    from .ficha import carga_ficha

    if a.orden == "generar":
        from .generar import genera_examen
        r = genera_examen(a.ficha, a.salida, lyx=a.lyx)
        print("enunciado:", r["enunciado"])
        print("solución: ", r["solucion"])
        _imprime(r["avisos"])
        return 0

    ficha = carga_ficha(a.ficha)
    a_salida = Path(a.salida)
    if a.orden == "evaluar":
        from .lote import evalua_tsv
        _imprime(evalua_tsv(ficha, a.leido, a_salida))
        return 0
    if a.orden == "corregir":
        from .corregir import corrige_lote
        from .escaneo import rasteriza_plantilla
        _imprime(corrige_lote(ficha, rasteriza_plantilla(a.pdf), a.escaneos, a.respuestas, a_salida, a.alumnos))
        return 0
    if a.orden == "puntuar":
        from .informes import escribe_notas, escribe_puntuaciones
        from .lote import dibuja_lote, puntua_tsv
        a_salida.mkdir(parents=True, exist_ok=True)
        filas = puntua_tsv(ficha, a.respuestas, a.ajustes)
        escribe_puntuaciones(a_salida / "puntuaciones.tsv", ficha, filas)
        escribe_notas(a_salida / "notas.tsv", filas)
        if a.dibujar:
            if not (a.pdf and a.escaneos and a.corregidas):
                ap.error("--dibujar necesita --pdf, --escaneos y --corregidas")
            from .escaneo import rasteriza_plantilla
            _imprime(dibuja_lote(ficha, rasteriza_plantilla(a.pdf), a.escaneos, a.corregidas, filas, a_salida / "puntuadas"))
        return 0
    if a.orden == "informes":
        from .informes import escribe_carga_moodle, escribe_rubrica_publica
        from .lote import carga_moodle_filas
        a_salida.mkdir(parents=True, exist_ok=True)
        escribe_rubrica_publica(ficha, a_salida / "rubrica_publica.md")
        if a.alumnos:
            filas, avisos = carga_moodle_filas(a.puntuaciones, a.alumnos)
            escribe_carga_moodle(a_salida / "carga_moodle.csv", ficha, filas)
            _imprime(avisos)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
