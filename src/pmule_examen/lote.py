"""Entrada y salida por lotes (TSV de respuestas, ajustes, lista de alumnos) para las órdenes de la línea de comandos.

Contratos (todos con tabuladores, salvo la lista de alumnos, que es CSV):
- lectura (entrada de ``evaluar``): ``alumno_n  alumno  casilla  respuesta`` («_» o vacío = en blanco, «?» = ilegible).
- ``respuestas.tsv`` (salida de ``evaluar``): ``alumno_n  alumno  casilla  respuesta  esperado  estado``.
- ``ajustes_manuales.tsv``: ``n  pregunta  valor  motivo``; el valor manda sobre el criterio de esa pregunta.
- lista de alumnos: ``n,nombre,apellidos,id,correo`` (la aporta quien corrige; no se versiona).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from .comparar import estados_alumno
from .corregir import lee_estados
from .ficha import Ficha
from .puntuar import Resultado, puntua_alumno


def evalua_tsv(ficha: Ficha, entrada: Path, salida: Path) -> list[str]:
    """Compara lo leído con la solución y escribe ``respuestas.tsv`` (todas las casillas de cada alumno). Devuelve los avisos."""
    leidas: dict[int, dict[str, str]] = defaultdict(dict)
    nombres: dict[int, str] = {}
    avisos: list[str] = []
    with open(entrada, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = int(r["alumno_n"])
            nombres[n] = r["alumno"]
            if r["casilla"] not in ficha.casillas:
                avisos.append(f"alumno {n}: casilla desconocida {r['casilla']!r}; se ignora")
                continue
            leidas[n][r["casilla"]] = r["respuesta"].strip()
    with open(salida, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["alumno_n", "alumno", "casilla", "respuesta", "esperado", "estado"])
        for n in sorted(nombres):
            estados = estados_alumno(ficha, leidas[n])
            for i, c in ficha.casillas.items():
                w.writerow([n, nombres[n], i, leidas[n].get(i) or "_", c.esperado if c.esperado is not None else "_", estados[i]])
    return avisos


def lee_ajustes(ruta: Path | None) -> dict[tuple[int, str], float]:
    if not ruta or not Path(ruta).exists():
        return {}
    with open(ruta, encoding="utf-8", newline="") as f:
        return {(int(r["n"]), r["pregunta"]): float(r["valor"]) for r in csv.DictReader(f, delimiter="\t")}


def puntua_tsv(ficha: Ficha, respuestas: Path, ajustes: Path | None = None) -> list[tuple[int, str, Resultado]]:
    estados, nombres = lee_estados(respuestas)
    aj = lee_ajustes(ajustes)
    filas = []
    for n in sorted(estados):
        propios = {p: v for (m, p), v in aj.items() if m == n}
        filas.append((n, nombres[n], puntua_alumno(ficha, estados[n], propios)))
    return filas


def lee_alumnos(ruta: Path) -> dict[int, tuple[str, str, str, str]]:
    with open(ruta, encoding="utf-8", newline="") as f:
        return {int(r["n"]): (r["nombre"], r["apellidos"], r["id"], r["correo"]) for r in csv.DictReader(f)}


def carga_moodle_filas(puntuaciones: Path, alumnos: Path) -> tuple[list[tuple[str, str, str, str, Decimal]], list[str]]:
    """Filas (nombre, apellidos, id, correo, nota) en el orden de la lista de alumnos, y avisos de los que no tienen nota."""
    with open(puntuaciones, encoding="utf-8", newline="") as f:
        notas = {int(r["n"]): Decimal(r["nota"]) for r in csv.DictReader(f, delimiter="\t")}
    filas, avisos = [], []
    for n, (nombre, apellidos, ident, correo) in sorted(lee_alumnos(alumnos).items()):
        if n in notas:
            filas.append((nombre, apellidos, ident, correo, notas[n]))
        else:
            avisos.append(f"alumno {n} ({nombre} {apellidos}): no tiene puntuación; no va a la carga")
    return filas, avisos


def dibuja_lote(ficha: Ficha, plantilla, escaneos: Path, corregidas: Path, filas, salida: Path) -> list[str]:
    """Copia de ``corregidas`` con la mini tabla de puntos y la nota. Registra sobre el escaneo original."""
    import cv2

    from .informes import dibuja_puntuacion

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    avisos: list[str] = []
    for n, alumno, r in filas:
        originales = sorted(Path(escaneos).glob(f"{n}-*.png"))
        if not originales:
            avisos.append(f"alumno {n} ({alumno}): sin escaneo; no se dibuja")
            continue
        base_ruta = Path(corregidas) / originales[0].name
        base = cv2.imread(str(base_ruta if base_ruta.exists() else originales[0]))
        img, av = dibuja_puntuacion(base, r, ficha, plantilla, original=cv2.imread(str(originales[0])))
        cv2.imwrite(str(salida / originales[0].name), img)
        avisos += [f"alumno {n}: {a}" for a in av]
    return avisos
