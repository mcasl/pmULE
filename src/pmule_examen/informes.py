"""Salidas de la puntuación: TSV de puntos y notas, CSV de carga en Moodle, rúbrica pública y la mini tabla dibujada en la hoja.

Nada de lo que escribe este módulo debe versionarse: llevan nombres de alumnos (ver ``.gitignore``).
"""
from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path
from typing import Iterable

from .ficha import Ficha, Regla
from .puntuar import Resultado

ROJO = (0, 0, 200)             # BGR
NARANJA = (0, 140, 255)        # puntuación que depende de una casilla dudosa
CMPX = 300 / 2.54


def fmt(v: float | Decimal) -> str:
    """Número con coma decimal y sin ceros sobrantes: 2 -> '2', 1.5 -> '1,5'."""
    v = float(v)
    return (str(int(v)) if v == int(v) else str(v)).replace(".", ",")


def texto_nota(r: Resultado, maximo: float) -> str:
    """Texto de la casilla CALIFICACIÓN: «total/máximo = nota»."""
    return f"{fmt(r.total)}/{fmt(maximo)} = {str(r.nota).replace('.', ',')}"


def escribe_puntuaciones(ruta: Path, ficha: Ficha, filas: Iterable[tuple[int, str, Resultado]]) -> None:
    ids = [p.id for p in ficha.preguntas]
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\t".join(["n", "alumno", *ids, "nota"]) + "\n")
        for n, alumno, r in sorted(filas, key=lambda x: x[0]):
            f.write("\t".join([str(n), alumno, *(str(r.puntos[i]) for i in ids), str(r.nota)]) + "\n")


def escribe_notas(ruta: Path, filas: Iterable[tuple[int, str, Resultado]]) -> None:
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("n\talumno\ttotal\tnota\n")
        for n, alumno, r in sorted(filas, key=lambda x: x[0]):
            f.write(f"{n}\t{alumno}\t{Decimal(str(r.total))}\t{r.nota}\n")


def escribe_carga_moodle(ruta: Path, ficha: Ficha, filas: Iterable[tuple[str, str, str, str, Decimal | str]]) -> None:
    """CSV para «Subir calificaciones» de Moodle. ``filas``: (nombre, apellidos, id, correo, nota); la lista de alumnos la pone quien llama."""
    tarea = ficha.examen.get("moodle_tarea", "Calificación examen")
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Nombre", "Apellido(s)", "Número de ID", "Dirección de correo", f"Tarea:{tarea}"])
        for nombre, apellidos, ident, correo, nota in filas:
            w.writerow([nombre, apellidos, ident, correo, str(nota)])


def _describe(r: Regla) -> str:
    n = len(r.casillas)
    if r.tipo == "todo_o_nada":
        return f"{fmt(r.pts[0])} si las {n} casillas son correctas; 0 si hay cualquier error."
    if r.tipo == "por_casilla":
        return f"{fmt(r.pts[0])} por cada casilla correcta ({n} casillas)."
    if r.tipo == "escala_errores":
        partes = [f"{k} error{'es' if k != 1 else ''}: {fmt(p)}" for k, p in enumerate(r.pts[:-1])]
        return f"Sobre {n} casillas — " + "; ".join(partes) + f"; {len(r.pts) - 1} o más: {fmt(r.pts[-1])}."
    return (f"Sobre {n} casillas, por columnas — 0 errores: {fmt(r.pts[0])}; 1 error: {fmt(r.pts[1])}; varios errores, "
            f"ninguna columna con más de uno: {fmt(r.pts[2])}; alguna columna con 2 o más: {fmt(r.pts[3])}.")


def escribe_rubrica_publica(ficha: Ficha, ruta: Path) -> None:
    """Rúbrica para los alumnos, generada de las reglas de la ficha."""
    n = ficha.nota
    total = sum(p.maximo for p in ficha.preguntas)
    lineas = [f"# Criterios de corrección — {ficha.examen.get('titulo', ficha.examen.get('id', 'examen'))}", "",
              "Cada casilla se compara con la solución (la coma y el punto decimales son equivalentes). Una casilla en blanco "
              "donde la solución tiene un valor cuenta como error.", ""]
    for p in ficha.preguntas:
        lineas.append(f"## {p.id.upper()} (máximo {fmt(p.maximo)})")
        lineas += [f"- {_describe(r)}" for r in p.reglas]
        lineas.append("")
    lineas.append(f"## Calificación\n\nTotal = suma de las preguntas (máximo {fmt(total)}). "
                  f"Nota sobre {n.escala} = total × {n.escala} / {fmt(n.maximo)}, redondeada a {n.decimales} "
                  f"decimal{'es' if n.decimales != 1 else ''} (las mitades hacia arriba).")
    Path(ruta).write_text("\n".join(lineas) + "\n", encoding="utf-8")


def _fuente(size: int):
    from PIL import ImageFont
    for ruta in ("/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(ruta, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def dibuja_puntuacion(imagen, resultado: Resultado, ficha: Ficha, plantilla, original=None):
    """Dibuja la mini tabla de puntos por pregunta (rojo; naranja si la puntuación depende de una casilla dudosa) y la nota
    en la casilla CALIFICACIÓN, sobre ``imagen`` (BGR). El registro se calcula sobre ``original`` si se da (el escaneo sin círculos).

    Devuelve (imagen nueva, avisos). Las posiciones salen de ``mini_tabla_cm``, ``zona_mini_tabla_cm``, ``caja_nota_cm`` y
    ``zona_nota_cm`` de la ficha (cm sobre la hoja; ``mini_tabla_cm`` = x, y, ancho, paso, alto de cabecera, alto del valor).
    """
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    from .escaneo import refina, registra

    ex = ficha.examen
    h, w = imagen.shape[:2]
    ref = imagen if original is None else original
    H, _, ls = registra(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), plantilla)
    lw = cv2.warpPerspective(ls, H, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    avisos: list[str] = []

    tx, ty, tw, paso, hh, hv = ex["mini_tabla_cm"]
    hg, ccg = refina(H, lw, tuple(ex["zona_mini_tabla_cm"]), plantilla)
    if ccg < 0.6:
        avisos.append(f"ajuste local débil en la mini tabla ({ccg:.2f})")
    normal = Image.new("L", (w, h), 0)
    dudosa = Image.new("L", (w, h), 0)
    d, do = ImageDraw.Draw(normal), ImageDraw.Draw(dudosa)
    f_h, f_v = _fuente(30), _fuente(66)
    for k, p in enumerate(ficha.preguntas):
        x0, y0 = tx * CMPX, (ty + paso * k) * CMPX
        x1, y1 = x0 + tw * CMPX, y0 + (hh + hv) * CMPX
        ym = y0 + hh * CMPX
        d.rectangle([x0, y0, x1, y1], outline=255, width=4)
        d.line([x0, ym, x1, ym], fill=255, width=4)
        d.text(((x0 + x1) / 2, (y0 + ym) / 2), p.id.upper(), font=f_h, fill=255, anchor="mm")
        (do if p.id in resultado.dudosas else d).text(((x0 + x1) / 2, (ym + y1) / 2 + 2), fmt(resultado.puntos[p.id]),
                                                      font=f_v, fill=255, anchor="mm")
    res = imagen.astype(np.float32)
    for capa, color in ((normal, ROJO), (dudosa, NARANJA)):
        m = cv2.warpPerspective(np.array(capa), hg, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
        res = res * (1 - m) + np.array(color, np.float32) * m
    gx0, gx1 = int((tx - 0.1) * CMPX), int((tx + tw + 0.1) * CMPX)
    gy0, gy1 = int((ty - 0.1) * CMPX), int((ty + paso * len(ficha.preguntas)) * CMPX)
    g = cv2.cvtColor(cv2.warpPerspective(ref, hg, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
    if (g[gy0:gy1, gx0:gx1] < 140).sum() > 40:
        avisos.append("hay tinta del alumno en el hueco de la mini tabla")

    caja = ex.get("caja_nota_cm")
    if caja:
        hn, ccn = refina(H, lw, tuple(ex["zona_nota_cm"]), plantilla)
        if ccn < 0.6:
            avisos.append(f"ajuste local débil en la casilla de calificación ({ccn:.2f})")
        x0, y0, x1, y1 = (v * CMPX for v in caja)
        capa = Image.new("L", (w, h), 0)
        dn = ImageDraw.Draw(capa)
        texto, size = texto_nota(resultado, ficha.nota.maximo), 50
        f = _fuente(size)
        while dn.textlength(texto, font=f) > (x1 - x0) - 40 and size > 20:
            size -= 2
            f = _fuente(size)
        dn.text(((x0 + x1) / 2, (y0 + y1) / 2), texto, font=f, fill=255, anchor="mm")
        m = cv2.warpPerspective(np.array(capa), hn, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
        res = res * (1 - m) + np.array(ROJO, np.float32) * m
        gn = cv2.cvtColor(cv2.warpPerspective(ref, hn, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        if (gn[int(y0) + 12:int(y1) - 12, int(x0) + 12:int(x1) - 12] < 140).sum() > 40:
            avisos.append("hay tinta del alumno en la casilla de calificación")
    return np.clip(res, 0, 255).astype(np.uint8), avisos
