"""Puntuación de un alumno a partir de los estados de sus casillas y de las reglas de la ficha."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from .ficha import Ficha, Pregunta, Regla


@dataclass(frozen=True)
class Resultado:
    puntos: dict[str, float]            # pregunta -> puntos (con las dudas como correctas y los ajustes manuales)
    dudosas: frozenset[str]             # preguntas cuya nota cambia según se lea una casilla dudosa
    total: float
    nota: Decimal


def _errores(regla: Regla, estados: dict[str, str], dudas_como: str) -> list[str]:
    malas = []
    for c in regla.casillas:
        e = estados.get(c, "mal")                       # casilla sin fila = en blanco = error
        if e == "duda":
            e = dudas_como
        if e == "mal":
            malas.append(c)
    return malas


def _aplica(regla: Regla, estados: dict[str, str], dudas_como: str) -> float:
    malas = _errores(regla, estados, dudas_como)
    n = len(malas)
    if regla.tipo == "todo_o_nada":
        return regla.pts[0] if n == 0 else 0.0
    if regla.tipo == "por_casilla":
        ignoradas = sum(1 for c in regla.casillas if estados.get(c) == "ignorada")
        return regla.pts[0] * (len(regla.casillas) - ignoradas - n)
    if regla.tipo == "escala_errores":
        return regla.pts[min(n, len(regla.pts) - 1)]
    if regla.tipo == "escala_columnas":
        por_columna = Counter(c.rsplit(".", 1)[-1] for c in malas)
        if n == 0:
            return regla.pts[0]
        if n == 1:
            return regla.pts[1]
        return regla.pts[2] if max(por_columna.values()) < 2 else regla.pts[3]
    raise ValueError(f"tipo de regla desconocido: {regla.tipo}")


def puntua_pregunta(p: Pregunta, estados: dict[str, str], dudas_como: str = "ok") -> float:
    total = sum(Decimal(str(_aplica(r, estados, dudas_como))) for r in p.reglas)
    return float(total)


def redondea_nota(total: float, maximo: float, escala: int, decimales: int) -> Decimal:
    bruta = Decimal(str(total)) * escala / Decimal(str(maximo))
    return bruta.quantize(Decimal(1).scaleb(-decimales), rounding=ROUND_HALF_UP)


def puntua_alumno(ficha: Ficha, estados: dict[str, str], ajustes: dict[str, float] | None = None) -> Resultado:
    ajustes = ajustes or {}
    puntos: dict[str, float] = {}
    dudosas = set()
    for p in ficha.preguntas:
        ok = puntua_pregunta(p, estados, "ok")
        if p.id in ajustes:
            puntos[p.id] = float(ajustes[p.id])
            continue
        puntos[p.id] = ok
        if puntua_pregunta(p, estados, "mal") != ok:
            dudosas.add(p.id)
    total = float(sum(Decimal(str(v)) for v in puntos.values()))
    nota = redondea_nota(total, ficha.nota.maximo, ficha.nota.escala, ficha.nota.decimales)
    return Resultado(puntos=puntos, dudosas=frozenset(dudosas), total=total, nota=nota)
