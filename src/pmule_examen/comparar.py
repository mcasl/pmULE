"""Comparación de lo escrito en una casilla con la solución."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

from .ficha import Casilla, Ficha

VACIAS = ("", "_")


def normaliza(texto: str) -> str:
    """Texto comparable: sin espacios, coma decimal como punto, números sin ceros sobrantes, minúsculas."""
    t = texto.strip().replace(",", ".").replace("–", "-").replace("—", "-")
    try:
        d = Decimal(t)
    except InvalidOperation:
        return t.lower()
    if d == 0:
        return "0"
    s = format(d.normalize(), "f")
    return s


def estado_casilla(respuesta: str, casilla: Casilla) -> str:
    """'ok', 'mal', 'ignorada' (la solución va en blanco) o 'duda' (ilegible, marcada con '?')."""
    escrito = respuesta.strip()
    if casilla.esperado is None:
        return "ignorada"
    if escrito == "?":
        return "duda"
    if escrito in VACIAS:
        return "ok" if "" in casilla.alternativas else "mal"
    aceptados = {normaliza(casilla.esperado), *(normaliza(a) for a in casilla.alternativas)}
    return "ok" if normaliza(escrito) in aceptados else "mal"


def estados_alumno(ficha: Ficha, respuestas: dict[str, str]) -> dict[str, str]:
    """Estado de todas las casillas de la ficha para las respuestas de un alumno (id -> texto; ausente = en blanco).

    En las tablas con `distintas = true` una respuesta ya dada en una casilla anterior de la misma tabla no vuelve
    a contar (por ejemplo, repetir el mismo camino crítico cuenta como uno).
    """
    estados = {i: estado_casilla(respuestas.get(i, ""), c) for i, c in ficha.casillas.items()}
    for t in ficha.tablas:
        if not t.get("distintas"):
            continue
        vistas: set[str] = set()
        for i, c in ficha.casillas.items():
            if c.grupo != t["nombre"] or estados[i] != "ok":
                continue
            clave = normaliza(respuestas.get(i, ""))
            if clave in vistas:
                estados[i] = "mal"
            vistas.add(clave)
    return estados
