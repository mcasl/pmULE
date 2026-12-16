"""Comparación de lo escrito en una casilla con la solución."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

from .ficha import Casilla

VACIAS = ("", "_")


def normaliza(texto: str) -> str:
    """Texto comparable: sin espacios, coma decimal como punto, números sin ceros sobrantes, minúsculas."""
    t = texto.strip().replace(",", ".")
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
        return "mal"
    aceptados = {normaliza(casilla.esperado), *(normaliza(a) for a in casilla.alternativas)}
    return "ok" if normaliza(escrito) in aceptados else "mal"
