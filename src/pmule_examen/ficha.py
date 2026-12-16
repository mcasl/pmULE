"""La ficha de un examen (TOML): tablas de la hoja de respuestas, valores esperados y reglas de puntuación.

Una sola descripción de la que salen las tablas impresas, la geometría de las casillas (en cm sobre la hoja), los
valores esperados y las reglas de puntuación.
"""
from __future__ import annotations

import fnmatch
import tomllib
from dataclasses import dataclass
from pathlib import Path

TIPOS_REGLA = ("todo_o_nada", "por_casilla", "escala_errores", "escala_columnas")


class FichaInvalida(ValueError):
    """La ficha no cumple el esquema."""


@dataclass(frozen=True)
class Casilla:
    id: str
    caja_cm: tuple[float, float, float, float]      # x0, y0, x1, y1 sobre la hoja
    esperado: str | None                            # None = la casilla va en blanco en la solución
    alternativas: tuple[str, ...]
    grupo: str
    puntua: bool
    tabla: str = ""                                 # tabla de la que sale la casilla


@dataclass(frozen=True)
class Regla:
    tipo: str
    pts: tuple[float, ...]
    casillas: tuple[str, ...]
    agrupar_por: str | None = None                  # None | "ultimo" (último segmento del id, para escala_columnas)


@dataclass(frozen=True)
class Pregunta:
    id: str
    maximo: float
    reglas: tuple[Regla, ...]


@dataclass(frozen=True)
class ReglaNota:
    escala: int
    maximo: float
    decimales: int


@dataclass(frozen=True)
class Ficha:
    examen: dict
    tablas: tuple[dict, ...]
    casillas: dict[str, Casilla]
    preguntas: tuple[Pregunta, ...]
    nota: ReglaNota


def _casillas_de_tabla(t: dict, origen_hoja: tuple[float, float]) -> list[Casilla]:
    nombre = t.get("nombre")
    if not nombre:
        raise FichaInvalida("tabla sin 'nombre'")
    filas, columnas = list(t["filas"]), list(t["columnas"])
    etiquetas = bool(t.get("etiquetas_filas", True))
    cabecera = bool(t.get("cabecera", True))
    off_c, off_f = int(etiquetas), int(cabecera)
    ancho, alto = list(t["ancho_cols_cm"]), list(t["alto_filas_cm"])
    if len(ancho) != len(columnas) + off_c:
        raise FichaInvalida(f"tabla {nombre}: ancho_cols_cm tiene {len(ancho)} valores y se esperan {len(columnas) + off_c}")
    if len(alto) != len(filas) + off_f:
        raise FichaInvalida(f"tabla {nombre}: alto_filas_cm tiene {len(alto)} valores y se esperan {len(filas) + off_f}")
    esperado = t["esperado"]
    if len(esperado) != len(filas) or any(len(r) != len(columnas) for r in esperado):
        raise FichaInvalida(f"tabla {nombre}: 'esperado' no es una matriz {len(filas)}x{len(columnas)}")
    alternativas = t.get("alternativas", {})
    plantilla = t.get("id_plantilla", "{nombre}.{fila}.{col}")
    x0 = origen_hoja[0] + t["origen_cm"][0]
    y0 = origen_hoja[1] + t["origen_cm"][1]
    salida = []
    for i, fila in enumerate(filas):
        for j, col in enumerate(columnas):
            cx = x0 + sum(ancho[:j + off_c])
            cy = y0 + sum(alto[:i + off_f])
            valor = str(esperado[i][j])
            salida.append(Casilla(
                id=plantilla.format(nombre=nombre, fila=fila, col=col),
                caja_cm=(cx, cy, cx + ancho[j + off_c], cy + alto[i + off_f]),
                esperado=valor if valor != "" else None,
                alternativas=tuple(str(a) for a in alternativas.get(f"{fila}.{col}", ())),
                grupo=t.get("grupo", nombre),
                puntua=valor != "",
                tabla=nombre))
    return salida


def _expande(patrones: list[str], ids: list[str], donde: str) -> tuple[str, ...]:
    salida: list[str] = []
    for p in patrones:
        encontrados = [i for i in ids if fnmatch.fnmatchcase(i, p)]
        if not encontrados:
            raise FichaInvalida(f"{donde}: la casilla o patrón '{p}' no existe en la ficha")
        salida += [i for i in encontrados if i not in salida]
    return tuple(salida)


def _maximo_regla(r: Regla) -> float:
    if r.tipo == "por_casilla":
        return r.pts[0] * len(r.casillas)
    return max(r.pts)


def carga_ficha(ruta: Path) -> Ficha:
    datos = tomllib.loads(Path(ruta).read_text(encoding="utf-8"))
    examen = dict(datos.get("examen", {}))
    origen = tuple(float(v) for v in examen.get("origen_hoja_cm", (0.0, 0.0)))
    casillas: dict[str, Casilla] = {}
    tablas = tuple(datos.get("tabla", ()))
    for t in tablas:
        for c in _casillas_de_tabla(t, origen):                           # type: ignore[arg-type]
            if c.id in casillas:
                raise FichaInvalida(f"id de casilla duplicado: {c.id}")
            casillas[c.id] = c
    ids = list(casillas)
    preguntas = []
    for p in datos.get("pregunta", ()):
        reglas = []
        for r in p.get("regla", ()):
            if r["tipo"] not in TIPOS_REGLA:
                raise FichaInvalida(f"pregunta {p['id']}: tipo de regla desconocido '{r['tipo']}'")
            reglas.append(Regla(tipo=r["tipo"], pts=tuple(float(v) for v in r["pts"]),
                                casillas=_expande(list(r["casillas"]), ids, f"pregunta {p['id']}"),
                                agrupar_por=r.get("agrupar_por")))
        pregunta = Pregunta(id=p["id"], maximo=float(p["maximo"]), reglas=tuple(reglas))
        if sum(_maximo_regla(r) for r in reglas) > pregunta.maximo + 1e-9:
            raise FichaInvalida(f"pregunta {pregunta.id}: las reglas suman más que el máximo {pregunta.maximo}")
        preguntas.append(pregunta)
    n = datos.get("nota", {})
    nota = ReglaNota(escala=int(n.get("escala", 10)), maximo=float(n.get("maximo", 10)),
                     decimales=int(n.get("decimales", 1)))
    return Ficha(examen=examen, tablas=tablas, casillas=casillas, preguntas=tuple(preguntas), nota=nota)
