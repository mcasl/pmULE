"""hoja_examen — tablas, diagramas de Gantt y figuras encajados en la cuadrícula de una hoja de examen.

Esto **no** es el renderizado principal de los ejercicios (para eso están los cuadernos, con
``pmule.py``): solo sirve para escribir un ejercicio en hojas de examen cuadriculadas como la
plantilla ``hoja_de_examen_DP_aero.lyx``.

Idea
----
Cada ``Bloque`` es una pieza rectangular medida en celdas de ``CELDA_CM`` (0,5 cm). Las funciones
``tabla_celdas``, ``gantt_celdas`` y ``figura_celdas`` calculan en coordenadas de celda dónde va cada
texto, barra, regla o imagen; ``Bloque.latex()`` lo vuelca a un fragmento TikZ autocontenido que se
incluye en el documento (en LyX: un ERT con ``\\input{fragmento.tex}``) y que ocupa un número entero
de líneas del texto, de modo que lo que siga sigue alineado con la rejilla.

Qué va sobre la rejilla: **las líneas** (reglas de las tablas, fronteras de periodo de los Gantt,
rectángulos de las barras), que caen siempre sobre líneas de la cuadrícula. Los números y las
palabras de las tablas son texto normal, centrado o alineado dentro de su columna, no un carácter
por celda.

Requisitos de la hoja (los cumple la plantilla):

* interlineado del cuerpo = 1 celda (``\\baselineskip`` = 0,5 cm);
* márgenes laterales tales que el texto empiece sobre una línea vertical de la rejilla y el ancho
  útil sean ``ANCHO_UTIL_CELDAS`` celdas (38 en A4 con márgenes de 1,25 cm y 0,75 cm);
* ``\\gridtopskip`` (la plantilla lo define): ``10pt`` apoya el texto sobre la línea de la rejilla,
  valores menores lo suben dentro de la celda. Los bloques se ajustan solos a este valor.

Si se intercalan párrafos con fórmulas altas entre bloques, conviene ``\\lineskiplimit=-\\maxdimen``
para que las líneas altas no desplacen la rejilla.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["formula_celdas", "figura_a_rejilla", "CELDA_CM", "ANCHO_UTIL_CELDAS", "ALTO_UTIL_CELDAS", "Bloque", "tabla_celdas", "gantt_celdas",
           "figura_celdas"]

CELDA_CM = 0.5            # lado de la celda de la rejilla, en cm
PT_A_CM = 2.54 / 72.27    # puntos TeX → cm
# Perfiles de hoja (celdas útiles de ancho y de alto). Se elige con la variable de entorno HOJA_PERFIL (o ``--perfil`` en
# scripts/hoja_examen_lote.py) antes de importar el módulo; la celda es siempre de 0,5 cm:
#   aero        A4 de la hoja de examen DP (márgenes 1,25/0,75 cm)
#   oxford      A4 con el fondo Oxford (rejilla 5 mm de 36 columnas; el pie deja 50 filas de texto)
#   remarkable  hoja Oxford de la reMarkable Paper Pro reducida a celda de 0,5 cm (30 x 41 celdas, página 3:4)
PERFILES = {"aero": (38, 48), "oxford": (36, 50), "remarkable": (30, 41)}
PERFIL = os.environ.get("HOJA_PERFIL", "aero")
ANCHO_UTIL_CELDAS, ALTO_UTIL_CELDAS = PERFILES[PERFIL]
BASE_CM = 0.13            # línea base del texto sobre el borde inferior de su celda
RELLENO_CM = 0.12         # holgura entre el texto de una celda de tabla y sus líneas
ESCALA_CABECERA = 0.8     # \footnotesize frente al texto normal
ESTILO_CABECERA = r"\footnotesize"
_PROF_LINEA_CM = 0.15     # profundidad del puntal de una línea de texto (0,3 · interlineado)
_ALTO_LINEA_CM = 0.35     # altura del puntal (0,7 · interlineado): CELDA_CM - _PROF_LINEA_CM

_ESPECIALES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}


# símbolos Unicode que pdflatex no conoce → LaTeX
SIMBOLOS = {"×": r"$\times$", "−": "$-$", "–": "--", "—": "---", "≥": r"$\ge$", "≤": r"$\le$", "→": r"$\to$",
          "←": r"$\leftarrow$", "⇒": r"$\Rightarrow$", "≈": r"$\approx$", "≠": r"$\ne$", "·": r"$\cdot$", "±": r"$\pm$",
          "Σ": r"$\Sigma$", "σ": r"$\sigma$", "μ": r"$\mu$", "Δ": r"$\Delta$", "α": r"$\alpha$", "β": r"$\beta$",
          "λ": r"$\lambda$", "ρ": r"$\rho$", "∞": r"$\infty$", "√": r"$\surd$", "²": r"$^2$", "³": r"$^3$", "½": r"$\frac12$",
          "€": r"\texteuro{}", "…": r"\ldots{}", "✓": "", "✔": "", "💤": "zz", "°": r"$^\circ$", "∑": r"$\sum$", "∈": r"$\in$",
          "⌈": r"$\lceil$", "⌉": r"$\rceil$", "⌊": r"$\lfloor$", "⌋": r"$\rfloor$", "∇": r"$\nabla$", "⤑": r"$\to$",
          "⟶": r"$\to$", "↔": r"$\leftrightarrow$", "⇔": r"$\Leftrightarrow$", "∂": r"$\partial$", "∀": r"$\forall$",
          "∃": r"$\exists$", "∧": r"$\wedge$", "∨": r"$\vee$", "∩": r"$\cap$", "∪": r"$\cup$", "≪": r"$\ll$", "≫": r"$\gg$",
          "\u00a0": "~", "\u2009": r"\,", "\u202f": r"\,", "★": "*", "•": r"$\bullet$"}

_BR = re.compile(r"\s*<br\s*/?>\s*", re.I)


def _tex(texto: str) -> str:
    texto = _BR.sub(" ", texto)                      # nunca debe llegar un <br> al documento
    return "".join(_ESPECIALES.get(ch) or SIMBOLOS.get(ch, ch) for ch in texto)


def _fmt(v, decimales: int | None = None, punto: str = ".", nan: str = "") -> str:
    """Valor → texto. Los enteros (y los reales enteros) sin decimales; ``punto`` es el separador."""
    if v is None or (isinstance(v, (float, np.floating)) and math.isnan(v)):
        return nan
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if decimales is None:
            s = f"{float(v):.10g}"
        else:
            s = f"{float(v):.{decimales}f}"
        return s.replace(".", punto)
    return str(v)


_ANCHOS = None


def _anchos_medidos() -> dict:
    """Ancho (cm) de cada carácter medido con pdflatex (``scripts/mide_anchos.py``); vacío si no se ha medido."""
    global _ANCHOS
    if _ANCHOS is None:
        import json
        ruta = Path(__file__).with_name("anchos_cmr10.json")
        _ANCHOS = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    return _ANCHOS


def _ancho_texto_cm(texto: str, escala: float = 1.0) -> float:
    """Ancho, en cm, de un texto en Computer Modern a 10 pt (``escala`` para otros tamaños). Usa las medidas reales
    de ``anchos_cmr10.json`` (+3 % por seguridad) y, para lo que no esté, una estimación."""
    medidos = _anchos_medidos()
    w = 0.0
    for ch in texto:
        if ch in medidos:
            w += medidos[ch] * 1.03
        elif ch.isdigit():
            w += 0.176
        elif ch in ".,;:'!|":
            w += 0.098
        elif ch == " ":
            w += 0.116
        elif ch in "—":
            w += 0.353
        elif ch in "-–−":
            w += 0.176
        elif ch in "mwMW":
            w += 0.30
        elif ch in "il":
            w += 0.098
        elif ch.isupper():
            w += 0.25
        else:
            w += 0.18
    return w * escala


def _celdas_para(texto: str, escala: float = 1.0) -> int:
    """Celdas enteras que necesita un texto con holgura a ambos lados."""
    return max(1, math.ceil((_ancho_texto_cm(texto, escala) + 2 * RELLENO_CM) / CELDA_CM - 1e-9))


def _cm(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".") or "0"


# ---------------------------------------------------------------------------
# Bloque: pieza rectangular en coordenadas de celda
# ---------------------------------------------------------------------------

@dataclass
class Bloque:
    """Rectángulo de ``n_filas`` × ``ancho_celdas`` celdas. Coordenadas enteras de celda:
    ``col`` crece hacia la derecha y ``fila`` hacia abajo, desde la esquina superior izquierda."""

    n_filas: int
    ancho_celdas: int
    textos: list = field(default_factory=list)    # (col, fila, ancho, texto, estilo, alinear)
    barras: list = field(default_factory=list)    # (col0, col1, fila, color)
    reglas_h: list = field(default_factory=list)  # (fila_borde_superior, col0, col1, grosor)
    reglas_v: list = field(default_factory=list)  # (col, fila0, fila1, grosor)
    imagenes: list = field(default_factory=list)  # (x_cm, y_cm, ancho_cm, ruta) desde la esquina superior izquierda
    formulas: list = field(default_factory=list)  # (col, fila0, n_filas, ancho, matemáticas) centradas en su rectángulo
    comentario: str = ""
    apaisado: bool = False   # True: el bloque se gira 90° y ocupa una hoja a lo largo (el alumno gira la hoja)
    encabezado: list = field(default_factory=list)  # (texto LaTeX de un párrafo, nº de líneas): título y texto que preceden
    #                                                 al bloque; en un bloque apaisado van girados con él, arriba

    def con_encabezado(self, items) -> None:
        """Mete en la hoja apaisada el encabezado (``[(párrafo LaTeX, líneas)]``) que la precede: lo escribe girado, a todo
        lo ancho de la hoja, encima del bloque y con una línea en blanco de separación. Ensancha el bloque a la hoja entera."""
        self.encabezado = list(items)
        self.n_filas += sum(n for _, n in items) + 1
        self.ancho_celdas = max(self.ancho_celdas, ALTO_UTIL_CELDAS if self.apaisado else ANCHO_UTIL_CELDAS)

    # -- construcción ------------------------------------------------------
    def texto(self, col, fila, texto, ancho=1, estilo="", alinear="c"):
        if texto != "" and texto != " ":
            self.textos.append((col, fila, ancho, texto, estilo, alinear))

    def caracteres(self, col, fila, texto, estilo=""):
        """Un carácter por celda, empezando en ``col``."""
        for i, ch in enumerate(texto):
            self.texto(col + i, fila, ch, 1, estilo, "c")

    # -- salida ------------------------------------------------------------
    def latex(self) -> str:
        """Fragmento TikZ autocontenido. Ocupa un número entero de líneas: ``n_filas`` si va en vertical,
        ``ancho_celdas`` si es apaisado (en ese caso conviene ponerlo en una hoja aparte)."""
        c = CELDA_CM
        if self.apaisado:
            ancho_cm, n_lineas = self.n_filas * c, self.ancho_celdas
        else:
            ancho_cm, n_lineas = self.ancho_celdas * c, self.n_filas
        hundido = (n_lineas - 1) * c + _PROF_LINEA_CM
        L: list[str] = []
        if self.comentario:
            L += [f"% {linea}" for linea in self.comentario.splitlines()]
        L += [
            r"\ifdefined\gridtopskip\else\newlength{\gridtopskip}\setlength{\gridtopskip}{10pt}\fi",
            r"\ifdefined\gridoffset\else\newlength{\gridoffset}\fi",
            r"\setlength{\gridoffset}{\dimexpr0.5cm-10pt+\gridtopskip\relax}",
            r"\hbox{\begin{tikzpicture}[baseline=0pt,x=1cm,y=1cm,inner sep=0pt,outer sep=0pt]%",
            # altura 0: así, si el bloque abre la página, la 1ª línea base queda a \topskip, como en el texto
            f"\\useasboundingbox (0,0) rectangle ({_cm(ancho_cm)},{_cm(-hundido)});%",
            r"\begin{scope}[shift={(0,\gridoffset)}]%",
        ]
        if self.apaisado:   # giro de 90° (antihorario) con el pivote en una intersección de la rejilla
            L.append(f"\\begin{{scope}}[shift={{(0,{_cm(-self.ancho_celdas * c)})}},rotate=90,transform shape]%")
        lineas_enc = sum(n for _, n in self.encabezado)
        if self.encabezado:                 # párrafos del encabezado: la 1ª línea base de cada uno cae sobre la rejilla
            fila = 0
            for tex, n in self.encabezado:
                L.append(f"\\node[anchor=base west,text width={_cm(self.ancho_celdas * c)}cm,inner sep=0pt] "
                         f"at (0,{_cm(-(fila + 1) * c + BASE_CM)}) "
                         f"{{\\baselineskip={_cm(c)}cm\\lineskiplimit=-\\maxdimen\\relax {tex}}};%")
                fila += n
            L.append(f"\\begin{{scope}}[shift={{(0,{_cm(-(lineas_enc + 1) * c)})}}]%")
        for c0, c1, fila, color in self.barras:
            L.append(f"\\filldraw[fill={color},draw=black!55,line width=0.4pt] "
                     f"({_cm(c0 * c + 0.02)},{_cm(-fila * c - 0.05)}) rectangle "
                     f"({_cm(c1 * c - 0.02)},{_cm(-(fila + 1) * c + 0.05)});%")
        for fila, c0, c1, grosor in self.reglas_h:
            L.append(f"\\draw[line width={grosor}] ({_cm(c0 * c)},{_cm(-fila * c)}) -- "
                     f"({_cm(c1 * c)},{_cm(-fila * c)});%")
        for col, f0, f1, grosor in self.reglas_v:
            L.append(f"\\draw[line width={grosor}] ({_cm(col * c)},{_cm(-f0 * c)}) -- "
                     f"({_cm(col * c)},{_cm(-f1 * c)});%")
        for col, fila, ancho, texto, estilo, alinear in self.textos:
            y = -(fila + 1) * c + BASE_CM
            if alinear == "l":
                nodo = f"\\node[anchor=base west] at ({_cm(col * c)},{_cm(y)})"
            elif alinear == "r":
                nodo = f"\\node[anchor=base east] at ({_cm((col + ancho) * c - RELLENO_CM)},{_cm(y)})"
            else:
                nodo = f"\\node[anchor=base] at ({_cm((col + ancho / 2) * c)},{_cm(y)})"
            L.append(f"{nodo} {{{estilo}{' ' if estilo else ''}{_tex(texto)}}};%")
        for col, fila0, n, ancho, mates, escala in self.formulas:
            opc = "anchor=center" + (f",scale={escala}" if escala != 1.0 else "")
            L.append(f"\\node[{opc}] at ({_cm((col + ancho / 2) * c)},{_cm(-(fila0 + n / 2) * c)}) "
                     f"{{\\baselineskip=12pt\\lineskiplimit=0pt\\lineskip=1pt $\\displaystyle {mates}$}};%")
        for x_cm, y_cm, ancho_cm, ruta in self.imagenes:
            L.append(f"\\node[anchor=north west] at ({_cm(x_cm)},{_cm(-y_cm)}) "
                     f"{{\\includegraphics[width={_cm(ancho_cm)}cm]{{{ruta}}}}};%")
        if self.encabezado:
            L.append(r"\end{scope}%")
        if self.apaisado:
            L.append(r"\end{scope}%")
        L += [r"\end{scope}%", r"\end{tikzpicture}}%",
              r"\prevdepth=\dimexpr\baselineskip-" + _cm(_ALTO_LINEA_CM) + r"cm\relax"]
        return "\n".join(L) + "\n"

    def guarda(self, ruta) -> Path:
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(self.latex(), encoding="utf-8")
        return ruta


# ---------------------------------------------------------------------------
# Tabla de datos: un carácter por celda
# ---------------------------------------------------------------------------

def _lineas_cabecera(valor) -> list[str]:
    if valor is None:
        return [""]
    if isinstance(valor, str):                       # un <br> del HTML es un salto de línea de la cabecera
        return [s.strip() for s in _BR.split(valor)]
    return [str(v) for v in valor]


def tabla_celdas(
    datos: pd.DataFrame,
    cabeceras: Mapping[str, str | Sequence[str]] | None = None,
    indice: bool = True,
    nombre_indice: str = "",
    decimales: int | Mapping[str, int] | None = None,
    punto: str = ".",
    nan: str = "",
    separacion: int = 0,
    reglas: str = "columnas",
    alinear: Mapping[str, str] | None = None,
    quitar_espacios: Iterable[str] = (),
    ancho_min: Mapping[str, int] | None = None,
    ancho_exacto: Mapping[str, int] | None = None,
    comprobar_alto: bool = True,
    lineas_antes: Iterable = (),
    apaisado: bool | None = None,
) -> Bloque:
    """Tabla cuyas **líneas** caen sobre la rejilla: cada fila mide una celda de alto y cada columna
    un número entero de celdas; el texto es texto normal, centrado o alineado dentro de su celda.

    Las columnas miden lo que pide su texto más largo (o su cabecera) más una pequeña holgura,
    redondeado a celdas enteras. Los números van alineados a la derecha, los textos a la izquierda y
    el índice centrado.

    cabeceras : ``{columna: texto | (línea1, línea2, ...)}``; por omisión el nombre de la columna
        (``"__indice__"`` para el índice). Las cabeceras de varias líneas se alinean por abajo.
    reglas : ``"ninguna"``; ``"encabezado"`` (línea bajo la cabecera); ``"columnas"`` (además, una
        línea entre columnas; ``"todas"`` es un sinónimo); ``"completa"`` (marco, todas las filas y
        todas las columnas).
    nan : texto de los valores ausentes (p. ej. ``"—"``).
    separacion : celdas en blanco entre columnas (normalmente 0: las separa una línea).
    quitar_espacios : columnas de texto a las que se quitan los espacios (p. ej. ``"D, F, H"`` →
        ``"D,F,H"``).
    ancho_exacto : ``{columna: celdas}`` fija el ancho de una columna sin holgura (casillas de una celda para marcas
        o números cortos; ``"__indice__"`` para el índice).
    lineas_antes : etiquetas del índice (o posiciones, sin índice) ante las que va una línea gruesa,
        p. ej. ``["Total"]``.
    apaisado : ``None`` lo decide solo: apaisado si no cabe en ``ANCHO_UTIL_CELDAS``; ``True``/``False``
        lo fuerzan. Un bloque apaisado debe ir solo en su hoja.
    """
    if reglas == "todas":
        reglas = "columnas"
    if reglas not in ("ninguna", "encabezado", "columnas", "completa"):
        raise ValueError("reglas debe ser 'ninguna', 'encabezado', 'columnas' o 'completa'")
    cabeceras = dict(cabeceras or {})
    alinear = dict(alinear or {})
    ancho_min = dict(ancho_min or {})
    ancho_exacto = dict(ancho_exacto or {})
    quitar = set(quitar_espacios)

    columnas = []   # dicts: nombre, cab (líneas), valores (str), alinear
    if indice:
        columnas.append(dict(nombre="__indice__", cab=_lineas_cabecera(cabeceras.get("__indice__", nombre_indice)),
                             valores=[_BR.sub(" ", str(i).strip()) for i in datos.index], alinear="c"))
    for nombre in datos.columns:
        serie = datos[nombre]
        numerica = pd.api.types.is_numeric_dtype(serie)
        dec = decimales.get(nombre) if isinstance(decimales, Mapping) else decimales
        if numerica:
            valores = [_fmt(v, dec, punto, nan) for v in serie]
        else:
            valores = [nan if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v).strip() for v in serie]
        valores = [_BR.sub(" ", v) for v in valores]
        if nombre in quitar:
            valores = [v.replace(" ", "") for v in valores]
        columnas.append(dict(
            nombre=nombre,
            cab=_lineas_cabecera(cabeceras.get(nombre, str(nombre).replace("_", " "))),
            valores=valores,
            alinear=alinear.get(nombre, "r" if numerica else "l")))

    n_cab = max(len(c["cab"]) for c in columnas)
    for c in columnas:
        necesita = max(
            max((_celdas_para(v) for v in c["valores"]), default=1),
            max((_celdas_para(l, ESCALA_CABECERA) for l in c["cab"] if l), default=1),
            ancho_min.get(c["nombre"], 1))
        c["ancho"] = ancho_exacto.get(c["nombre"], necesita)
    total = sum(c["ancho"] for c in columnas) + separacion * (len(columnas) - 1)
    if apaisado is None:
        apaisado = total > ANCHO_UTIL_CELDAS
    limite = ALTO_UTIL_CELDAS if apaisado else ANCHO_UTIL_CELDAS
    n_filas = n_cab + len(datos)
    if total > limite or (comprobar_alto and n_filas > (ANCHO_UTIL_CELDAS if apaisado else ALTO_UTIL_CELDAS)):
        raise ValueError(f"La tabla necesita {total} celdas de ancho y {n_filas} de alto y solo caben "
                         f"{limite} de ancho {'(apaisada)' if apaisado else ''}")

    b = Bloque(n_filas=n_filas, ancho_celdas=total, apaisado=apaisado,
               comentario="Generado por hoja_examen.tabla_celdas: las líneas caen sobre la rejilla")
    col0 = 0
    for c in columnas:
        c["col0"] = col0
        for j, linea in enumerate(c["cab"]):
            if linea:
                b.texto(col0, n_cab - len(c["cab"]) + j, linea, c["ancho"], ESTILO_CABECERA, "c")
        for i, v in enumerate(c["valores"]):
            fila = n_cab + i
            if c["alinear"] == "l":
                b.texto(col0 + RELLENO_CM / CELDA_CM, fila, v, c["ancho"], "", "l")
            else:
                b.texto(col0, fila, v, c["ancho"], "", c["alinear"])
        col0 += c["ancho"] + separacion
    # --- líneas, siempre sobre la rejilla ---
    fino, grueso = "0.4pt", "0.7pt"
    if reglas in ("encabezado", "columnas", "completa") and n_cab:
        b.reglas_h.append((n_cab, 0, total, grueso))
    if reglas in ("columnas", "completa"):
        for c in columnas[1:]:
            b.reglas_v.append((c["col0"] - separacion, 0, n_filas, fino))
    if reglas == "completa":
        for f in range(0, n_filas + 1):
            if f != n_cab:
                b.reglas_h.append((f, 0, total, fino))
        b.reglas_v.append((0, 0, n_filas, grueso))
        b.reglas_v.append((total, 0, n_filas, grueso))
    etiquetas = [str(i).strip() for i in datos.index] if indice else list(range(len(datos)))
    for ante in lineas_antes:
        ante = str(ante).strip() if indice else ante
        if ante in etiquetas:
            b.reglas_h.append((n_cab + etiquetas.index(ante), 0, total, grueso))
    b.columnas = columnas   # para inspección y tests
    return b


# ---------------------------------------------------------------------------
# Diagrama de Gantt: un periodo = k celdas
# ---------------------------------------------------------------------------

def gantt_celdas(
    actividades: Sequence[str],
    n_periodos: int | None = None,
    inicios: Mapping[str, int] | None = None,
    duraciones: Mapping[str, int] | None = None,
    valores: Mapping[str, object] | None = None,
    extra: Mapping[str, Sequence] | None = None,
    celdas_por_periodo: int | None = None,
    ancho_etiquetas: int | None = None,
    titulo: str | None = None,
    criticas: Iterable[str] = (),
    color: str = "green!12",
    color_critica: str = "red!12",
    decimales: int | None = None,
    punto: str = ".",
    apaisado: bool | None = None,
    celdas_min_periodo: int = 2,
) -> Bloque:
    """Cuadro de Gantt cuyos periodos miden un número entero de celdas.

    Sin ``inicios``/``duraciones`` sale el **cuadro vacío** (enunciado): etiquetas de actividad,
    numeración de periodos y una línea gruesa en cada frontera de periodo, para que el alumno dibuje
    las barras sobre las celdas. Con ellos salen las barras (solución); ``valores`` pone un número
    dentro de cada periodo de la barra (un escalar se repite; una secuencia da uno por periodo).

    inicios : ``{actividad: periodo de inicio}`` contado desde 0 (la barra ocupa de ``inicio`` a
        ``inicio + duración``).
    extra : filas adicionales al pie ``{etiqueta: valores por periodo}`` (p. ej. ``Total``,
        ``Acum.``); ``None`` deja el periodo en blanco.
    celdas_por_periodo : por omisión, el mayor número entero que hace caber todos los periodos.
    ancho_etiquetas : celdas de la columna de etiquetas (por omisión lo que piden las etiquetas).
    apaisado : ``None`` (por omisión) lo decide solo: en vertical si salen al menos
        ``celdas_min_periodo`` celdas por periodo y, si no, **apaisado** (girado 90° para ocupar la
        hoja a lo largo: ``ALTO_UTIL_CELDAS`` celdas de largo y el alumno gira la hoja).
        ``True``/``False`` lo fuerzan. Un bloque apaisado debe ir solo, en su propia hoja.
    """
    actividades = [str(a) for a in actividades]
    inicios = {str(k): int(v) for k, v in (inicios or {}).items()}
    duraciones = {str(k): int(v) for k, v in (duraciones or {}).items()}
    if inicios or duraciones:
        faltan = [a for a in actividades if (a in inicios) != (a in duraciones)]
        if faltan:
            raise ValueError(f"Falta inicio o duración de: {faltan}")
    if n_periodos is None:
        if not inicios:
            raise ValueError("Indica n_periodos o inicios y duraciones")
        n_periodos = max(inicios[a] + duraciones[a] for a in inicios)
    n_periodos = int(n_periodos)
    extra = {str(k): list(v) for k, v in (extra or {}).items()}
    etiquetas = actividades + list(extra)
    if ancho_etiquetas is None:
        # las actividades en texto normal; las filas extra, en \footnotesize
        ancho_etiquetas = max(
            2,
            max((_celdas_para(a) for a in actividades), default=1),
            max((_celdas_para(e, ESCALA_CABECERA) for e in extra), default=1))

    if apaisado is None:
        apaisado = (ANCHO_UTIL_CELDAS - ancho_etiquetas) // n_periodos < celdas_min_periodo
    disponible = ALTO_UTIL_CELDAS if apaisado else ANCHO_UTIL_CELDAS
    k = celdas_por_periodo or (disponible - ancho_etiquetas) // n_periodos
    total = ancho_etiquetas + n_periodos * k
    if k < 1 or total > disponible:
        raise ValueError(f"{n_periodos} periodos no caben {'apaisado' if apaisado else 'en vertical'}: "
                         f"{ancho_etiquetas} + {n_periodos}·{max(k, 1)} > {disponible} celdas")

    f_titulo = 1 if titulo else 0
    f_cab = f_titulo                      # fila de la numeración de periodos
    f_act = f_cab + 1                     # primera fila de actividades
    n_filas = f_act + len(etiquetas)
    limite_filas = ANCHO_UTIL_CELDAS if apaisado else ALTO_UTIL_CELDAS
    if n_filas > limite_filas:
        raise ValueError(f"El Gantt tiene {n_filas} filas y solo caben {limite_filas}")
    b = Bloque(n_filas=n_filas, ancho_celdas=total, apaisado=apaisado,
               comentario=f"Generado por hoja_examen.gantt_celdas: {n_periodos} periodos x {k} celdas"
                          f"{' (apaisado)' if apaisado else ''}")
    b.celdas_por_periodo, b.ancho_etiquetas = k, ancho_etiquetas
    if titulo:
        b.texto(0, 0, titulo, total, r"\bfseries", "l")
    for p in range(n_periodos):
        b.texto(ancho_etiquetas + p * k, f_cab, str(p + 1), k, "", "c")
    criticas = {str(a) for a in criticas}
    for i, etiqueta in enumerate(etiquetas):
        fila = f_act + i
        b.texto(0, fila, etiqueta, ancho_etiquetas, "" if i < len(actividades) else ESTILO_CABECERA, "c")
    for a in actividades:
        if a not in inicios:
            continue
        fila = f_act + actividades.index(a)
        c0 = ancho_etiquetas + inicios[a] * k
        b.barras.append((c0, c0 + duraciones[a] * k, fila, color_critica if a in criticas else color))
        v = (valores or {}).get(a)
        if v is not None:
            seq = list(v) if isinstance(v, (list, tuple, np.ndarray, pd.Series)) else [v] * duraciones[a]
            for j, x in enumerate(seq[:duraciones[a]]):
                b.texto(c0 + j * k, fila, _fmt(x, decimales, punto), k)
    for i, (etiqueta, serie) in enumerate(extra.items()):
        fila = f_act + len(actividades) + i
        for p, x in enumerate(serie[:n_periodos]):
            b.texto(ancho_etiquetas + p * k, fila, _fmt(x, decimales, punto), k)
    # fronteras de periodo y de la columna de etiquetas, desde la numeración hasta el pie
    for p in range(n_periodos + 1):
        b.reglas_v.append((ancho_etiquetas + p * k, f_cab, n_filas, "0.5pt"))
    return b


# ---------------------------------------------------------------------------
# Figuras (PDF): ocupan un número entero de líneas
# ---------------------------------------------------------------------------

def _tam_pdf_cm(ruta) -> tuple[float, float]:
    """(ancho, alto) en cm de la primera página de un PDF, con ``pdfinfo``."""
    out = subprocess.run(["pdfinfo", str(ruta)], capture_output=True, text=True, check=True).stdout
    m = re.search(r"Page size:\s*([\d.]+) x ([\d.]+) pts", out)
    if m is None:
        raise ValueError(f"No se pudo leer el tamaño de {ruta}")
    return float(m.group(1)) / 72 * 2.54, float(m.group(2)) / 72 * 2.54


def figura_celdas(ruta_pdf, ruta_latex: str | None = None, ancho_cm: float | None = None,
                  ancho_celdas: int | None = None, apaisado: bool | None = None,
                  alto_max_celdas: int | None = None) -> Bloque:
    """Bloque que contiene una figura PDF centrada y ocupa las líneas enteras que necesita.

    ruta_pdf : fichero PDF (se lee su tamaño); ruta_latex : cómo se escribe en el ``\\includegraphics``
        (por omisión, ``ruta_pdf``; conviene una ruta relativa al documento).
    ancho_cm : ancho de la figura; por omisión su tamaño natural, reducido si no cabe.
    apaisado : ``None`` lo decide solo: si en vertical habría que reducirla y en apaisado (hoja entera girada) se
        queda notablemente más grande, va apaisada; ``True``/``False`` lo fuerzan. Un bloque apaisado debe ir en su hoja.
    """
    w, h = _tam_pdf_cm(ruta_pdf)
    util = lambda ap: ((ALTO_UTIL_CELDAS if ap else ANCHO_UTIL_CELDAS) * CELDA_CM,
                       ((ANCHO_UTIL_CELDAS if ap else ALTO_UTIL_CELDAS - 1) * CELDA_CM))
    if apaisado is None:
        esc = lambda ap: min(1.0, util(ap)[0] / w, util(ap)[1] / h)
        # solo se gira si en vertical quedaría muy reducida y girada gana de verdad (no por un poco)
        apaisado = ancho_cm is None and esc(False) < 0.6 and esc(True) > 1.4 * esc(False)
    ancho_celdas = ancho_celdas or (ALTO_UTIL_CELDAS if apaisado else ANCHO_UTIL_CELDAS)
    ancho_cm = ancho_cm or min(w, ancho_celdas * CELDA_CM)
    alto_max = (alto_max_celdas or (ANCHO_UTIL_CELDAS if apaisado else ALTO_UTIL_CELDAS - 1)) * CELDA_CM
    if h * ancho_cm / w > alto_max:                     # demasiado alta: se reduce hasta que quepa en la hoja
        ancho_cm = w * alto_max / h
    alto_cm = h * ancho_cm / w
    tol = 0.02                                          # fracción de celda: el redondeo de pdfinfo no añade una fila
    n_filas = max(1, math.ceil(alto_cm / CELDA_CM - tol))
    b = Bloque(n_filas=n_filas, ancho_celdas=ancho_celdas, apaisado=apaisado,
               comentario=f"Generado por hoja_examen.figura_celdas: {ancho_cm:.1f} x {alto_cm:.1f} cm")
    # centrada, pero desplazada en celdas enteras: una figura de tamaño entero queda con sus bordes sobre la rejilla
    dx = math.floor((ancho_celdas * CELDA_CM - ancho_cm) / 2 / CELDA_CM + tol) * CELDA_CM
    dy = math.floor((n_filas * CELDA_CM - alto_cm) / 2 / CELDA_CM + tol) * CELDA_CM
    b.imagenes.append((dx, dy, ancho_cm, str(ruta_latex or ruta_pdf)))
    return b


def prepara_formula(mates: str) -> str:
    """Fórmula lista para el modo display: las de varias filas (``\\\\``) sin entorno se envuelven en un ``array``."""
    if mates.count("\\\\") and "\\begin" not in mates:
        return "\\begin{array}{c}" + mates + "\\end{array}"
    return mates


def formula_celdas(mates: str, n_filas: int | None = None, ancho_celdas: int = ANCHO_UTIL_CELDAS,
                   medida: tuple[float, float] | None = None) -> Bloque:
    """Fórmula en modo display centrada en un bloque de líneas enteras.

    medida : ``(alto_pt, ancho_pt)`` medidos con TeX (``hoja_examen_flujo.mide_formulas``): el bloque ocupa las líneas
        que de verdad necesita y, si la fórmula es más ancha que el bloque, se reduce para que quepa. Sin medida se
        estima: una línea por fila (``\\\\`` separa filas) y dos si hay fracciones, raíces, sumatorios…"""
    mates = prepara_formula(mates)
    escala = 1.0
    if medida is not None:
        alto_pt, ancho_pt = medida
        # en la hoja las filas de los entornos alineados salen algo más separadas que en la medida (≈10 %): margen
        n = n_filas or max(1, math.ceil(alto_pt * 1.12 / (CELDA_CM / PT_A_CM) + 0.3))
        util = ancho_celdas * CELDA_CM / PT_A_CM
        if ancho_pt > util:
            escala = round(util / ancho_pt * 0.98, 3)
    else:
        filas = 1 + mates.count("\\\\") if "\\begin" not in mates else 1 + mates.count("\\\\")
        alta = re.search(r"\\d?frac|\\sqrt|\\sum|\\prod|\\int|\\binom|\\begin\{[a-z]*matrix", mates) is not None
        n = n_filas or filas * (2 if alta else 1)
    b = Bloque(n_filas=n, ancho_celdas=ancho_celdas, comentario="Generado por hoja_examen.formula_celdas")
    b.formulas.append((0, 0, n, ancho_celdas, mates, escala))
    return b


def _aclara_marcas(fig, ax) -> None:
    """Etiquetas de los ejes numéricos con los decimales justos (sin ceros de relleno) y, si aun así se pisan, solo
    una marca de cada dos, de cada tres… (se mantiene un número entero de celdas entre las que quedan)."""
    import matplotlib.ticker as mt

    def formato(v, _):
        s = f"{v:.2f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s.replace("-", "−")

    for eje, horizontal in ((ax.xaxis, True), (ax.yaxis, False)):
        if not isinstance(eje.get_major_formatter(), mt.ScalarFormatter) or eje.get_scale() != "linear":
            continue
        eje.set_major_formatter(mt.FuncFormatter(formato))
        marcas = list(eje.get_ticklocs())
        lim = sorted(eje.get_view_interval())
        for paso in range(1, max(2, len(marcas))):
            elegidas = marcas[::paso]
            eje.set_ticks(elegidas)
            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            cajas = sorted(((l.get_window_extent(r), l) for l in eje.get_ticklabels() if l.get_text()),
                           key=lambda c: c[0].x0 if horizontal else c[0].y0)
            sep = 4
            ok = all((a.x1 + sep <= b.x0) if horizontal else (a.y1 + sep <= b.y0)
                     for (a, _), (b, _) in zip(cajas, cajas[1:]))
            if ok:
                break
        eje.set_view_interval(*lim, ignore=True)


def figura_a_rejilla(fig, ancho_max_celdas: int = ANCHO_UTIL_CELDAS, alto_max_celdas: int = 24,
                     margen=(5, 3, 1, 2)) -> None:
    """Ajusta una figura de matplotlib para dibujarla sobre la rejilla de la hoja: fondo transparente, sin rejilla propia,
    tamaño en celdas enteras, ejes (solo el de abajo y el de la izquierda) sobre líneas de la rejilla y, en los ejes
    numéricos, un número entero de celdas entre marcas consecutivas. Hay que guardarla con ``transparent=True`` y sin
    ``bbox_inches="tight"``. ``margen`` = (izquierda, abajo, derecha, arriba) en celdas, para las etiquetas.

    Con varios ejes en la figura solo se hace transparente y se pasa a celdas enteras (sin ajustar los ejes)."""
    import matplotlib.ticker as mt
    w_in, h_in = fig.get_size_inches()
    ancho = max(12, min(ancho_max_celdas, round(w_in * 2.54 / CELDA_CM)))
    alto = max(8, min(alto_max_celdas, round(h_in * 2.54 / CELDA_CM)))
    izq, inf, der, sup = margen
    fig.patch.set_alpha(0)
    ejes = fig.axes
    for ax in ejes:
        ax.patch.set_alpha(0)
        ax.grid(False)
    if len(ejes) == 1:
        ax = ejes[0]
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_linewidth(1.1)
        ax.tick_params(direction="in", length=4)
        fig.canvas.draw()                                   # fija los límites y las marcas automáticos

        def ajusta(eje, lim, disponible):
            """Marcas numéricas que cubren los datos y celdas por intervalo; devuelve las celdas que ocupa el eje."""
            fmt = eje.get_major_formatter()
            if not isinstance(fmt, mt.ScalarFormatter) or eje.get_scale() != "linear":
                return disponible
            t = [x for x in eje.get_ticklocs()]
            lo = max([x for x in t if x <= lim[0] + 1e-9], default=None)
            hi = min([x for x in t if x >= lim[1] - 1e-9], default=None)
            if lo is None or hi is None or len(t) < 2:
                return disponible
            marcas = [x for x in t if lo - 1e-9 <= x <= hi + 1e-9]
            n = len(marcas) - 1
            if n < 1 or n > disponible:
                return disponible
            return n * (disponible // n), (lo, hi), marcas

        r = ajusta(ax.xaxis, ax.get_xlim(), ancho - izq - der)
        if isinstance(r, tuple):
            ancho_ejes, lim, marcas = r
            ax.set_xlim(lim); ax.set_xticks(marcas)
        else:
            ancho_ejes = r
        r = ajusta(ax.yaxis, ax.get_ylim(), alto - inf - sup)
        if isinstance(r, tuple):
            alto_ejes, lim, marcas = r
            ax.set_ylim(lim); ax.set_yticks(marcas)
        else:
            alto_ejes = r
        ancho, alto = izq + ancho_ejes + der, inf + alto_ejes + sup
        fig.set_size_inches(ancho * CELDA_CM / 2.54, alto * CELDA_CM / 2.54)
        ax.set_position([izq / ancho, inf / alto, ancho_ejes / ancho, alto_ejes / alto])
        _aclara_marcas(fig, ax)
    else:
        fig.set_size_inches(ancho * CELDA_CM / 2.54, alto * CELDA_CM / 2.54)
