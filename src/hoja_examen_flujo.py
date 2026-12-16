"""Segunda mitad de «cuaderno → hoja de examen cuadriculada»: del flujo de eventos a LaTeX con bloques de rejilla.

La primera mitad es ``hoja_examen_nb.py`` (ejecuta el cuaderno y captura lo que muestra). Aquí:

* :class:`Flujo`: acumula párrafos, títulos, viñetas, saltos de página y bloques de ``hoja_examen`` dejando una línea
  de aire entre títulos, párrafos y tablas/figuras (todo en múltiplos de una celda, para no romper la rejilla);
* :func:`md_a_items`: Markdown de los cuadernos → elementos (párrafos, viñetas, fórmulas, tablas);
* :func:`genera_ejercicio`: ejecuta un cuaderno y escribe ``ejNN_flujo.tex`` (+ figuras PDF) listo para ``\\input``.

No es el renderizado principal de los ejercicios: solo para hojas de examen cuadriculadas.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from hoja_examen import ANCHO_UTIL_CELDAS, ALTO_UTIL_CELDAS, SIMBOLOS, figura_celdas, formula_celdas, tabla_celdas

PREF_POR_OMISION = "generado/"

# ---------------------------------------------------------------------------
# Texto: Markdown → LaTeX
# ---------------------------------------------------------------------------

_TEXTO = SIMBOLOS
_MATEMATICAS = {k: v.strip("$") for k, v in _TEXTO.items() if v.startswith("$") and v.endswith("$")}
_MATEMATICAS.update({"−": "-", "–": "-", "·": r"\cdot ", "\u00a0": "~", "\u2009": r"\,", "\u202f": r"\,"})
_ESPECIALES = [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
               ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]


def esc(t) -> str:
    """Texto plano → LaTeX (caracteres especiales y símbolos Unicode habituales)."""
    t = re.sub(r"\s*<br\s*/?>\s*", " ", str(t), flags=re.I)
    for a, b in _ESPECIALES:
        t = t.replace(a, b)
    return "".join(_TEXTO.get(c, c) for c in t)


def _mates(t: str) -> str:
    """Símbolos Unicode dentro de una fórmula; a las órdenes se les pone un espacio para no pegarlas a la letra siguiente."""
    sal = []
    for c in t:
        r = _MATEMATICAS.get(c, c)
        if r == c and ord(c) > 127 and c.isalpha():      # letra acentuada: en modo matemático hay que usar \text
            r = "\\text{" + c + "}"
        sal.append(r + " " if r.startswith("\\") and r[-1].isalpha() else r)
    return "".join(sal)


_MATE = re.compile(r"(\$\$.+?\$\$|\$[^$\n]+?\$)", re.S)


def inline(texto: str) -> str:
    """Markdown en línea (negrita, cursiva, código, fórmulas ``$…$``) → LaTeX."""
    texto = re.sub(r"<br\s*/?>", " ", texto)
    texto = re.sub(r"</?(?:span|div|b|i|em|strong|u)[^>]*>", "", texto)
    partes = _MATE.split(texto)
    out = []
    for k, p in enumerate(partes):
        if k % 2:                                    # fórmula
            out.append("$" + _mates(p.strip("$")) + "$")
            continue
        codigos = []
        def guarda(m):
            codigos.append(r"\texttt{" + esc(m.group(1)) + "}")
            return f"\x00{len(codigos) - 1}\x00"
        p = re.sub(r"`([^`]+)`", guarda, p)
        p = esc(p)
        p = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", p)
        p = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", p)
        p = re.sub(r"\x00(\d+)\x00", lambda m: codigos[int(m.group(1))], p)
        out.append(p)
    return "".join(out)


def _tabla_md(lineas: list[str]) -> pd.DataFrame:
    filas = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lineas]
    cab, cuerpo = filas[0], [f for f in filas[2:] if any(f)]
    n = len(cab)
    return pd.DataFrame([f + [""] * (n - len(f)) if len(f) < n else f[:n] for f in cuerpo], columns=cab)


_ITEM = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(.*)$")


def md_a_items(md: str) -> list[tuple]:
    """Markdown → [('titulo'|'par'|'vineta'|'formula'|'tabla'|'salto', dato)]."""
    items, par, lin = [], [], md.replace("\r", "").split("\n")
    def cierra():
        if par:
            items.append(("par", inline(" ".join(par))))
            par.clear()
    i = 0
    while i < len(lin):
        l = lin[i]
        s = l.strip()
        if not s:
            cierra(); i += 1; continue
        if s.startswith("{{<") and "pagebreak" in s:
            cierra(); items.append(("salto", None)); i += 1; continue
        if s.startswith("<") and not s.startswith("<br"):
            cierra(); i += 1; continue                       # HTML suelto (estilos, divs)
        if s.startswith("$$"):
            cierra()
            bloque = [s]
            while "".join(bloque).count("$$") < 2 and i + 1 < len(lin):
                i += 1
                bloque.append(lin[i].strip())
            items.append(("formula", _mates(" ".join(bloque).replace("$$", " ").strip())))
            i += 1; continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            cierra(); items.append(("titulo", inline(m.group(2)))); i += 1; continue
        if s.startswith("|") and i + 1 < len(lin) and re.match(r"^\s*\|?\s*:?-{2,}", lin[i + 1]):
            cierra()
            bloque = []
            while i < len(lin) and lin[i].strip().startswith("|"):
                bloque.append(lin[i]); i += 1
            items.append(("tabla", _tabla_md(bloque))); continue
        m = _ITEM.match(l)
        if m:
            cierra()
            texto = [m.group(2)]
            i += 1
            while i < len(lin) and lin[i].strip() and not _ITEM.match(lin[i]) and not lin[i].strip().startswith(("#", "|", "$$")):
                texto.append(lin[i].strip()); i += 1
            items.append(("vineta", inline(" ".join(texto)))); continue
        par.append(s); i += 1
    cierra()
    return items


# ---------------------------------------------------------------------------
# Flujo con espaciado
# ---------------------------------------------------------------------------

class Flujo:
    """Acumula el flujo LaTeX de una hoja: párrafos, títulos, viñetas, fórmulas, bloques y saltos de página.

    Deja **una línea en blanco** (``\\vskip\\baselineskip``, una celda) antes de cada título, antes y después de cada
    bloque (tabla, figura, Gantt) y entre un bloque y el texto; el texto seguido no lleva aire. Al principio de página
    TeX descarta el espacio sobrante, así que no se acumula."""

    def __init__(self, directorio: Path, prefijo: str = PREF_POR_OMISION, nombre: str = "x"):
        self.dir = Path(directorio)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prefijo = prefijo
        self.nombre = nombre
        self.partes = ["% Generado por hoja_examen_flujo.py\n"
                       "\\lineskiplimit=-\\maxdimen\\parindent=0pt\\parskip=0pt\\relax\n"]
        self.ultimo = None          # None | 'titulo' | 'texto' | 'bloque'
        self._enc = None            # encabezado en curso (título + texto breve) por si el bloque que sigue es apaisado
        self.n = 0
        self.avisos: list[str] = []
        self.medidas: dict = {}      # {fórmula: (alto_pt, ancho_pt)} medidas con TeX (ver mide_formulas)

    # --- aire -----------------------------------------------------------------
    def _aire(self, tipo: str):
        if self.ultimo is None or self.ultimo == "titulo" and tipo != "titulo":
            hay = False
        elif tipo == "titulo":
            hay = self.ultimo in ("texto", "bloque", "titulo")
        elif tipo == "bloque":
            hay = self.ultimo in ("texto", "bloque")
        else:                                   # texto
            hay = self.ultimo == "bloque"
        if hay:
            self.partes.append("\\vskip\\baselineskip\n")
        self.ultimo = tipo

    # --- texto ----------------------------------------------------------------
    def par(self, tex: str):
        self._anota_encabezado(tex)
        self._aire("texto")
        self.partes.append("\\noindent " + tex + "\\par\n")

    def titulo(self, tex: str):
        previo, marca = self.ultimo, len(self.partes)
        self._aire("titulo")
        self._enc = {"previo": previo, "inicio": marca, "items": []}
        self._anota_encabezado("\\textbf{" + tex + "}")
        self.partes.append("\\noindent\\textbf{" + tex + "}\\par\n")

    # Regla automática: si el título y el texto breve que preceden a un bloque apaisado caben en su hoja, viajan con él
    _CARS_LINEA = 100        # caracteres por línea (estimación por lo bajo para la hoja girada, 48 celdas)
    _MAX_LINEAS_ENC = 6

    def _anota_encabezado(self, tex: str):
        if self._enc is None:
            return
        plano = re.sub(r"\\[a-zA-Z]+\*?|[{}$\\]", "", tex)
        n = max(1, math.ceil(len(plano) / self._CARS_LINEA))
        self._enc["items"].append((tex, n))
        if sum(k for _, k in self._enc["items"]) > self._MAX_LINEAS_ENC:
            self._enc = None

    def vinetas(self, items):
        for it in items:
            self.vineta(it)

    def vineta(self, tex: str):
        marca = r"\hspace*{0.3em}$\bullet$\hspace{0.5em}" + tex
        self._anota_encabezado(r"\hangindent=1.4em\hangafter=1 " + marca)
        self._aire("texto")
        self.partes.append(r"\noindent\hangindent=1.4em\hangafter=1 " + marca + "\\par\n")

    def formula(self, mates: str):
        """Fórmula centrada en un bloque de líneas enteras (ver ``formula_celdas``)."""
        self._enc = None
        self._aire("texto")
        self.n += 1
        nombre = f"{self.nombre}_f{self.n:03d}"
        medida = self.medidas.get(mates)
        formula_celdas(mates, medida=medida if medida and medida[0] > 0 else None).guarda(self.dir / f"{nombre}.tex")
        self.partes.append(f"\\input{{{self.prefijo}{nombre}.tex}}\n")

    def salto(self):
        self._enc = None
        self.partes.append("\\newpage\n")
        self.ultimo = None

    # --- bloques ---------------------------------------------------------------
    def bloque(self, b, nombre: str):
        """Un bloque apaisado ocupa una hoja entera: salto de página antes y después, sin líneas de aire."""
        enc, self._enc = self._enc, None
        if b.apaisado:
            if enc and self.ultimo in ("titulo", "texto") and \
                    b.n_filas + sum(k for _, k in enc["items"]) + 1 <= ANCHO_UTIL_CELDAS:
                del self.partes[enc["inicio"]:]          # el encabezado deja la hoja anterior y se va con el bloque
                self.ultimo = enc["previo"]
                b.con_encabezado(enc["items"])
            if self.ultimo is not None:
                self.partes.append("\\newpage\n")
            self.ultimo = "bloque"
        else:
            self._aire("bloque")
        b.guarda(self.dir / f"{nombre}.tex")
        self.partes.append(f"\\input{{{self.prefijo}{nombre}.tex}}\n")
        if b.apaisado:
            self.partes.append("\\newpage\n")
            self.ultimo = None

    def pdf(self, ruta: Path, nombre: str, **kw):
        b = figura_celdas(ruta, ruta_latex=f"{self.prefijo}{Path(ruta).name}", **kw)
        self.bloque(b, f"{nombre}_bloque")

    def figura(self, fig, nombre: str):
        import matplotlib.pyplot as plt
        ruta = self.dir / f"{nombre}.pdf"
        fig.savefig(ruta, transparent=True)
        plt.close(fig)
        self.pdf(ruta, nombre)

    def tabla(self, df: pd.DataFrame, nombre: str, **kw):
        """Tabla en uno o más bloques: si no cabe a lo ancho se reparten las columnas; a lo alto, las filas."""
        for k, trozo in enumerate(_trozos_de_tabla(df, kw)):
            self.bloque(trozo, f"{nombre}_{k + 1}" if k else nombre)

    def escribe(self, fichero: str):
        ruta = self.dir / fichero
        ruta.write_text("".join(self.partes), encoding="utf-8")
        return ruta


def _numerica(serie: pd.Series) -> bool:
    """Columna de valores (números, porcentajes, operaciones como ``(2 + 4×3)/6 = 3``…): va alineada a la derecha.
    Los huecos, «—», «∞» y «...» no cuentan; si la mayoría de las celdas con contenido son numéricas, toda la columna lo es."""
    vals = [v.strip() for v in serie.astype(str) if v.strip() not in ("", "—", "∞", "−∞", "...", "nan")]
    if not vals:
        return bool(len(serie))
    def valor(v):
        letras = sum(ch.isalpha() for ch in v)
        return any(ch.isdigit() for ch in v) and letras <= 0.25 * len(v)
    return sum(valor(v) for v in vals) >= 0.6 * len(vals)


def _es_matriz(df: pd.DataFrame) -> bool:
    """Tabla de marcas (booleanos, 0/1 o ×): se dibuja con casillas de una celda, sin texto largo."""
    if df.empty or df.shape[1] < 3:
        return False
    vals = pd.unique(df.to_numpy().ravel())
    return all(isinstance(v, (bool, np.bool_)) or v in (0, 1, "×", "✓", "") for v in vals)


def _marcas(df: pd.DataFrame) -> pd.DataFrame:
    """Matriz de marcas → texto: ``×`` para verdadero, ``1`` para 1 y casilla vacía para falso/0."""
    def f(v):
        if isinstance(v, (bool, np.bool_)):
            return "×" if v else ""
        if isinstance(v, str):
            return v
        return "1" if v == 1 else ""
    return df.apply(lambda col: col.map(f))


def _literal(df: pd.DataFrame) -> pd.DataFrame:
    """Valores tal cual (ceros incluidos): vacío para ausentes, enteros sin decimales, booleanos como ×."""
    def f(v):
        if isinstance(v, (bool, np.bool_)):
            return "×" if v else ""
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            return ""
        if isinstance(v, (float, np.floating)):
            return f"{v:.2f}".rstrip("0").rstrip(".")
        return str(v)
    return df.apply(lambda col: col.map(f))


MAX_FILAS_TABLA = 60          # más filas que esto (p. ej. simulaciones Monte Carlo): se muestran las primeras y las últimas


def _trozos_de_tabla(df: pd.DataFrame, kw: dict):
    from pmule import limpia_tabla
    casillas = kw.pop("casillas", False)
    if casillas and not _es_matriz(df):
        df = _literal(df)
        kw["_forzar_casillas"] = True
    if _es_matriz(df) or kw.pop("_forzar_casillas", False):
        # casillas: todas las columnas del mismo ancho (el de la cabecera más ancha), líneas en todas las filas y columnas
        from hoja_examen import ESCALA_CABECERA, _celdas_para
        if not casillas:
            df = _marcas(df)
        from hoja_examen import _ancho_texto_cm

        def celdas(t, esc=1.0):          # una celda si el texto cabe sin holgura (marcas, letras, números cortos)
            return 1 if _ancho_texto_cm(t, esc) <= 0.44 else _celdas_para(t, esc)
        ancho = max([1] + [celdas(str(c), ESCALA_CABECERA) for c in df.columns]
                    + ([celdas(str(v)) for v in df.to_numpy().ravel()] if casillas else []))
        exacto = {str(c): ancho for c in df.columns}
        if kw.get("indice", True) and isinstance(df.index, pd.Index):
            exacto["__indice__"] = max([celdas(str(i)) for i in df.index] + [celdas(str(df.index.name or ""), ESCALA_CABECERA)])
        kw = {"reglas": "completa", "ancho_exacto": exacto,
              "alinear": {str(c): "c" for c in df.columns}, **kw}
    inf = {}                                           # limpia_tabla no admite infinitos: se pone ∞ al final
    d0 = df.copy()
    for c in d0.columns:
        if pd.api.types.is_numeric_dtype(d0[c]):
            mas, menos = np.isposinf(d0[c].astype(float)), np.isneginf(d0[c].astype(float))
            if mas.any() or menos.any():
                inf[c] = (mas.values, menos.values)
                d0[c] = d0[c].astype(float).where(~(mas | menos))
    t = limpia_tabla(d0) if not d0.empty else d0.copy()
    for c, (mas, menos) in inf.items():
        t[c] = t[c].astype(object)
        t.loc[mas, c] = "∞"
        t.loc[menos, c] = "−∞"
    if isinstance(t.columns, pd.MultiIndex):
        t.columns = [" ".join(str(x) for x in c if str(x) and not str(x).startswith("Unnamed")) for c in t.columns]
    t.columns = [str(c) for c in t.columns]
    t = t.astype(object).where(t.notna(), "—").astype(str)
    if len(t) > MAX_FILAS_TABLA:         # como hace pandas en el cuaderno: primeras y últimas filas con una de puntos suspensivos
        k5 = MAX_FILAS_TABLA // 12 or 1
        puntos = pd.DataFrame([["..."] * len(t.columns)], columns=t.columns, index=["..."])
        t = pd.concat([t.head(k5), puntos, t.tail(k5)])
    indice = not isinstance(df.index, pd.RangeIndex) or kw.get("indice", False)
    kw = {"indice": indice, "reglas": "columnas", "apaisado": False, **kw}
    kw["alinear"] = {**({} if "ancho_min" in kw else {c: "r" for c in t.columns if _numerica(t[c])}), **kw.get("alinear", {})}
    for c in list(t.columns):            # una columna que no cabe ni apaisada (texto larguísimo): se acorta con "…"
        def entra(col):
            try:
                tabla_celdas(t[[c]].assign(**{c: col}), **{**kw, "apaisado": True, "comprobar_alto": False,
                                                          "alinear": {a: v for a, v in kw["alinear"].items() if a == c}})
                return True
            except ValueError:
                return False
        col = t[c]
        n = int(col.str.len().max() or 0)
        while n > 4 and not entra(col):
            n = int(n * 0.85)
            col = t[c].map(lambda v: v if len(v) <= n else v[:max(n - 1, 1)] + "…")
        t[c] = col

    def grupos_para(apaisado):
        """Columnas repartidas en grupos que caben a lo ancho (en vertical o en apaisado)."""
        k2 = {**kw, "apaisado": apaisado, "comprobar_alto": False}
        grupos, actual = [], []
        for c in t.columns:
            prueba = actual + [c]
            try:
                tabla_celdas(t[prueba], **{**k2, "alinear": {a: v for a, v in k2["alinear"].items() if a in prueba}})
                actual = prueba
            except ValueError:
                if actual:
                    grupos.append(actual)
                actual = [c]
        if actual:
            grupos.append(actual)
        return grupos, {**k2, "comprobar_alto": True}

    def cabe(g, k_):
        try:
            tabla_celdas(t[g], **{**k_, "comprobar_alto": False, "alinear": {a: v for a, v in k_["alinear"].items() if a in g}})
            return True
        except ValueError:
            return False

    grupos, k = grupos_para(False)
    if len(grupos) > 1 or not all(cabe(g, k) for g in grupos):
        # más ancha que la hoja: apaisada, si así cabe en menos trozos (o si una sola columna no cabe en vertical)
        g2, k2 = grupos_para(True)
        if len(g2) < len(grupos) or (len(g2) == len(grupos) and not all(cabe(g, k) for g in grupos)):
            grupos, k = g2, k2
    max_filas = (ANCHO_UTIL_CELDAS - 2) if k["apaisado"] else ALTO_UTIL_CELDAS - 3
    for g in grupos:
        for i in range(0, max(len(t), 1), max_filas):
            yield tabla_celdas(t[g].iloc[i:i + max_filas], **{**k, "alinear": {a: v for a, v in k["alinear"].items() if a in g}})


def mide_formulas(lista: list[str]) -> dict:
    """Alto (altura + profundidad) y ancho, en pt, de cada fórmula en modo display, medidos con un solo pdflatex.
    Devuelve ``{fórmula: (alto_pt, ancho_pt)}``; las que TeX no consigue medir no aparecen."""
    from hoja_examen import prepara_formula
    unicas = list(dict.fromkeys(lista))
    if not unicas:
        return {}
    L = [r"\documentclass[10pt]{article}", r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}",
         r"\usepackage{amsmath,amssymb,textcomp}", r"\begin{document}", r"\scrollmode"]
    for i, m in enumerate(unicas):
        L.append(rf"\setbox0\hbox{{$\displaystyle {prepara_formula(m)}$}}\typeout{{FM{i}:\the\ht0:\the\dp0:\the\wd0}}")
    L.append(r"\end{document}")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "m.tex").write_text("\n".join(L), encoding="utf-8")
        p = subprocess.run(["pdflatex", "-interaction=scrollmode", "m.tex"], cwd=d, capture_output=True, text=True)
    out = {}
    for m in re.finditer(r"FM(\d+):([-\d.]+)pt:([-\d.]+)pt:([-\d.]+)pt", p.stdout):
        out[unicas[int(m.group(1))]] = (float(m.group(2)) + float(m.group(3)), float(m.group(4)))
    return out


# ---------------------------------------------------------------------------
# TikZ → PDF
# ---------------------------------------------------------------------------

def compila_tikz_pdf(codigo: str, librerias: str, plano: bool, destino: Path):
    """Compila un ``tikzpicture`` a un PDF recortado (usa el mismo preámbulo que los cuadernos)."""
    import pmule
    original, preambulo = pmule._svgs_de_tikz, pmule._preambulo_tikz
    # sin margen alrededor: el recorte del PDF es exactamente el rectángulo del dibujo (los de rejilla usan \useasboundingbox)
    pmule._preambulo_tikz = lambda lib, plano=False: preambulo(lib, plano).replace("border=4pt", "border=0pt")
    try:
        pmule._compila_tikz([codigo], librerias, str(destino), plano)
    finally:
        pmule._svgs_de_tikz, pmule._preambulo_tikz = original, preambulo


# ---------------------------------------------------------------------------
# Cuaderno → flujo
# ---------------------------------------------------------------------------

def eventos_a_flujo(cap, flujo: Flujo, nombre: str):
    """Vuelca los eventos capturados de un cuaderno en el flujo. Los que no sabe traducir van a ``flujo.avisos``."""
    n_t = n_f = n_tab = 0
    flujo.medidas = mide_formulas([d for ev in cap.eventos if ev.tipo == "md"
                                   for t, d in md_a_items(ev.dato) if t == "formula"])
    for ev in cap.eventos:
        if ev.tipo == "md":
            for tipo, dato in md_a_items(ev.dato):
                if tipo == "titulo":
                    flujo.titulo(dato)
                elif tipo == "par":
                    flujo.par(dato)
                elif tipo == "vineta":
                    flujo.vineta(dato)
                elif tipo == "formula":
                    flujo.formula(dato)
                elif tipo == "salto":
                    flujo.salto()
                elif tipo == "tabla":
                    n_tab += 1
                    flujo.tabla(dato, f"{nombre}_tabmd{n_tab}", indice=False)
        elif ev.tipo == "tabla":
            n_tab += 1
            try:
                flujo.tabla(ev.dato, f"{nombre}_tab{n_tab}", casillas=ev.info == "casillas")
            except Exception as e:           # noqa: BLE001
                flujo.avisos.append(f"celda {ev.celda}: tabla no encajada ({type(e).__name__}: {str(e)[:80]})")
        elif ev.tipo == "tikz":
            for codigo, libs, plano, *resto in ev.dato:
                info = (resto[0] if resto else None) or {}
                n_t += 1
                ruta = flujo.dir / f"{nombre}_tikz{n_t:02d}.pdf"
                try:
                    ruta.with_suffix(".tikz").write_text(str(codigo), encoding="utf-8")     # para inspeccionarlo
                    compila_tikz_pdf(codigo, libs, plano, ruta)
                    flujo.pdf(ruta, f"{nombre}_tikz{n_t:02d}", apaisado=info.get("apaisado"))
                except Exception as e:       # noqa: BLE001
                    flujo.avisos.append(f"celda {ev.celda}: TikZ no compilado ({type(e).__name__}: {str(e)[:100]})")
        elif ev.tipo == "figura":
            n_f += 1
            destino = flujo.dir / f"{nombre}_fig{n_f:02d}.pdf"
            shutil.copy(ev.dato, destino)
            flujo.pdf(destino, f"{nombre}_fig{n_f:02d}")
        elif ev.tipo in ("html", "otro"):
            flujo.avisos.append(f"celda {ev.celda}: salida {ev.tipo} no traducida ({str(ev.dato)[:60]!r})")


def genera_ejercicio(num: str, dir_salida: Path, prefijo: str = PREF_POR_OMISION) -> dict:
    """Ejecuta ``notebooks/Ejercicio_<num>.py`` y escribe en ``dir_salida`` ``ej<num>_flujo.tex`` más sus figuras.

    Devuelve ``{'tex': ruta, 'avisos': [...], 'errores': [...]}``."""
    from hoja_examen_nb import ejecuta_cuaderno
    nombre = f"ej{num}"
    cap, errores = ejecuta_cuaderno(num, Path(dir_salida) / "_tmp_figs")
    flujo = Flujo(dir_salida, prefijo, nombre)
    eventos_a_flujo(cap, flujo, nombre)
    ruta = flujo.escribe(f"{nombre}_flujo.tex")
    shutil.rmtree(Path(dir_salida) / "_tmp_figs", ignore_errors=True)
    return {"tex": ruta, "avisos": flujo.avisos, "errores": errores}
