"""Hoja de respuestas de un examen: tablas TikZ dibujadas desde la ficha, vacías o con la solución.

Las coordenadas de cada tabla (origen_cm) son relativas al origen de la hoja (examen.origen_hoja_cm), que es donde
empieza la rejilla del fondo de la plantilla; la geometría que usa la corrección sale de la misma ficha.
"""
from __future__ import annotations

from .ficha import Ficha

_NEGRITA_AZUL = r"\normalsize\bfseries\color{blue}"


def geometria(ficha: Ficha) -> dict[str, tuple[float, float, float, float]]:
    """Caja (x0, y0, x1, y1) en cm sobre la hoja de cada casilla."""
    return {i: c.caja_cm for i, c in ficha.casillas.items()}


def _caja(x, y, colw, rowh, etq, cab, val):
    W, H = sum(colw), sum(rowh)
    d = [f"\\fill[white] ({x:.3f}cm,{-y:.3f}cm) rectangle ({x + W:.3f}cm,{-(y + H):.3f}cm);"]
    for r in range(1, len(rowh)):
        yy = y + sum(rowh[:r])
        lw = "0.7pt" if r == cab else "0.4pt"
        d.append(f"\\draw[line width={lw}] ({x:.3f}cm,{-yy:.3f}cm) -- ({x + W:.3f}cm,{-yy:.3f}cm);")
    for c in range(1, len(colw)):
        xx = x + sum(colw[:c])
        d.append(f"\\draw[line width=0.4pt] ({xx:.3f}cm,{-y:.3f}cm) -- ({xx:.3f}cm,{-(y + H):.3f}cm);")
    d.append(f"\\draw[line width=0.7pt] ({x:.3f}cm,{-y:.3f}cm) rectangle ({x + W:.3f}cm,{-(y + H):.3f}cm);")
    for (r, c), txt in etq.items():
        cx, cy = x + sum(colw[:c]) + colw[c] / 2, y + sum(rowh[:r]) + rowh[r] / 2
        d.append(f"\\node[align=center,text width={colw[c] - 0.12:.2f}cm,inner sep=0pt] at ({cx:.3f}cm,{-cy:.3f}cm) "
                 f"{{\\scriptsize\\hyphenpenalty=10000\\exhyphenpenalty=10000 {txt}}};")
    for (r, c), txt in val.items():
        cx, cy = x + sum(colw[:c]) + colw[c] / 2, y + sum(rowh[:r]) + rowh[r] / 2
        d.append(f"\\node[inner sep=0pt] at ({cx:.3f}cm,{-cy:.3f}cm) {{{_NEGRITA_AZUL}{txt}}};")
    return d


def _titulo(x, y, txt):
    return [f"\\node[anchor=west,inner sep=0pt] at ({x:.3f}cm,{-(y + 0.25):.3f}cm) {{\\footnotesize\\textbf{{{txt}}}}};"]


def _dibujo_tabla(t: dict, ficha: Ficha, solucion: bool) -> list[str]:
    x, y = (float(v) for v in t["origen_cm"])
    filas, columnas = list(t["filas"]), list(t["columnas"])
    etiquetas = bool(t.get("etiquetas_filas", True))
    cabecera = bool(t.get("cabecera", True))
    off_c, off_f = int(etiquetas), int(cabecera)
    etq: dict[tuple[int, int], str] = {}
    if cabecera:
        textos = t.get("cabecera_textos") or [f"\\textbf{{{c}}}" for c in columnas]
        etq.update({(0, j + off_c): txt for j, txt in enumerate(textos)})
        if etiquetas and t.get("esquina"):
            etq[(0, 0)] = t["esquina"]
    if etiquetas:
        textos = t.get("etiquetas_texto") or [f"\\textbf{{{f}}}" for f in filas]
        etq.update({(i + off_f, 0): txt for i, txt in enumerate(textos)})
    val: dict[tuple[int, int], str] = {}
    if solucion:
        plantilla = t.get("id_plantilla", "{nombre}.{fila}.{col}")
        for i, f in enumerate(filas):
            for j, c in enumerate(columnas):
                cas = ficha.casillas[plantilla.format(nombre=t["nombre"], fila=f, col=c)]
                if cas.esperado is not None:
                    val[(i + off_f, j + off_c)] = cas.esperado
    d = []
    if t.get("titulo"):
        d += _titulo(x, y - 0.5, t["titulo"])
    d += _caja(x, y, list(t["ancho_cols_cm"]), list(t["alto_filas_cm"]), etq, off_f, val)
    return d


def tablas_tikz(ficha: Ficha, solucion: bool = False, cuadricula: bool = True) -> str:
    """Página LaTeX con las tablas; cuadricula=False apaga la rejilla del fondo desde esa página."""
    ox, oy = (ficha.examen.get("origen_hoja_cm") or (0.0, 0.0))
    d: list[str] = []
    clave = "titulo_hoja_solucion" if solucion else "titulo_hoja"
    if ficha.examen.get(clave):
        px, py = ficha.examen.get("titulo_hoja_pos_cm", (0.5, 4.0))
        d += _titulo(px, py, ficha.examen[clave])
    for t in ficha.tablas:
        d += _dibujo_tabla(t, ficha, solucion)
    return ("\\newpage\n" + ("" if cuadricula else "\\cuadriculadofalse\n") + "\\null\n"
            "\\begin{tikzpicture}[remember picture,overlay,shift={(current page.north west)},"
            f"xshift={ox}cm,yshift=-{oy}cm]\n" + "\n".join(d) + "\n\\end{tikzpicture}\n")
