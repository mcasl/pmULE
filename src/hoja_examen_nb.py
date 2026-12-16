"""Ejecuta un cuaderno jupytext (notebooks/Ejercicio_NN.py) y captura *lo que mostraría* como una lista de eventos.

Es la primera mitad de la canalización «cuaderno → hoja de examen cuadriculada»; la segunda (eventos → bloques de
rejilla y flujo LaTeX) está en ``hoja_examen_flujo.py``.

Eventos (``Evento.tipo``): ``md`` (texto Markdown), ``tabla`` (DataFrame o Styler), ``tikz`` (lista de códigos TikZ, un
fotograma cada uno; los ``pinta_tikz`` y los grafos), ``figura`` (figura de matplotlib, ya como PDF en ``dir``),
``html`` (HTML que no se sabe traducir; se guarda por si contiene fotogramas TikZ) y ``otro``.

No es el ejecutor de pruebas (``tests_ejercicios.nb_runner``, que anula las salidas): aquí las salidas **son** el
resultado y hace falta ``pdflatex`` para compilarlas después.
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import io
import linecache
import math
import os
import re
import shutil
import sys
import tempfile
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
NOTEBOOKS = REPO / "notebooks"
SEED = 20261011
_FICTICIO = re.compile(r"<svg data-tikz=\"(\d+)\"/>")
_B64 = re.compile(r"data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)")


def _ids_de(texto: str) -> list[int]:
    """Números de fotograma TikZ citados en un texto: directamente o en imágenes ``data:`` en base64."""
    import base64
    texto = str(texto)
    ids = [(m.start(), int(m.group(1))) for m in _FICTICIO.finditer(texto)]
    for m in _B64.finditer(texto):
        try:
            ids += [(m.start(), int(i)) for i in _FICTICIO.findall(base64.b64decode(m.group(1)).decode("utf8", "ignore"))]
        except ValueError:
            pass
    return list(dict.fromkeys(i for _, i in sorted(ids)))


def _fotogramas(html: str, cap) -> list:
    """Fotogramas de un HTML con imágenes: de los visores paso a paso (``pmule-pasos``) y del calendario
    (``pmule-cal``) solo el primero, que es el resultado final (paso 0); en los demás casos, todos."""
    ids = _ids_de(html)
    if ids and ("pmule-pasos" in html or "pmule-cal" in html):
        ids = ids[:1]
    return [cap.codigos[i] for i in ids]


@dataclass
class Evento:
    tipo: str
    dato: object
    celda: int = -1
    info: str = ""


@dataclass
class Captura:
    eventos: list = field(default_factory=list)
    codigos: list = field(default_factory=list)       # códigos TikZ en orden de aparición
    celda: int = -1
    dir: Path | None = None
    n_fig: int = 0

    def add(self, tipo, dato, info=""):
        self.eventos.append(Evento(tipo, dato, self.celda, info))


# ---------------------------------------------------------------------------
# Lectura de celdas (código y Markdown)
# ---------------------------------------------------------------------------

_CELL_RE = re.compile(r"^# %%(.*)$")


def lee_celdas(path: Path) -> list[tuple[str, str]]:
    """[(tipo, texto)] con tipo 'md' o 'code'. El texto Markdown viene sin el prefijo ``# ``."""
    celdas, actual, tipo = [], [], None
    def cierra():
        if tipo is not None:
            celdas.append((tipo, "\n".join(actual)))
    for linea in path.read_text(encoding="utf8").splitlines():
        m = _CELL_RE.match(linea)
        if m:
            cierra()
            actual = []
            tipo = "md" if "[markdown]" in m.group(1) else ("raw" if "[raw]" in m.group(1) else "code")
            continue
        if tipo is None:
            continue                               # cabecera YAML del cuaderno
        if tipo in ("md", "raw"):
            actual.append(linea[2:] if linea.startswith("# ") else linea.lstrip("#"))
        else:
            actual.append(linea)
    cierra()
    return [(t, x) for t, x in celdas if t == "md" or (t == "code" and any(
        l.strip() and not l.strip().startswith("#") for l in x.splitlines()))]


# ---------------------------------------------------------------------------
# Captura de salidas
# ---------------------------------------------------------------------------

def _clasifica(obj, cap: Captura):
    """Convierte un objeto «mostrable» en uno o más eventos."""
    import pandas as pd
    if obj is None:
        return
    nombre = type(obj).__name__
    if isinstance(obj, (list, tuple)) and nombre in ("list", "tuple"):
        for o in obj:
            _clasifica(o, cap)
        return
    if nombre in ("Markdown", "Math", "Latex"):
        txt = getattr(obj, "data", None) or getattr(obj, "_repr_markdown_", lambda: "")()
        if nombre == "Math":
            txt = "$$" + str(txt).strip("$") + "$$"
        elif nombre == "Latex":
            txt = str(txt)
        cap.add("md", str(txt))
        return
    if isinstance(obj, str):
        cap.add("md", obj)
        return
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        cap.add("tabla", obj if isinstance(obj, pd.DataFrame) else obj.to_frame())
        return
    if nombre == "Styler":
        cap.add("tabla", obj.data, info="styler")
        return
    if nombre == "SVG":
        fot = _fotogramas(str(obj.data), cap)
        if fot:
            cap.add("tikz", fot)
            return
        cap.add("otro", nombre)
        return
    if nombre == "HTML":
        fot = _fotogramas(str(obj.data), cap)
        if fot:
            cap.add("tikz", fot, info="html")
        else:
            cap.add("html", str(obj.data))
        return
    # objetos con tabla (MatrizEnlace…) o con representación HTML/Markdown propia
    data = getattr(obj, "data", None)
    if isinstance(data, pd.DataFrame):
        cap.add("tabla", data, info=nombre)
        return
    for met, tipo in (("_repr_markdown_", "md"), ("_repr_html_", "html")):
        f = getattr(obj, met, None)
        if callable(f):
            try:
                r = f()
            except Exception:            # noqa: BLE001
                continue
            if r:
                fot = _fotogramas(str(r), cap)
                if fot:
                    cap.add("tikz", fot, info=nombre)
                else:
                    cap.add(tipo, str(r), info=nombre)
                return
    cap.add("otro", nombre)


def _guarda_figuras(cap: Captura):
    import matplotlib.pyplot as plt
    for num in plt.get_fignums():
        fig = plt.figure(num)
        cap.n_fig += 1
        ruta = cap.dir / f"fig_{cap.n_fig:02d}.pdf"
        from hoja_examen import figura_a_rejilla
        try:
            figura_a_rejilla(fig)                       # transparente, tamaño en celdas y ejes sobre la rejilla
            fig.savefig(ruta, transparent=True)
        except Exception:                               # noqa: BLE001
            fig.savefig(ruta, bbox_inches="tight", transparent=True)
        cap.add("figura", ruta)
    plt.close("all")


def _instala(cap: Captura):
    import IPython.display as ipd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    sys.modules.pop("jupyter_tikz", None)
    jt = types.ModuleType("jupyter_tikz")

    class TexFragment:                      # pinta_tikz(dibujo, filename)
        def __init__(self, codigo, *a, **k):
            self.codigo = codigo
        def run_latex(self, *a, **k):
            cap.codigos.append((self.codigo, "patterns", True, {"apaisado": getattr(self.codigo, "apaisado", None)}))
            return ipd.SVG(data=f'<svg data-tikz="{len(cap.codigos) - 1}"/>')
    jt.TexFragment = TexFragment
    jt.TexDocument = TexFragment
    sys.modules["jupyter_tikz"] = jt
    hr = types.ModuleType("handcalcs.render")
    sys.modules["handcalcs.render"] = hr

    def display(*objs, **k):
        for o in objs:
            _clasifica(o, cap)
    ipd.display = display
    plt.show = lambda *a, **k: _guarda_figuras(cap)

    import pmule
    pmule.display = display
    pmule.TexFragment = TexFragment
    def svgs(codigos, librerias="calc,arrows.meta", guardar=None, plano=False):
        out = []
        for c in codigos:
            cap.codigos.append((c, librerias, plano, {"apaisado": getattr(c, "apaisado", None)}))
            out.append(f'<svg data-tikz="{len(cap.codigos) - 1}"/>')
        return out
    pmule._svgs_de_tikz = svgs
    # visores que dibujan una tabla como imagen: en la hoja se da el grafo (TikZ) y la tabla como casillas de rejilla
    def grafo_y_tabla(self, durations, tabla, nombre=None):
        cap.codigos.append((self.plot_tikz_pert(durations), "calc,arrows.meta", False, None))
        cap.add("tikz", [cap.codigos[-1]], info="grafo")
        cap.add("tabla", tabla, info="casillas")

    def zad(self, durations, *a, **k):
        z = self.zaderenko(durations)
        z.index.name = "i\\j"
        grafo_y_tabla(self, durations, z)
    pmule.ProjectGraph.display_zaderenko_tikz = zad
    pmule.ProjectGraph.display_zaderenko_pasos = zad

    def cal(self, durations, *a, **k):
        cap.codigos.append((self.plot_tikz_pert(durations), "calc,arrows.meta", False, None))
        cap.add("tikz", [cap.codigos[-1]], info="grafo")
        cap.add("tabla", self.calendar(durations), info="")
    pmule.ProjectGraph.display_calendario = cal

    orig_ackoff = pmule.ProjectGraph.ackoff

    def ack(self, durations, min_durations, costs, reduction=100, *a, **k):
        r = orig_ackoff(self, durations, min_durations, costs, reduction)
        estilo = r[0]
        cap.add("tabla", getattr(estilo, "data", estilo), info="casillas")
    pmule.ProjectGraph.display_ackoff_pasos_tikz = ack
    pmule.ProjectGraph.display_ackoff_pasos = ack

    # visores de construcción del grafo: su primer fotograma lleva el cuadro de prelaciones, que ya se ha escrito antes;
    # en la hoja basta el grafo
    def solo_grafo(codigo):
        cap.codigos.append((codigo, "calc,arrows.meta", False, None))
        cap.add("tikz", [cap.codigos[-1]], info="grafo")
    pmule.ProjectGraph.display_pert_construccion = lambda self, escala=1.0, *a, **k: solo_grafo(
        self.plot_tikz_pert(False, escala))
    pmule.ProjectGraph.display_roy_construccion = lambda self, escala=1.0, tabla=None, ordenar=False, textos=None, \
        etiquetas=None, *a, **k: solo_grafo(self.plot_tikz_roy(False, escala, etiquetas=etiquetas))

    # Gantt de pmule: se redibuja con medidas de rejilla (fila = 1 celda, periodo = k celdas, barras de borde a borde)
    orig_gantt = pmule.make_gantt_tikz

    class CodigoGantt(str):
        apaisado = False

    def gantt_en_rejilla(gantt_data, extra_rows=None, extra_cols=None, params=None, precedences=None):
        from hoja_examen import ALTO_UTIL_CELDAS, ANCHO_UTIL_CELDAS, ESCALA_CABECERA, _celdas_para
        import numpy as np
        import pandas as pd
        params = dict(params or {})
        try:
            ini, dur = gantt_data["start"].astype(int), gantt_data["duration"].astype(int)
            P = int(params.get("number_of_periods", (ini + dur).max()))
            nombres = [str(a) for a in gantt_data.index] + ([str(a) for a in extra_rows.index] if extra_rows is not None else [])
            n_nom = max([2, _celdas_para("Actividad", ESCALA_CABECERA)] + [_celdas_para(a) for a in nombres])
            n_col = 0 if extra_cols is None else extra_cols.shape[1]
            w_col = 2
            if n_col:
                w_col = max([2] + [_celdas_para(str(c)) for c in extra_cols.columns]
                            + [_celdas_para(str(v)) for v in extra_cols.to_numpy().ravel()])
            if params.get("row_totals"):
                n_col += 1
            n_act = sum(1 for a in gantt_data.index if not str(a).startswith("💤"))
            n_ext = 0 if extra_rows is None else extra_rows.shape[0]
            filas = n_act + n_ext + 1
            # celdas por periodo que necesitan los textos que van dentro (barras y filas extra): 1 cifra o 2 caben en una
            def hojas(o):
                if o is None:
                    return []
                if isinstance(o, (pd.DataFrame, pd.Series)):
                    return [s for x in np.asarray(o, dtype=object).ravel() for s in hojas(x)]
                if isinstance(o, dict):
                    return [s for x in o.values() for s in hojas(x)]
                if isinstance(o, (list, tuple, set)):       # tramos (inicio, duración, texto, relleno…): solo cuenta el texto
                    return []
                if isinstance(o, (float, np.floating)):
                    return [] if np.isnan(o) else [f"{o:.{int(params.get('inner_text_digits', 0) or 0)}f}"]
                return [str(o)]
            col_texto = params.get("inner_text")
            if isinstance(col_texto, str) and col_texto in getattr(gantt_data, "columns", []):
                col_texto = gantt_data[col_texto]                       # nombre de la columna que trae el texto de cada barra
            adentro = hojas(col_texto) + hojas(extra_rows)
            kmin = max([1] + [_celdas_para(s, 0.8) for s in adentro if len(s) > 2 and any(c.isdigit() for c in s)])
            # en vertical si cabe con lo que piden los textos; si no, apaisado (hoja entera girada) si así cabe mejor
            k = (ANCHO_UTIL_CELDAS - n_nom - n_col * w_col) // max(P, 1)
            apais = False
            if k < kmin and filas <= ANCHO_UTIL_CELDAS - 1:
                kl = (ALTO_UTIL_CELDAS - n_nom - n_col * w_col) // max(P, 1)
                if kl > k:
                    k, apais = kl, True
            k = max(k, 1)
            k = min(k, max(kmin, 2))                          # sin holgura de más: 2 celdas por periodo como mucho
            if os.environ.get("HOJA_DEBUG"):
                with open(os.environ["HOJA_DEBUG"], "a") as fh:
                    fh.write(f"P={P} n_nom={n_nom} n_col={n_col} w_col={w_col} kmin={kmin} k={k} apais={apais} "
                             f"filas={filas} n={len(adentro)} max={max(adentro, key=len) if adentro else ''} "
                             f"extra_rows={type(extra_rows).__name__} {getattr(extra_rows, 'shape', '')}\n")
            params.update(row_height=0.5, period_width=0.5 * k, names_width=0.5 * n_nom, extra_cols_width=0.5 * w_col,
                          activity_relative_height=1.0, activity_inner_text_style=r"\footnotesize")
            codigo = orig_gantt(gantt_data, extra_rows, extra_cols, params, precedences)
            # caja exacta (nombres + periodos + columnas extra; cabecera + filas): sin ella los trazos, flechas y textos
            # que sobresalen mueven el recorte del PDF y el dibujo deja de caer sobre la rejilla
            x0, x1 = -0.5 * n_nom, 0.5 * (k * P + n_col * w_col)
            caja = f"\\useasboundingbox ({x0:g},0.5) rectangle ({x1:g},{-0.5 * (n_act + n_ext):g});"
            marca = "\\begin{tikzpicture}[>= latex, scale=1]"
            if marca in codigo:
                codigo = codigo.replace(marca, marca + "\n" + caja, 1)
            salida = CodigoGantt(codigo)
            salida.apaisado = apais
            return salida
        except Exception:                                    # noqa: BLE001  (si algo no cuadra, se deja como está)
            if os.environ.get("HOJA_DEBUG"):
                import traceback
                with open(os.environ["HOJA_DEBUG"], "a") as fh:
                    fh.write("EXCEPCION gantt: " + traceback.format_exc() + "\n")
            return orig_gantt(gantt_data, extra_rows, extra_cols, dict(params), precedences)
    pmule.make_gantt_tikz = gantt_en_rejilla

    # --- Roy sobre la rejilla: nodos de 3 x 1,5 cm (casillas de 1 x 0,5 cm) con el centro en múltiplos de media celda ---
    PG = pmule.ProjectGraph
    PG._ROY_ANCHO, PG._ROY_ALTO = 1.5, 1.5          # 3 x 3 celdas: casillas de una celda (como las tablas de la hoja)
    PG._ROY_ALTO_FILA = PG._ROY_ALTO_NOMBRE = 0.5
    orig_disp = getattr(pmule, "_disposicion_orig", pmule._disposicion_capas)
    pmule._disposicion_orig = orig_disp

    def disposicion_en_rejilla(nodos, aristas, anchos_etiqueta=None, separacion=0.35, hueco=0.5):
        roy = bool(nodos) and all(tuple(v) == (1.5, 1.5) for v in nodos.values())
        if roy:                                  # holgura para que el ajuste a la rejilla no junte nodos
            separacion, hueco = max(separacion, 0.9), 1.0
        tr = orig_disp(nodos, aristas, anchos_etiqueta, separacion, hueco)
        if roy and tr:
            # nodos de 3 x 3 celdas: los bordes caen en la rejilla si el centro está a un cuarto de cm de ella
            tr["pos"] = {n: (round((x - 0.25) / 0.5) * 0.5 + 0.25, round((y - 0.25) / 0.5) * 0.5 + 0.25)
                         for n, (x, y) in tr["pos"].items()}
        return tr
    pmule._disposicion_capas = disposicion_en_rejilla

    def caja_roy(codigo):
        """``\\useasboundingbox`` exacto (nodos, y el texto inferior si lo hay) para que el recorte caiga en la rejilla."""
        nodos = re.findall(r"\(r\d+\) at \((-?[\d.]+)cm, (-?[\d.]+)cm\)", codigo)
        if not nodos:
            return codigo
        xs = [float(x) for x, _ in nodos]
        ys = [float(y) for _, y in nodos]
        x0, x1, y0, y1 = min(xs) - 0.75, max(xs) + 0.75, min(ys) - 0.75, max(ys) + 0.75
        t = re.search(r"anchor=north, font=\\small, align=center\] at \((-?[\d.]+)cm, (-?[\d.]+)cm\)", codigo)
        if t:
            y0 = min(y0, math.floor((float(t.group(2)) - 1.2) / 0.5) * 0.5)
        caja = f"\\useasboundingbox ({x0:g},{y1:g}) rectangle ({x1:g},{y0:g});"
        cab, resto = codigo.split("\n", 1)
        return cab + "\n" + caja + "\n" + resto
    orig_roy = getattr(PG, "_roy_orig", PG.plot_tikz_roy_pasos)
    PG._roy_orig = orig_roy

    def roy_pasos(self, *a, **k):
        r = orig_roy(self, *a, **k)
        if isinstance(r, list):
            return [caja_roy(c) if isinstance(c, str) else c for c in r]
        return caja_roy(r) if isinstance(r, str) else r
    PG.plot_tikz_roy_pasos = roy_pasos

    # los visores paso a paso de nivelación y asignación repiten, en pequeño, el Gantt final que viene justo después
    pmule.ProjectGraph.display_nivelar_pasos_tikz = lambda self, *a, **k: None
    pmule.ProjectGraph.display_asignar_pasos_tikz = lambda self, *a, **k: None

    # el visor de rutas son imágenes: en la hoja interesa la matriz de rutas, que se dibuja con casillas
    pmule.ProjectGraph.display_rutas = lambda self, grafo="pert", *a, **k: display(self.path_matrix(dummies=False))
    return pmule


def _patch_chdir(ns):
    real = os.chdir
    fallback = Path(tempfile.gettempdir()) / "pmule_nb_tmp"
    fallback.mkdir(exist_ok=True)
    def chdir(p):
        p = os.path.expanduser(str(p))
        real(p if os.path.isdir(p) else fallback)
    proxy = types.ModuleType("os")
    proxy.__dict__.update(os.__dict__)
    proxy.chdir = chdir
    real_import = builtins.__import__
    def fake_import(name, *a, **k):
        return proxy if name == "os" else real_import(name, *a, **k)
    ns["__builtins__"] = dict(vars(builtins), __import__=fake_import)


def _exec_con_ultima_expresion(codigo: str, nombre: str, ns: dict):
    """Como Jupyter: ejecuta la celda y devuelve el valor de su última expresión (si lo es y no acaba en ``;``)."""
    arbol = ast.parse(codigo, nombre)
    ultimo = None
    if arbol.body and isinstance(arbol.body[-1], ast.Expr) and not codigo.rstrip().endswith(";"):
        ultimo = ast.Expression(arbol.body.pop().value)
    exec(compile(arbol, nombre, "exec"), ns)
    if ultimo is not None:
        return eval(compile(ultimo, nombre, "eval"), ns)
    return None


def ejecuta_cuaderno(num: str, dir_salida: Path, parar_en_error: bool = False) -> tuple[Captura, list]:
    """Ejecuta ``notebooks/Ejercicio_<num>.py``; devuelve (captura, errores). Las figuras PDF van a ``dir_salida``."""
    path = NOTEBOOKS / f"Ejercicio_{num}.py"
    dir_salida.mkdir(parents=True, exist_ok=True)
    cap = Captura(dir=dir_salida)
    pmule = _instala(cap)
    import numpy as np, random
    np.random.seed(SEED); random.seed(SEED)
    ns = {"__name__": "__nb__", "__file__": str(path)}
    errores = []
    cwd = os.getcwd()
    work = Path(tempfile.mkdtemp(prefix="pmule_hoja_"))
    for entry in NOTEBOOKS.iterdir():
        if entry.is_dir() and not entry.name.startswith((".", "_", "scratch", "Ejercicio_")):
            (work / entry.name).symlink_to(entry, target_is_directory=True)
    os.chdir(work)
    _patch_chdir(ns)
    try:
        for i, (tipo, texto) in enumerate(lee_celdas(path)):
            cap.celda = i
            if tipo == "md":
                cap.add("md", texto)
                continue
            if tipo == "raw":
                continue
            buf = io.StringIO()
            fn = f"Ejercicio_{num}[c{i}]"          # inspect.getsource (handcalcs, dataclasses…) lo necesita
            linecache.cache[fn] = (len(texto), None, texto.splitlines(True), fn)
            try:
                with contextlib.redirect_stdout(buf), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    valor = _exec_con_ultima_expresion(texto, f"Ejercicio_{num}[c{i}]", ns)
                    _clasifica(valor, cap)
                    _guarda_figuras(cap)
            except Exception as exc:            # noqa: BLE001
                errores.append((i, type(exc).__name__, str(exc)[:200]))
                if parar_en_error:
                    break
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
    return cap, errores
