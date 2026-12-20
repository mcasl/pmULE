"""Genera, desde una ficha, el enunciado y la solución de un examen en hoja cuadriculada, con la hoja de respuestas al final.

Cada variante (enunciado, solución) es un cuaderno ``.py`` ejecutado con la tubería de ``hoja_examen_nb`` y
``hoja_examen_flujo``; a su salida se le añade la página con la tabla de muestras girada (si el cuaderno la produce) y la
hoja de respuestas de la ficha, y se escribe el ``.lyx`` con la cabecera rellena. Con ``lyx=True`` se compila el PDF.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .ficha import Ficha, carga_ficha
from .hoja_respuestas import tablas_tikz

RAIZ = Path(__file__).resolve().parents[2]
PLANTILLA_POR_OMISION = "plantillas_examen/EIIIA/hoja_examen_EIIIA.lyx"
LYX = "/Applications/LyX.app/Contents/MacOS/lyx"
_MARCA = "@@RESULTADO@@"
_NUM = re.compile(r"^\s*(\d+)\.\s+")


def rellena_cabecera(lyx: str, fecha: str, total: bool = True) -> str:
    """Rellena la cabecera de la plantilla EIIIA: fecha, «HOJA N.º k DE n», DNI/Pasaporte y paquete lastpage.

    Con total=False el total de hojas queda en blanco para escribirlo a mano.
    """
    hoja_total = r"\underline{\makebox[2cm][c]{\pageref{LastPage}}}" if total else r"\hrulefill"
    pares = [
        (r"\def\fecha{ \underline{\hspace{1cm}} / \underline{\hspace{1cm}} / \underline{\hspace{1cm} } }",
         r"\def\fecha{ " + fecha + r"\; }"),
        (r"HOJA N.º \underline{\hspace{2cm}} DE \hrulefill",
         r"HOJA N.º \underline{\makebox[2cm][c]{\thepage}} DE " + hoja_total),
        (r"GRUPO: \underline{\hspace{1cm}} ESPECIALIDAD: \hrulefill",
         r"GRUPO: \underline{\hspace{0.8cm}} DNI/Pasaporte: \hrulefill"),
        (r"\usepackage{lipsum}", (r"\usepackage{lastpage}" + "\n" if total else "") + r"\usepackage{lipsum}"),
    ]
    for a, b in pares:
        if lyx.count(a) != 1:
            raise ValueError(f"la plantilla no contiene exactamente una vez: {a}")
        lyx = lyx.replace(a, b)
    return lyx


def aplica_codigo(lyx: str, id_examen: str) -> str:
    """Pone el id del examen en el código QR de cada hoja (el QR lleva «<id>|<n.º de hoja>»)."""
    if "|" in id_examen or not id_examen.strip():
        raise ValueError(f"el id del examen no puede estar vacío ni llevar «|»: {id_examen!r}")
    viejo = r"\def\codigohoja{sin-id|}"
    if lyx.count(viejo) != 1:
        raise ValueError("la plantilla no define \\codigohoja")
    return lyx.replace(viejo, r"\def\codigohoja{" + id_examen + "|}")


LOGOS = RAIZ / "plantillas_examen" / "EIIIA" / "logos"
_LOGO_AERO = r"\def\logomuria{ \node[anchor=west] (muria) at ([xshift=2mm]titlabel.east) {\includegraphics[width=1cm]{logos/aero.png}}; }"
_TITULACION_AERO = r"\def\titulacion{ \textcolor{blue}{Grado en Ingeniería}\\[\myVSpace] \textcolor{blue}{Aeroespacial} }"
_TITULACION_BLANCO = r"\def\titulacion{  \underline{\hspace{4cm}} }"


def aplica_rutas_logos(lyx: str) -> str:
    """Pone la ruta absoluta (en este equipo) del logo del departamento, que la plantilla da relativa a su carpeta."""
    viejo = r"{logos/logoDimia.pdf}"
    if lyx.count(viejo) != 1:
        raise ValueError("la plantilla no contiene exactamente una vez el logo del departamento")
    return lyx.replace(viejo, "{" + str(LOGOS / "logoDimia.pdf") + "}")


def aplica_titulacion(lyx: str, titulacion: str, texto: list[str] | None = None) -> str:
    """Pone en la cabecera el logo de la titulación (``plantillas_examen/EIIIA/logos/<titulacion>.png|.pdf|.tikz``) y su nombre.

    Sin ``texto`` (dos líneas), «aero» conserva «Grado en Ingeniería Aeroespacial» y las demás dejan el hueco para escribirlo.
    Un logo ``.tikz`` se guarda en una caja una sola vez, porque su código define macros y se repite en cada hoja.
    """
    logo = next((p for e in (".png", ".pdf", ".tikz") if (p := LOGOS / f"{titulacion}{e}").exists()), None)
    if logo is None:
        raise ValueError(f"no hay logo para la titulación «{titulacion}» en {LOGOS}")
    nodo = r"\node[anchor=west] (muria) at ([xshift=2mm]titlabel.east) {%s}; "
    if logo.suffix == ".tikz":
        nueva = (r"\newsavebox\logotitulacion \AtBeginDocument{\sbox\logotitulacion{\resizebox{1cm}{!}{\input{" + str(logo) + r"}}}}"
                 + "\n" + r"\def\logomuria{ " + nodo % r"\usebox\logotitulacion" + "}")
    else:
        nueva = r"\def\logomuria{ " + nodo % (r"\includegraphics[width=1cm]{" + str(logo) + "}") + "}"
    if texto:
        nombre = r"\def\titulacion{ \textcolor{blue}{%s}\\[\myVSpace] \textcolor{blue}{%s} }" % tuple(texto)
    else:
        nombre = _TITULACION_AERO if titulacion == "aero" else _TITULACION_BLANCO
    for a, b in ((_LOGO_AERO, nueva), (_TITULACION_AERO, nombre)):
        if lyx.count(a) != 1:
            raise ValueError(f"la plantilla no contiene exactamente una vez: {a}")
        lyx = lyx.replace(a, b)
    return lyx


def _pagina_giro(gen: Path, nombre: str, ox: float, oy: float, titulo: str) -> tuple[str, str] | None:
    """Página apaisada con la tabla de muestras (``<nombre>_tab2.tex``), arrimada a la derecha y con sus líneas sobre la rejilla.

    Devuelve (línea \\input a sustituir, código de la página) o None si el cuaderno no produjo esa tabla.
    """
    fichero = gen / f"{nombre}_tab2.tex"
    if not fichero.exists():
        return None
    nodos = re.findall(r"\\node\[[^\]]*\] at \(([-\d.]+),([-\d.]+)\) \{([^}]*)\};", fichero.read_text(encoding="utf-8"))
    cab: dict[int, str] = {}
    filas_d: dict[float, dict[int, str]] = {}
    for x, y, txt in nodos:
        x, y = float(x), float(y)
        txt = re.sub(r"\\footnotesize\s*", "", txt).strip()
        if y > -0.6:
            cab[int(x // 1)] = txt
        else:
            filas_d.setdefault(round(y, 2), {})[int(x // 1)] = txt
    filas = [filas_d[k] for k in sorted(filas_d, reverse=True)]
    y0, xt, alto = 5.0, 19.0, 1.0
    ncol = max(max(f) for f in filas)
    xf = lambda k: xt - alto * (k + 0.5)                                   # noqa: E731
    d = [
        f"\\fill[white] ({xt + 0.02:.3f}cm,{-(y0 + 0.02):.3f}cm) rectangle ({xt + 0.48:.3f}cm,{-(y0 + ncol + 1 - 0.02):.3f}cm);",
        f"\\fill[white] ({xt - alto * (len(filas) + 1) + 0.02:.3f}cm,{-(y0 + 0.02):.3f}cm) rectangle ({xt - 0.02:.3f}cm,{-(y0 + ncol + 1 - 0.02):.3f}cm);",
        f"\\draw[line width=0.7pt] ({xt - alto:.3f}cm,{-y0:.3f}cm) -- ({xt - alto:.3f}cm,{-(y0 + ncol + 1):.3f}cm);",
    ]
    for c in range(1, ncol + 1):
        d.append(f"\\draw[line width=0.4pt] ({xt - alto * (len(filas) + 1):.3f}cm,{-(y0 + c):.3f}cm) -- ({xt:.3f}cm,{-(y0 + c):.3f}cm);")
    d.append(f"\\node[rotate=-90,anchor=west] at ({xt + 0.25:.3f}cm,{-(y0 + 0.12):.3f}cm) {{\\textbf{{{titulo}}}}};")
    for c in range(1, ncol + 1):
        d.append(f"\\node[rotate=-90,anchor=center] at ({xf(0):.3f}cm,{-(y0 + c + 0.5):.3f}cm) {{{cab.get(c, '')}}};")
    for k, f in enumerate(filas, start=1):
        for c in range(0, ncol + 1):
            d.append(f"\\node[rotate=-90,anchor=center] at ({xf(k):.3f}cm,{-(y0 + c + 0.5):.3f}cm) {{{f.get(c, '')}}};")
    pagina = ("\\newpage\n\\null\n\\begin{tikzpicture}[remember picture,overlay,shift={(current page.north west)},"
              f"xshift={ox}cm,yshift=-{oy}cm]\n" + "\n".join(d) + "\n\\end{tikzpicture}\n")
    return nombre, pagina


def con_cuadricula(ex: dict, solucion: bool) -> bool:
    """¿Lleva la hoja de respuestas la cuadrícula de fondo? Sí por omisión; la solución nunca."""
    return (not solucion) and bool(ex.get("cuadricula_hoja_respuestas", True))


def _variante(ficha: Ficha, base: Path, salida: Path, fichero: str, nombre: str, subdir: str, solucion: bool, lyx_pdf: bool) -> dict:
    """Genera una variante (enunciado o solución) y devuelve {'lyx', 'pdf', 'avisos'}."""
    os.environ.setdefault("HOJA_PERFIL", "EIIIA")
    for p in (RAIZ / "src", RAIZ / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import hoja_examen_flujo as hf
    import hoja_examen_nb as nb
    from hoja_examen_lote import escribe_lyx

    ex = ficha.examen
    ox, oy = ex.get("origen_hoja_cm", (0.0, 0.0))
    plantilla = RAIZ / ex.get("plantilla", PLANTILLA_POR_OMISION)
    clave = re.sub(r"\W", "", nombre)
    tmp = Path(tempfile.mkdtemp(prefix="hoja_examen_"))
    (tmp / f"Ejercicio_{clave}.py").symlink_to((base / fichero).resolve())
    nb_anterior, vineta_anterior = nb.NOTEBOOKS, hf.Flujo.vineta
    gen = salida / subdir
    try:
        nb.NOTEBOOKS = tmp
        if gen.exists():
            shutil.rmtree(gen)
        gen.mkdir(parents=True)
        cap, errores = nb.ejecuta_cuaderno(clave, gen / "_tmp_figs")
        for ev in cap.eventos:
            if ev.tipo == "md" and isinstance(ev.dato, str):
                if _NUM.match(ev.dato):                   # los apartados conservan su número
                    ev.dato = _NUM.sub(lambda m: f"- @@{m.group(1)}@@", ev.dato, count=1)
                if solucion:
                    for a, b in ex.get("reemplazos_solucion", ()):
                        ev.dato = ev.dato.replace(a, b)

        def vineta_numerada(self, tex):
            m = re.match(r"@@(\d+)@@(.*)", tex, re.S)
            if not m:
                return vineta_anterior(self, tex)
            marca = rf"\hspace*{{0.3em}}{m.group(1)}.\hspace{{0.5em}}" + m.group(2)
            self._anota_encabezado(r"\hangindent=1.4em\hangafter=1 " + marca)
            self._aire("texto")
            self.partes.append(r"\noindent\hangindent=1.4em\hangafter=1 " + marca + "\\par\n")

        hf.Flujo.vineta = vineta_numerada
        flujo = hf.Flujo(gen, f"{subdir}/", nombre)
        hf.eventos_a_flujo(cap, flujo, nombre)
        flujo.escribe(f"{nombre}_flujo.tex")
    finally:
        hf.Flujo.vineta = vineta_anterior
        nb.NOTEBOOKS = nb_anterior
        shutil.rmtree(tmp, ignore_errors=True)

    tex = gen / f"{nombre}_flujo.tex"
    texto = tex.read_text(encoding="utf-8")
    giro = _pagina_giro(gen, nombre, ox, oy, ex["titulo_tabla_girada"]) if "titulo_tabla_girada" in ex else None
    if giro:
        entrada = "\\input{" + subdir + "/" + nombre + "_tab2.tex}\n"
        if entrada in texto:
            texto = texto.replace(entrada, giro[1] + ("\\newpage\n" if solucion else ""))
    texto += tablas_tikz(ficha, solucion=solucion, cuadricula=con_cuadricula(ex, solucion))
    tex.write_text(texto, encoding="utf-8")
    shutil.rmtree(gen / "_tmp_figs", ignore_errors=True)

    lyx = salida / f"{nombre}.lyx"
    escribe_lyx(plantilla, lyx, "X")
    cuerpo = rellena_cabecera(lyx.read_text(encoding="utf-8"), ex.get("fecha", ""), total=solucion)
    cuerpo = aplica_rutas_logos(cuerpo)
    cuerpo = aplica_titulacion(cuerpo, ex.get("titulacion", "EIIIA"), ex.get("titulacion_texto"))
    if r"\codigohoja" in cuerpo:                       # plantillas sin código (otras) se dejan como están
        cuerpo = aplica_codigo(cuerpo, ex["id"])
    lyx.write_text(cuerpo.replace("generado/ejX_flujo.tex", f"{subdir}/{nombre}_flujo.tex"), encoding="utf-8")
    avisos = [f"errores del cuaderno {fichero}: {errores}"] if errores else []
    avisos += list(flujo.avisos)
    pdf = None
    if lyx_pdf:
        destino = lyx.with_suffix(".pdf")
        destino.unlink(missing_ok=True)
        p = subprocess.run([LYX, "--export", "pdf2", lyx.name], cwd=salida, capture_output=True, text=True)
        if p.returncode:
            avisos.append(f"LyX terminó con errores al compilar {lyx.name}: {p.stderr[-500:]}")
        if destino.exists():                                  # LaTeX puede avisar (p. ej. babel) y aun así producir el PDF
            pdf = destino
    return {"lyx": lyx, "pdf": pdf, "avisos": avisos}


def _lanza_variante(ficha_ruta: Path, salida: Path, cual: str, lyx: bool) -> dict:
    """Ejecuta una variante en un proceso aparte: la tubería de la hoja parchea pmule, IPython y sys.modules."""
    env = dict(os.environ, PYTHONPATH=str(RAIZ / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    cmd = [sys.executable, "-m", "pmule_examen.generar", str(ficha_ruta), str(salida), cual] + (["--lyx"] if lyx else [])
    p = subprocess.run(cmd, cwd=RAIZ / "src", env=env, capture_output=True, text=True)
    marcas = [l for l in p.stdout.splitlines() if l.startswith(_MARCA)]
    if p.returncode or not marcas:
        raise RuntimeError(f"falló la generación del {cual}:\n{p.stderr[-2000:]}")
    r = json.loads(marcas[-1][len(_MARCA):])
    return {"lyx": Path(r["lyx"]), "pdf": Path(r["pdf"]) if r["pdf"] else None, "avisos": r["avisos"]}


def genera_examen(ficha_ruta: Path, salida: Path, lyx: bool = False) -> dict:
    """Genera enunciado y solución. Devuelve {'enunciado', 'solucion', 'avisos'} (rutas al .lyx, o al .pdf si lyx=True)."""
    ficha_ruta, salida = Path(ficha_ruta).resolve(), Path(salida).resolve()
    carga_ficha(ficha_ruta)                                   # falla pronto si la ficha no es válida
    salida.mkdir(parents=True, exist_ok=True)
    e = _lanza_variante(ficha_ruta, salida, "enunciado", lyx)
    s = _lanza_variante(ficha_ruta, salida, "solucion", lyx)
    return {"enunciado": e["pdf"] or e["lyx"], "solucion": s["pdf"] or s["lyx"], "avisos": e["avisos"] + s["avisos"]}


def _main(argv: list[str]) -> int:
    ficha_ruta, salida, cual = Path(argv[0]), Path(argv[1]), argv[2]
    ficha = carga_ficha(ficha_ruta)
    ex = ficha.examen
    if cual == "enunciado":
        r = _variante(ficha, ficha_ruta.parent, salida, ex["enunciado"], ex["id"], "generado", False, "--lyx" in argv)
    else:
        r = _variante(ficha, ficha_ruta.parent, salida, ex["solucion"], f"{ex['id']}_solucion", "generado_solucion", True, "--lyx" in argv)
    print(_MARCA + json.dumps({"lyx": str(r["lyx"]), "pdf": str(r["pdf"]) if r["pdf"] else None, "avisos": r["avisos"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
