"""Genera hojas de examen cuadriculadas a partir de cuadernos ``notebooks/Ejercicio_NN.py``.

Uso (desde la raíz del repositorio)::

    .venv/bin/python scripts/hoja_examen_lote.py SALIDA 05 13 20 [--plantilla P.lyx] [--lyx]

Para cada ejercicio crea ``SALIDA/ejNN/`` con ``generado/`` (fragmentos y figuras), ``ejNN.lyx`` (la plantilla con un
único ``\\input``) y, con ``--lyx``, el PDF compilado con LyX. La plantilla por omisión es el documento de prueba del
Ejercicio 14, del que solo se conserva la cabecera (preámbulo, logo, rejilla); el cuerpo se sustituye.
Un resumen de avisos (salidas del cuaderno que no se pudieron traducir) se imprime al final.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
# el perfil de hoja (celdas útiles) se fija antes de importar los módulos de la hoja
for _i, _a in enumerate(sys.argv):
    if _a == "--perfil" and _i + 1 < len(sys.argv):
        os.environ["HOJA_PERFIL"] = sys.argv[_i + 1]
    elif _a.startswith("--perfil="):
        os.environ["HOJA_PERFIL"] = _a.split("=", 1)[1]

from hoja_examen_flujo import genera_ejercicio  # noqa: E402

PLANTILLA = RAIZ / "plantillas_examen" / "EIIIA" / "hoja_examen_EIIIA.lyx"
POR_PERFIL = {"EIIIA": (PLANTILLA, [])}
LYX = "/Applications/LyX.app/Contents/MacOS/lyx"

CUERPO = r"""\begin_body

\begin_layout Standard
\begin_inset ERT
status open

\begin_layout Plain Layout


\backslash
input{generado/ej%s_flujo.tex}
\end_layout

\end_inset


\end_layout

\end_body
\end_document
"""


def escribe_lyx(plantilla: Path, destino: Path, num: str):
    txt = plantilla.read_text(encoding="utf-8")
    cabecera = txt[:txt.index("\\begin_body")]
    # fórmulas con \dfrac, aligned…: amsmath siempre (el ERT no hace que LyX lo cargue) y textcomp para \texteuro
    cabecera = re.sub(r"\\use_package amsmath \d", r"\\use_package amsmath 2", cabecera)
    cabecera = cabecera.replace("\\begin_preamble\n", "\\begin_preamble\n\\usepackage{textcomp}\n", 1)
    destino.write_text(cabecera + CUERPO % num, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("salida", type=Path)
    ap.add_argument("numeros", nargs="+")
    ap.add_argument("--perfil", choices=sorted(POR_PERFIL), default="EIIIA",
                    help="EIIIA (A4, el único perfil versionado)")
    ap.add_argument("--plantilla", type=Path, default=None, help="por omisión, la del perfil")
    ap.add_argument("--lyx", action="store_true", help="compila cada .lyx con LyX (pdf2)")
    a = ap.parse_args()
    plantilla, auxiliares = POR_PERFIL[a.perfil]
    plantilla = a.plantilla or plantilla
    resumen = {}
    for n in a.numeros:
        d = a.salida / f"ej{n}"
        r = genera_ejercicio(n, d / "generado")
        escribe_lyx(plantilla, d / f"ej{n}.lyx", n)
        for aux in auxiliares:
            shutil.copy(aux, d / aux.name)
        if a.lyx:
            p = subprocess.run([LYX, "--export", "pdf2", f"ej{n}.lyx"], cwd=d, capture_output=True, text=True)
            r["avisos"].append(f"LyX salió con código {p.returncode}") if p.returncode else None
        resumen[n] = r
        print(f"Ejercicio {n}: {len(r['avisos'])} avisos, {len(r['errores'])} errores del cuaderno", flush=True)
    for n, r in resumen.items():
        for x in r["errores"]:
            print(f"  [{n}] ERROR celda {x[0]}: {x[1]} {x[2]}")
        for x in r["avisos"]:
            print(f"  [{n}] {x}")


if __name__ == "__main__":
    main()
