"""Órdenes de línea de comandos: evaluar, puntuar e informes (sobre una ficha pequeña, sin escaneos)."""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

from pmule_examen.__main__ import main

FICHA = """
[examen]
id = "mini"
titulo = "mini"
moodle_tarea = "Nota mini"

[nota]
escala = 10
maximo = 2
decimales = 1

[[tabla]]
nombre = "t"
origen_cm = [1.0, 1.0]
ancho_cols_cm = [1.0, 1.5, 1.5]
alto_filas_cm = [1.0, 1.0]
filas = ["A"]
columnas = ["1", "2"]
esperado = [["5", "6,5"]]

[[pregunta]]
id = "p1"
maximo = 1
[[pregunta.regla]]
tipo = "por_casilla"
pts = [0.5]
casillas = ["t.*"]

[[pregunta]]
id = "p2"
maximo = 1
[[pregunta.regla]]
tipo = "todo_o_nada"
pts = [1]
casillas = ["t.*"]
"""

LEIDO = """alumno_n\talumno\tcasilla\trespuesta
1\tUNO\tt.A.1\t5
1\tUNO\tt.A.2\t6.5
2\tDOS\tt.A.1\t5
2\tDOS\tt.A.2\t9
3\tTRES\tt.A.1\t?
3\tTRES\tt.A.2\t6,5
"""


@pytest.fixture
def datos(tmp_path):
    (tmp_path / "ficha.toml").write_text(FICHA, encoding="utf-8")
    (tmp_path / "leido.tsv").write_text(LEIDO, encoding="utf-8")
    return tmp_path


def filas(ruta):
    with open(ruta, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_cli_ordenes():
    p = subprocess.run([sys.executable, "-m", "pmule_examen", "--help"], capture_output=True, text=True,
                       cwd=Path(__file__).parent)
    assert p.returncode == 0
    for orden in ("generar", "evaluar", "corregir", "puntuar", "informes"):
        assert orden in p.stdout


def test_evaluar_rellena_estados(datos):
    assert main(["evaluar", str(datos / "ficha.toml"), str(datos / "leido.tsv"), "--salida", str(datos / "respuestas.tsv")]) == 0
    r = {(f["alumno_n"], f["casilla"]): f for f in filas(datos / "respuestas.tsv")}
    assert r[("1", "t.A.2")]["estado"] == "ok" and r[("1", "t.A.2")]["esperado"] == "6,5"
    assert r[("2", "t.A.2")]["estado"] == "mal"
    assert r[("3", "t.A.1")]["estado"] == "duda"


def test_puntuar_escribe_puntuaciones_y_notas(datos):
    main(["evaluar", str(datos / "ficha.toml"), str(datos / "leido.tsv"), "--salida", str(datos / "respuestas.tsv")])
    (datos / "ajustes.tsv").write_text("n\tpregunta\tvalor\tmotivo\n2\tp2\t1\tdecidido por el profesor\n", encoding="utf-8")
    assert main(["puntuar", str(datos / "ficha.toml"), str(datos / "respuestas.tsv"), "--ajustes", str(datos / "ajustes.tsv"),
                 "--salida", str(datos)]) == 0
    p = {f["n"]: f for f in filas(datos / "puntuaciones.tsv")}
    assert (p["1"]["p1"], p["1"]["p2"], p["1"]["nota"]) == ("1.0", "1.0", "10.0")
    assert (p["2"]["p1"], p["2"]["p2"], p["2"]["nota"]) == ("0.5", "1.0", "7.5")     # el ajuste manda
    assert (p["3"]["p1"], p["3"]["p2"]) == ("1.0", "1.0")                           # duda como correcta
    n = {f["n"]: f for f in filas(datos / "notas.tsv")}
    assert n["2"]["total"] == "1.5"


def test_informes_escribe_rubrica_y_carga_moodle(datos):
    main(["evaluar", str(datos / "ficha.toml"), str(datos / "leido.tsv"), "--salida", str(datos / "respuestas.tsv")])
    main(["puntuar", str(datos / "ficha.toml"), str(datos / "respuestas.tsv"), "--salida", str(datos)])
    (datos / "alumnos.csv").write_text("n,nombre,apellidos,id,correo\n1,Uno,Primero,11,uno@x.es\n2,Dos,Segundo,22,dos@x.es\n",
                                       encoding="utf-8")
    assert main(["informes", str(datos / "ficha.toml"), "--puntuaciones", str(datos / "puntuaciones.tsv"),
                 "--alumnos", str(datos / "alumnos.csv"), "--salida", str(datos)]) == 0
    assert "P1" in (datos / "rubrica_publica.md").read_text(encoding="utf-8")
    lin = (datos / "carga_moodle.csv").read_text(encoding="utf-8").splitlines()
    assert lin[0].endswith("Tarea:Nota mini") and lin[1] == "Uno,Primero,11,uno@x.es,10.0" and len(lin) == 3
