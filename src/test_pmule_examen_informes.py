"""Salidas de la puntuación: TSV, CSV de Moodle, rúbrica pública y mini tabla dibujada."""
import csv
from decimal import Decimal
from pathlib import Path

import pytest

from pmule_examen.ficha import carga_ficha
from pmule_examen.informes import (escribe_carga_moodle, escribe_notas, escribe_puntuaciones,
                                   escribe_rubrica_publica, texto_nota)
from pmule_examen.puntuar import Resultado

FICHA = """
[examen]
id = "sint"
origen_hoja_cm = [0.0, 0.0]
mini_tabla_cm = [9.0, 6.0, 1.1, 1.25, 0.4, 0.65]
zona_mini_tabla_cm = [8.0, 5.0, 12.0, 14.0]
caja_nota_cm = [16.0, 2.0, 20.0, 3.0]
zona_nota_cm = [15.0, 1.0, 20.5, 4.0]
moodle_tarea = "Calificación examen segundo bloque (2026-12-14) (Real)"

[nota]
escala = 10
maximo = 2
decimales = 1

[[tabla]]
nombre = "t"
origen_cm = [2.0, 5.0]
ancho_cols_cm = [2.0, 3.0]
alto_filas_cm = [1.0, 1.5]
filas = ["A"]
columnas = ["1"]
esperado = [["5"]]

[[pregunta]]
id = "p1"
maximo = 1
[[pregunta.regla]]
tipo = "por_casilla"
pts = [1]
casillas = ["t.A.1"]

[[pregunta]]
id = "p2"
maximo = 1
[[pregunta.regla]]
tipo = "todo_o_nada"
pts = [1]
casillas = ["t.A.1"]
"""


@pytest.fixture
def ficha(tmp_path):
    (tmp_path / "f.toml").write_text(FICHA, encoding="utf-8")
    return carga_ficha(tmp_path / "f.toml")


def res(p1, p2, nota, dudosas=()):
    return Resultado(puntos={"p1": p1, "p2": p2}, dudosas=frozenset(dudosas), total=p1 + p2, nota=Decimal(nota))


def test_puntuaciones_tsv_columnas(tmp_path, ficha):
    ruta = tmp_path / "puntuaciones.tsv"
    escribe_puntuaciones(ruta, ficha, [(1, "UNO", res(1.0, 0.5, "7.5")), (2, "DOS", res(0.0, 0.0, "0.0"))])
    lin = ruta.read_text(encoding="utf-8").splitlines()
    assert lin[0] == "n\talumno\tp1\tp2\tnota"
    assert lin[1] == "1\tUNO\t1.0\t0.5\t7.5" and lin[2] == "2\tDOS\t0.0\t0.0\t0.0"


def test_notas_tsv(tmp_path, ficha):
    ruta = tmp_path / "notas.tsv"
    escribe_notas(ruta, [(1, "UNO", res(1.0, 0.5, "7.5")), (2, "DOS", res(1.0, 1.0, "10.0"))])
    lin = ruta.read_text(encoding="utf-8").splitlines()
    assert lin[0] == "n\talumno\ttotal\tnota"
    assert lin[1] == "1\tUNO\t1.5\t7.5" and lin[2] == "2\tDOS\t2.0\t10.0"


def test_carga_moodle_csv_cabecera(tmp_path, ficha):
    ruta = tmp_path / "carga.csv"
    escribe_carga_moodle(ruta, ficha, [("Ana", "Pérez Gil", "123", "ana@x.es", Decimal("7.5"))])
    with open(ruta, encoding="utf-8", newline="") as f:
        filas = list(csv.reader(f))
    assert filas[0] == ["Nombre", "Apellido(s)", "Número de ID", "Dirección de correo",
                        "Tarea:Calificación examen segundo bloque (2026-12-14) (Real)"]
    assert filas[1] == ["Ana", "Pérez Gil", "123", "ana@x.es", "7.5"]
    assert ruta.read_bytes().count(b"\r\n") == 2


def test_rubrica_publica_menciona_cada_pregunta(tmp_path, ficha):
    ruta = tmp_path / "rubrica.md"
    escribe_rubrica_publica(ficha, ruta)
    txt = ruta.read_text(encoding="utf-8")
    assert "P1" in txt and "P2" in txt and "máximo 1" in txt and "10" in txt


def test_texto_nota():
    assert texto_nota(res(1.0, 0.5, "7.5"), 2) == "1,5/2 = 7,5"
    assert texto_nota(res(1.0, 1.0, "10.0"), 2) == "2/2 = 10,0"


def test_naranja_solo_si_cambia(tmp_path, ficha):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from pmule_examen.informes import dibuja_puntuacion
    from test_pmule_examen_corregir import escaneo_de, plantilla_sintetica
    pl = plantilla_sintetica(ficha)
    esc, _ = escaneo_de(pl)
    bgr = cv2.cvtColor(esc, cv2.COLOR_GRAY2BGR)

    def cuenta(img, color):
        d = np.abs(img.astype(int) - np.array(color)).sum(2)
        return int((d < 90).sum())

    sin, _ = dibuja_puntuacion(bgr, res(1.0, 0.5, "7.5"), ficha, pl)
    con, _ = dibuja_puntuacion(bgr, res(1.0, 0.5, "7.5", dudosas=["p2"]), ficha, pl)
    assert cuenta(sin, (0, 0, 200)) > 500 and cuenta(sin, (0, 140, 255)) == 0
    assert cuenta(con, (0, 140, 255)) > 100 and cuenta(con, (0, 0, 200)) > 500
