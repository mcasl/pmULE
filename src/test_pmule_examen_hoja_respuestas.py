"""Hoja de respuestas (TikZ) generada desde la ficha."""
from pathlib import Path

from pmule_examen.ficha import carga_ficha
from pmule_examen.hoja_respuestas import geometria, tablas_tikz

FICHA = """
[examen]
id = "demo"
origen_hoja_cm = [0.25, 0.5]
titulo_hoja = "HOJA DE RESPUESTAS: un número por casilla."
titulo_hoja_solucion = "HOJA DE RESPUESTAS (SOLUCIÓN)."
titulo_hoja_pos_cm = [0.5, 4.0]

[[tabla]]
nombre = "t"
titulo = "Apartado 1"
origen_cm = [1.0, 2.0]
esquina = "Actividad"
cabecera_textos = ["Inicio", "Final"]
ancho_cols_cm = [1.0, 1.5, 1.5]
alto_filas_cm = [1.0, 1.0, 1.0]
filas = ["A", "B"]
columnas = ["1", "2"]
esperado = [["0", "3,5"], ["1", ""]]

[[tabla]]
nombre = "u"
origen_cm = [8.0, 2.0]
etiquetas_filas = false
cabecera_textos = ["Valor"]
ancho_cols_cm = [3.0]
alto_filas_cm = [1.0, 1.5]
filas = ["v"]
columnas = ["x"]
esperado = [["7"]]
"""


def ficha(tmp_path: Path):
    r = tmp_path / "f.toml"
    r.write_text(FICHA, encoding="utf-8")
    return carga_ficha(r)


def test_geometria_es_la_de_la_ficha(tmp_path):
    f = ficha(tmp_path)
    g = geometria(f)
    assert g == {i: c.caja_cm for i, c in f.casillas.items()}
    assert g["t.A.1"] == (0.25 + 1.0 + 1.0, 0.5 + 2.0 + 1.0, 0.25 + 1.0 + 2.5, 0.5 + 2.0 + 2.0)


def test_hoja_vacia_no_lleva_valores(tmp_path):
    s = tablas_tikz(ficha(tmp_path))
    assert "3,5" not in s and "color{blue}" not in s
    assert "HOJA DE RESPUESTAS: un número" in s and "SOLUCIÓN" not in s
    assert "Apartado 1" in s and "Actividad" in s and "Inicio" in s
    assert "xshift=0.25cm,yshift=-0.5cm" in s
    assert s.startswith("\\newpage\n") and "\\cuadriculadofalse" not in s


def test_solucion_rellena_y_omite_casillas_en_blanco(tmp_path):
    s = tablas_tikz(ficha(tmp_path), solucion=True, cuadricula=False)
    assert "SOLUCIÓN" in s
    for v in ("3,5", "7"):
        assert f"color{{blue}}{v}}}" in s
    assert s.count("color{blue}") == 4           # 0, 3,5, 1 y 7; la casilla B.2 va en blanco
    assert "\\cuadriculadofalse" in s


def test_tabla_sin_etiquetas_de_fila_usa_toda_la_anchura(tmp_path):
    s = tablas_tikz(ficha(tmp_path))
    assert "(8.000cm,-2.000cm) rectangle (11.000cm,-4.500cm)" in s
