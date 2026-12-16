"""Carga y validación de la ficha TOML de un examen."""
from pathlib import Path

import pytest

from pmule_examen.ficha import Ficha, FichaInvalida, carga_ficha

BASE = """
[examen]
id = "demo"
titulo = "Examen demo"
fecha = "14 / 12 / 2026"
origen_hoja_cm = [0.25, 0.5]

[nota]
escala = 10
maximo = 4
decimales = 1

[[tabla]]
nombre = "t"
origen_cm = [1.0, 2.0]
ancho_cols_cm = [1.0, 1.5, 1.5]
alto_filas_cm = [1.0, 1.0, 1.0]
filas = ["A", "B"]
columnas = ["1", "2"]
esperado = [["0", "3"], ["1", ""]]
alternativas = { "B.1" = ["7"] }

[[pregunta]]
id = "p1"
maximo = 2
[[pregunta.regla]]
tipo = "por_casilla"
pts = [0.5]
casillas = ["t.*"]
"""


def escribe(tmp_path: Path, texto: str) -> Path:
    ruta = tmp_path / "ficha.toml"
    ruta.write_text(texto, encoding="utf-8")
    return ruta


def test_carga_basica(tmp_path):
    f = carga_ficha(escribe(tmp_path, BASE))
    assert isinstance(f, Ficha)
    assert sorted(f.casillas) == ["t.A.1", "t.A.2", "t.B.1", "t.B.2"]
    # origen de la hoja (0.25, 0.5) + origen de la tabla (1.0, 2.0) + etiquetas y cabecera
    x0, y0, x1, y1 = f.casillas["t.B.2"].caja_cm
    assert (x0, y0) == pytest.approx((0.25 + 1.0 + 1.0 + 1.5, 0.5 + 2.0 + 1.0 + 1.0))
    assert (x1 - x0, y1 - y0) == pytest.approx((1.5, 1.0))
    assert f.casillas["t.A.2"].esperado == "3"
    assert f.casillas["t.B.2"].esperado is None            # "" = casilla que va en blanco
    assert f.casillas["t.B.1"].alternativas == ("7",)
    assert f.nota.escala == 10 and f.nota.maximo == 4 and f.nota.decimales == 1
    assert f.preguntas[0].reglas[0].casillas == ("t.A.1", "t.A.2", "t.B.1", "t.B.2")


def test_id_duplicado_falla(tmp_path):
    texto = BASE + """
[[tabla]]
nombre = "t"
origen_cm = [1.0, 6.0]
ancho_cols_cm = [1.0, 1.5]
alto_filas_cm = [1.0, 1.0]
filas = ["A"]
columnas = ["1"]
esperado = [["9"]]
"""
    with pytest.raises(FichaInvalida, match="duplicad"):
        carga_ficha(escribe(tmp_path, texto))


def test_regla_cita_casilla_inexistente_falla(tmp_path):
    texto = BASE.replace('casillas = ["t.*"]', 'casillas = ["t.Z.9"]')
    with pytest.raises(FichaInvalida, match="t.Z.9"):
        carga_ficha(escribe(tmp_path, texto))


def test_maximo_menor_que_reglas_falla(tmp_path):
    texto = BASE.replace("maximo = 2\n", "maximo = 1\n")
    with pytest.raises(FichaInvalida, match="máximo"):
        carga_ficha(escribe(tmp_path, texto))


def test_sin_etiquetas_ni_cabecera(tmp_path):
    texto = BASE.replace('filas = ["A", "B"]', 'etiquetas_filas = false\ncabecera = false\nfilas = ["A", "B"]') \
        .replace("ancho_cols_cm = [1.0, 1.5, 1.5]", "ancho_cols_cm = [1.5, 1.5]") \
        .replace("alto_filas_cm = [1.0, 1.0, 1.0]", "alto_filas_cm = [1.0, 1.0]")
    f = carga_ficha(escribe(tmp_path, texto))
    assert f.casillas["t.A.1"].caja_cm == pytest.approx((0.25 + 1.0, 0.5 + 2.0, 0.25 + 1.0 + 1.5, 0.5 + 2.0 + 1.0))


def test_dimensiones_incoherentes_fallan(tmp_path):
    texto = BASE.replace("ancho_cols_cm = [1.0, 1.5, 1.5]", "ancho_cols_cm = [1.0, 1.5]")
    with pytest.raises(FichaInvalida, match="ancho_cols_cm"):
        carga_ficha(escribe(tmp_path, texto))


def test_grupo_de_correccion_por_omision_es_la_tabla_y_se_puede_cambiar(tmp_path):
    assert carga_ficha(escribe(tmp_path, BASE)).casillas["t.A.1"].grupo == "t"
    f = carga_ficha(escribe(tmp_path, BASE.replace('nombre = "t"\n', 'nombre = "t"\ngrupo = "g"\n')))
    assert f.casillas["t.A.1"].grupo == "g"
