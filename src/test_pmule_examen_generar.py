"""Generación de enunciado, solución y hoja de respuestas desde una ficha (sin compilar con LyX)."""
from pathlib import Path

import pytest

from pmule_examen.generar import genera_examen

CUADERNO = """# ---
# title: demo
# ---

# %% [markdown]
# Enunciado de prueba.

# %%
x = 2 + 3
x
"""

FICHA = """
[examen]
id = "demo_2026"
titulo = "demo"
fecha = "14 / 12 / 2026"
enunciado = "demo_enunciado.py"
solucion = "demo_solucion.py"
origen_hoja_cm = [0.245, 0.34]
titulo_hoja = "HOJA VACIA"
titulo_hoja_solucion = "HOJA SOLUCION"

[nota]
escala = 10
maximo = 1
decimales = 1

[[tabla]]
nombre = "t"
origen_cm = [0.5, 5.0]
ancho_cols_cm = [1.5, 1.5]
alto_filas_cm = [1.0, 1.0]
filas = ["A"]
columnas = ["1"]
esperado = [["42"]]

[[pregunta]]
id = "p1"
maximo = 1
[[pregunta.regla]]
tipo = "todo_o_nada"
pts = [1]
casillas = ["t.A.1"]
"""


@pytest.fixture(scope="module")
def salida(tmp_path_factory):
    d = tmp_path_factory.mktemp("examen")
    (d / "demo_enunciado.py").write_text(CUADERNO, encoding="utf-8")
    (d / "demo_solucion.py").write_text(CUADERNO, encoding="utf-8")
    (d / "ficha.toml").write_text(FICHA, encoding="utf-8")
    r = genera_examen(d / "ficha.toml", d / "salida")
    return d / "salida", r


def test_devuelve_rutas_y_las_crea(salida):
    carpeta, r = salida
    assert Path(r["enunciado"]).name == "demo_2026.lyx" and Path(r["enunciado"]).exists()
    assert Path(r["solucion"]).name == "demo_2026_solucion.lyx" and Path(r["solucion"]).exists()
    assert isinstance(r["avisos"], list)


def test_cabecera_con_fecha_y_campos(salida):
    _, r = salida
    for clave in ("enunciado", "solucion"):
        txt = Path(r[clave]).read_text(encoding="utf-8")
        assert "14 / 12 / 2026" in txt and "DNI/Pasaporte" in txt and "ESPECIALIDAD" not in txt


def test_numero_de_hojas(salida):
    _, r = salida
    enun = Path(r["enunciado"]).read_text(encoding="utf-8")
    sol = Path(r["solucion"]).read_text(encoding="utf-8")
    assert "\\pageref{LastPage}" not in enun and "\\pageref{LastPage}" in sol


def test_hoja_al_final(salida):
    carpeta, _ = salida
    enun = (carpeta / "generado/demo_2026_flujo.tex").read_text(encoding="utf-8")
    sol = (carpeta / "generado_solucion/demo_2026_solucion_flujo.tex").read_text(encoding="utf-8")
    assert enun.rstrip().endswith("\\end{tikzpicture}") and "HOJA VACIA" in enun and "color{blue}" not in enun
    assert "HOJA SOLUCION" in sol and "color{blue}42}" in sol and "\\cuadriculadofalse" in sol


def test_orden_generar_de_la_linea_de_comandos(tmp_path, capsys):
    from pmule_examen.__main__ import main
    (tmp_path / "demo_enunciado.py").write_text(CUADERNO, encoding="utf-8")
    (tmp_path / "demo_solucion.py").write_text(CUADERNO, encoding="utf-8")
    (tmp_path / "ficha.toml").write_text(FICHA, encoding="utf-8")
    assert main(["generar", str(tmp_path / "ficha.toml"), "--salida", str(tmp_path / "s")]) == 0
    assert "demo_2026.lyx" in capsys.readouterr().out
    assert (tmp_path / "s/demo_2026_solucion.lyx").exists()


def test_segunda_tabla_no_se_gira_si_la_ficha_no_lo_pide(tmp_path):
    """El giro de la tabla de muestras es solo de los exámenes que lo piden con titulo_tabla_girada."""
    dos_tablas = CUADERNO + "\n# %%\nimport pandas as pd\npd.DataFrame({'a': [1]})\n\n# %%\npd.DataFrame({'b': [2]})\n"
    (tmp_path / "demo_enunciado.py").write_text(dos_tablas, encoding="utf-8")
    (tmp_path / "demo_solucion.py").write_text(dos_tablas, encoding="utf-8")
    (tmp_path / "ficha.toml").write_text(FICHA, encoding="utf-8")
    genera_examen(tmp_path / "ficha.toml", tmp_path / "s")
    flujo = (tmp_path / "s/generado/demo_2026_flujo.tex").read_text(encoding="utf-8")
    assert "_tab2.tex" in flujo and "rotate=-90" not in flujo


def test_cuadricula_de_la_hoja_de_respuestas_es_opcional():
    from pmule_examen.generar import con_cuadricula
    assert con_cuadricula({}, solucion=False) is True                                   # como hasta ahora
    assert con_cuadricula({"cuadricula_hoja_respuestas": False}, solucion=False) is False
    assert con_cuadricula({"cuadricula_hoja_respuestas": True}, solucion=True) is False  # la solución nunca lleva
