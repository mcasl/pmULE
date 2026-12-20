"""Tests de hoja_examen: geometría en celdas de las tablas y los Gantt para hojas de examen cuadriculadas."""
import re

import pandas as pd
import pytest

from requiere_latex import requiere_pdflatex
from hoja_examen import ALTO_UTIL_CELDAS, ANCHO_UTIL_CELDAS, CELDA_CM, gantt_celdas, tabla_celdas


@pytest.fixture
def datos():
    return pd.DataFrame(
        {"prec": ["---", "A", "A, B"], "dur": [2, 10, 100], "dev": [0.5, 0.25, 1.0]},
        index=pd.Index(["A", "B", "C"], name="act"))


def caracteres_de(b, fila):
    """{col: carácter} de una fila del bloque."""
    return {c: t for c, f, _, t, _, _ in b.textos if f == fila}


class TestTabla:
    def test_columnas_en_celdas_enteras_y_alineacion(self, datos):
        b = tabla_celdas(datos, decimales={"dev": 2})
        assert [c["alinear"] for c in b.columnas] == ["c", "l", "r", "r"]
        assert all(isinstance(c["ancho"], int) and c["ancho"] >= 1 for c in b.columnas)
        assert b.ancho_celdas == sum(c["ancho"] for c in b.columnas)

    def test_el_texto_es_normal_no_un_caracter_por_celda(self, datos):
        b = tabla_celdas(datos)
        textos = [t for _, _, _, t, _, _ in b.textos]
        assert "100" in textos and "A, B" in textos

    def test_coma_decimal(self, datos):
        textos = [t for _, _, _, t, _, _ in tabla_celdas(datos, decimales=2, punto=",").textos]
        assert "0,50" in textos

    def test_nan_personalizado(self):
        df = pd.DataFrame({"x": [1.0, float("nan")]})
        textos = [t for _, _, _, t, _, _ in tabla_celdas(df, indice=False, nan="—").textos]
        assert "—" in textos

    def test_quitar_espacios_ahorra_celdas(self, datos):
        ancho = lambda **k: [c["ancho"] for c in tabla_celdas(datos, **k).columnas][1]
        assert ancho(quitar_espacios=["prec"]) <= ancho()

    def test_dimensiones_y_cabecera_de_dos_lineas(self, datos):
        b = tabla_celdas(datos, cabeceras={"dur": ("Dur.", "días")})
        assert b.n_filas == 2 + 3

    def test_lineas_sobre_la_rejilla(self, datos):
        b = tabla_celdas(datos, reglas="completa", lineas_antes=["C"])
        assert all(float(f).is_integer() for f, *_ in b.reglas_h)
        assert all(float(c).is_integer() for c, *_ in b.reglas_v)
        assert (3, 0, b.ancho_celdas, "0.7pt") in b.reglas_h  # cabecera 1 + 2 filas antes de C

    def test_demasiado_ancha_falla(self):
        df = pd.DataFrame({"x": ["a" * 300]})
        with pytest.raises(ValueError, match="solo caben"):
            tabla_celdas(df)

    def test_reglas_invalidas(self, datos):
        with pytest.raises(ValueError):
            tabla_celdas(datos, reglas="raras")


class TestGantt:
    def test_doce_periodos_son_tres_celdas(self):
        b = gantt_celdas(list("ABCDEFGHIJKLM"), n_periodos=12)
        assert b.ancho_etiquetas == 2 and b.celdas_por_periodo == 3
        assert b.ancho_celdas == 38 == ANCHO_UTIL_CELDAS

    def test_mas_periodos_reducen_la_celda(self):
        g = gantt_celdas(["A"], n_periodos=17)
        assert g.celdas_por_periodo == 2 and not g.apaisado          # (38-2)//17 = 2

    def test_si_no_caben_dos_celdas_pasa_a_apaisado(self):
        g = gantt_celdas(["A"], n_periodos=19)                       # vertical: (38-2)//19 = 1 < 2
        assert g.apaisado and g.celdas_por_periodo == 2              # apaisado: (48-2)//19 = 2
        assert g.ancho_celdas <= ALTO_UTIL_CELDAS

    def test_forzar_orientacion(self):
        assert gantt_celdas(["A"], n_periodos=11, apaisado=True).celdas_por_periodo == 4   # (48-2)//11
        assert gantt_celdas(["A"], n_periodos=11, apaisado=False).celdas_por_periodo == 3  # (38-2)//11
        assert not gantt_celdas(["A"], n_periodos=30, apaisado=False).apaisado

    def test_no_caben_ni_apaisado(self):
        with pytest.raises(ValueError, match="no caben"):
            gantt_celdas(["A"], n_periodos=47)

    def test_demasiadas_filas(self):
        with pytest.raises(ValueError, match="filas"):
            gantt_celdas([str(i) for i in range(60)], n_periodos=4)

    def test_filas_con_titulo_y_extra(self):
        b = gantt_celdas(list("ABC"), n_periodos=4, titulo="T", extra={"Total": [1, 2, 3, 4]})
        assert b.n_filas == 1 + 1 + 3 + 1               # título, numeración, 3 actividades, 1 extra
        # las etiquetas son texto normal: "Total" en \\footnotesize cabe en 2 celdas, sin espaciado raro
        assert b.ancho_etiquetas == 2
        assert (0, 5, 2, "Total", r"\footnotesize", "c") in b.textos

    def test_filas_de_las_barras_sin_titulo(self):
        b = gantt_celdas(list("AB"), n_periodos=12, inicios={"A": 0, "B": 2}, duraciones={"A": 2, "B": 3})
        k, e = b.celdas_por_periodo, b.ancho_etiquetas
        assert b.barras == [(e, e + 2 * k, 1, "green!12"), (e + 2 * k, e + 5 * k, 2, "green!12")]

    def test_valores_dentro_de_los_periodos_de_la_barra(self):
        b = gantt_celdas(["A"], n_periodos=4, inicios={"A": 1}, duraciones={"A": 2}, valores={"A": 30})
        k, e = b.celdas_por_periodo, b.ancho_etiquetas
        valores = [(c, a) for c, f, a, t, _, _ in b.textos if f == 1 and t == "30"]
        assert valores == [(e + 1 * k, k), (e + 2 * k, k)]

    def test_fronteras_de_periodo(self):
        b = gantt_celdas(list("AB"), n_periodos=3)
        k, e = b.celdas_por_periodo, b.ancho_etiquetas
        assert [c for c, *_ in b.reglas_v] == [e + p * k for p in range(4)]

    def test_actividad_con_inicio_sin_duracion(self):
        with pytest.raises(ValueError, match="Falta"):
            gantt_celdas(["A", "B"], inicios={"A": 0, "B": 1}, duraciones={"A": 2})


class TestLatex:
    def test_ocupa_un_numero_entero_de_lineas(self, datos):
        b = tabla_celdas(datos)
        tex = b.latex()
        m = re.search(r"\\useasboundingbox \(0,0\) rectangle \(([\d.]+),(-[\d.]+)\)", tex)
        ancho, hondo = float(m.group(1)), float(m.group(2))
        assert ancho == pytest.approx(b.ancho_celdas * CELDA_CM)
        # profundidad (n-1)·0,5 + 0,15 y, tras ella, 0,35 hasta la siguiente línea base: n líneas de 0,5 cm
        assert -hondo + 0.35 == pytest.approx(b.n_filas * CELDA_CM)
        assert tex.rstrip().endswith(r"\prevdepth=\dimexpr\baselineskip-0.35cm\relax")

    def test_nodos_en_centros_de_celda(self, datos):
        tex = tabla_celdas(datos).latex()
        for x, y in re.findall(r"\\node\[anchor=base\] at \(([-\d.]+),([-\d.]+)\)", tex):
            # centro de un tramo de celdas (múltiplo de media celda); línea base = borde inferior + 0,13
            assert ((float(y) - 0.13) / CELDA_CM) % 1 == pytest.approx(0.0, abs=1e-6) or \
                   ((float(y) - 0.13) / CELDA_CM) % 1 == pytest.approx(1.0, abs=1e-6)

    def test_escapa_caracteres_especiales(self):
        df = pd.DataFrame({"x": ["50%"]}, index=["a_b"])
        tex = tabla_celdas(df).latex()
        assert r"50\%" in tex and r"a\_b" in tex

    def test_guarda(self, datos, tmp_path):
        ruta = tabla_celdas(datos).guarda(tmp_path / "sub" / "t.tex")
        assert ruta.read_text(encoding="utf-8").startswith("% Generado por hoja_examen")


class TestApaisado:
    def test_latex_gira_con_pivote_en_la_rejilla(self):
        b = gantt_celdas(list("AB"), n_periodos=19)
        tex = b.latex()
        assert "rotate=90,transform shape" in tex
        # el pivote queda ancho_celdas celdas por debajo del borde superior de la región
        assert f"shift={{(0,{-b.ancho_celdas * CELDA_CM:g})}}" in tex
        # la caja reserva ancho_celdas líneas de alto y n_filas celdas de ancho
        m = re.search(r"\\useasboundingbox \(0,0\) rectangle \(([\d.]+),(-[\d.]+)\)", tex)
        assert float(m.group(1)) == pytest.approx(b.n_filas * CELDA_CM)
        assert -float(m.group(2)) == pytest.approx((b.ancho_celdas - 1) * CELDA_CM + 0.15)

    def test_vertical_no_gira(self):
        assert "rotate" not in gantt_celdas(list("AB"), n_periodos=12).latex()

    def test_caja_de_altura_cero(self):
        # sin altura propia: si el bloque abre la página, la 1ª línea base queda a \\topskip
        assert "\\useasboundingbox (0,0) rectangle" in gantt_celdas(["A"], n_periodos=3).latex()


def test_marcas_de_los_ejes_sin_solaparse():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from hoja_examen import figura_a_rejilla
    fig, ax = plt.subplots()
    x = np.linspace(9.2, 11.8, 50)
    ax.plot(x, np.exp(-(x - 10.5) ** 2))
    figura_a_rejilla(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    cajas = sorted((l.get_window_extent(r) for l in ax.xaxis.get_ticklabels() if l.get_text()), key=lambda c: c.x0)
    assert all(a.x1 <= b.x0 for a, b in zip(cajas, cajas[1:]))
    assert all(len(l.get_text().split(".")[-1]) <= 2 for l in ax.xaxis.get_ticklabels())


@requiere_pdflatex
def test_figura_ancha_no_se_gira_por_poco(tmp_path):
    from hoja_examen import figura_celdas
    import subprocess
    tex = tmp_path / "f.tex"
    tex.write_text(r"\documentclass[border=0pt]{standalone}\begin{document}\rule{24cm}{6cm}\end{document}")
    subprocess.run(["pdflatex", "-interaction=batchmode", "f.tex"], cwd=tmp_path, capture_output=True)
    assert not figura_celdas(tmp_path / "f.pdf").apaisado          # 24 cm en 19: escala 0,79, girada solo ganaría 1,26 veces


def test_br_nunca_llega_al_documento():
    import pandas as pd
    from hoja_examen import tabla_celdas, _tex
    df = pd.DataFrame({"CUR<br>(k€/sem)": ["a<br>b", "c"]}, index=["x<br/>y", "z"])
    tex = tabla_celdas(df).latex()
    assert "<br" not in tex and "&lt;" not in tex
    assert "<br" not in _tex("uno<br>dos")


def test_perfiles_de_hoja():
    import os
    import subprocess
    import sys
    from pathlib import Path
    for perfil, esperado in {"EIIIA": "38 48", "oxford": "36 50", "remarkable": "30 41"}.items():
        r = subprocess.run([sys.executable, "-c", "import hoja_examen as h; print(h.ANCHO_UTIL_CELDAS, h.ALTO_UTIL_CELDAS)"],
                           capture_output=True, text=True, cwd=Path(__file__).parent, env={**os.environ, "HOJA_PERFIL": perfil})
        assert r.stdout.split() == esperado.split(), (perfil, r.stdout, r.stderr)
