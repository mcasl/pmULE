"""Logo y nombre de la titulación en la cabecera de la hoja de examen."""
from pathlib import Path

import pytest

from pmule_examen.generar import PLANTILLA_POR_OMISION, RAIZ, aplica_titulacion

PLANTILLA = (RAIZ / PLANTILLA_POR_OMISION).read_text(encoding="utf-8")
LOGOS = RAIZ / "plantillas_examen" / "EIIIA" / "logos"


def test_los_logos_versionados_existen():
    assert (LOGOS / "aero.png").exists()
    assert (LOGOS / "EIIIA.tikz").exists()


def test_por_omision_logo_vectorial_de_la_eiiia_y_sin_nombre_de_grado():
    r = aplica_titulacion(PLANTILLA, "EIIIA")
    assert "logo-aeroespacial.png" not in r
    assert str(LOGOS / "EIIIA.tikz") in r
    assert r"\usebox" in r
    assert r"\def\titulacion{  \underline{\hspace{4cm}} }" in r
    assert "Aeroespacial" not in r


def test_aero_conserva_su_logo_png_y_su_nombre_de_grado():
    r = aplica_titulacion(PLANTILLA, "aero")
    assert str(LOGOS / "aero.png") in r
    assert "Aeroespacial" in r
    assert "EIIIA.tikz" not in r


def test_texto_de_la_titulacion_en_dos_lineas():
    r = aplica_titulacion(PLANTILLA, "EIIIA", ["Grado en Ingeniería", "Informática"])
    assert r"\textcolor{blue}{Grado en Ingeniería}\\[\myVSpace] \textcolor{blue}{Informática}" in r


def test_titulacion_sin_logo_falla_con_mensaje():
    with pytest.raises(ValueError, match="no hay logo"):
        aplica_titulacion(PLANTILLA, "inexistente")


def test_plantilla_no_carga_babel_dos_veces():
    """LyX ya añade \\usepackage[modifiers...]{babel}; cargarlo también en el preámbulo choca ('Option clash')."""
    assert r"\usepackage{babel}" not in PLANTILLA
    assert r"\spanishdeactivate" not in PLANTILLA
