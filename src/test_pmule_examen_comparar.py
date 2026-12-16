"""Comparación de la respuesta escrita en una casilla con la solución."""
import pytest

from pmule_examen.comparar import estado_casilla, normaliza
from pmule_examen.ficha import Casilla


def casilla(esperado, alternativas=()):
    return Casilla(id="x", caja_cm=(0, 0, 1, 1), esperado=esperado, alternativas=tuple(alternativas),
                   grupo="g", puntua=esperado is not None)


@pytest.mark.parametrize("escrito", ["9.4", "9,4", " 9,4 ", "9,40"])
def test_coma_y_punto(escrito):
    assert estado_casilla(escrito, casilla("9,4")) == "ok"


@pytest.mark.parametrize("escrito", ["", "_", "  "])
def test_en_blanco_con_valor_es_mal(escrito):
    assert estado_casilla(escrito, casilla("9,4")) == "mal"


def test_valor_distinto_es_mal():
    assert estado_casilla("9,5", casilla("9,4")) == "mal"


def test_alternativas():
    c = casilla("527", ["427"])
    assert estado_casilla("427", c) == "ok"
    assert estado_casilla("527", c) == "ok"
    assert estado_casilla("477", c) == "mal"


def test_solucion_en_blanco_se_ignora():
    assert estado_casilla("12", casilla(None)) == "ignorada"
    assert estado_casilla("", casilla(None)) == "ignorada"


def test_signo_de_duda():
    assert estado_casilla("?", casilla("9,4")) == "duda"


def test_texto_no_numerico():
    assert estado_casilla("H-J-L", casilla("h-j-l")) == "ok"


def test_normaliza():
    assert normaliza(" 9.40 ") == "9.4"
    assert normaliza("12,0") == "12"
    assert normaliza("-0") == "0"


@pytest.mark.parametrize("escrito", ["", "_", "0"])
def test_blanco_como_alternativa_equivale_a_cero(escrito):
    assert estado_casilla(escrito, casilla("0", [""])) == "ok"


def test_blanco_alternativo_no_acepta_otro_valor():
    assert estado_casilla("3", casilla("0", [""])) == "mal"


@pytest.mark.parametrize("escrito", ["H-J-L", "H–J–L", "H—J—L", " h-j-l "])
def test_guiones_equivalentes(escrito):
    assert estado_casilla(escrito, casilla("H–J–L")) == "ok"
