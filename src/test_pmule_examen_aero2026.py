"""La ficha del aero_2026 reproduce la geometría y los criterios del examen real (sin datos de alumnos)."""
import json
from pathlib import Path

import pytest

from pmule_examen.comparar import estados_alumno
from pmule_examen.ficha import carga_ficha
from pmule_examen.hoja_respuestas import tablas_tikz
from pmule_examen.puntuar import puntua_alumno

AQUI = Path(__file__).parent
FICHA = AQUI.parent / "notebooks/examenes/aero_2026/ficha.toml"


@pytest.fixture(scope="module")
def ficha():
    return carga_ficha(FICHA)


def correctas(ficha):
    return {i: (c.esperado or "") for i, c in ficha.casillas.items()}


def test_ids_y_cajas_coinciden_con_corrige(ficha):
    golden = json.loads((AQUI / "tests_examen/aero_2026_celdas.json").read_text(encoding="utf-8"))
    assert set(golden) == set(ficha.casillas)
    for i, caja in golden.items():
        assert ficha.casillas[i].caja_cm == pytest.approx(caja, abs=1e-5), i


def test_todo_correcto_da_12_y_nota_10(ficha):
    r = puntua_alumno(ficha, estados_alumno(ficha, correctas(ficha)))
    assert [r.puntos[f"p{k}"] for k in range(1, 7)] == [2] * 6
    assert (r.total, r.nota) == (12, 10)


def test_p1_un_error_vale_1_5_y_dos_en_una_columna_0(ficha):
    resp = correctas(ficha)
    resp["r1.A.1"] = "99"
    assert puntua_alumno(ficha, estados_alumno(ficha, resp)).puntos["p1"] == 1.5
    resp["r1.B.1"] = "99"
    assert puntua_alumno(ficha, estados_alumno(ficha, resp)).puntos["p1"] == 0
    resp = correctas(ficha) | {"r1.A.1": "99", "r1.B.2": "99"}
    assert puntua_alumno(ficha, estados_alumno(ficha, resp)).puntos["p1"] == 1


def test_p3_retraso_elegido_cero_o_blanco_y_suma_de_cuadrados(ficha):
    resp = correctas(ficha) | {"r3.A.5": "", "r3.D.5": "0", "r3.B.5": "527", "r3.E.5": "427", "r3.D.1": ""}
    r = puntua_alumno(ficha, estados_alumno(ficha, resp))
    assert r.puntos["p3"] == 2
    resp["r3.B.5"] = "2"
    assert puntua_alumno(ficha, estados_alumno(ficha, resp)).puntos["p3"] == 1.5


def test_p3_lo_escrito_donde_la_solucion_va_en_blanco_se_ignora(ficha):
    resp = correctas(ficha) | {"r3.A.2": "123", "r3.C.3": "9"}
    assert puntua_alumno(ficha, estados_alumno(ficha, resp)).puntos["p3"] == 2


def test_p4_caminos_en_cualquier_orden_y_repetido_cuenta_uno(ficha):
    resp = correctas(ficha) | {"cam.1": "I-J-L", "cam.2": "H-J-L"}
    assert puntua_alumno(ficha, estados_alumno(ficha, resp)).puntos["p4"] == 2
    resp = correctas(ficha) | {"cam.1": "H-J-L", "cam.2": "H-J-L"}
    assert puntua_alumno(ficha, estados_alumno(ficha, resp)).puntos["p4"] == 1.5


def test_p5_p6_pesos(ficha):
    resp = correctas(ficha) | {"s2.2": "11", "med.H": "1", "s2.5": ""}
    r = puntua_alumno(ficha, estados_alumno(ficha, resp))
    assert r.puntos["p5"] == pytest.approx(0.5 + 0 + 1)      # un error en med, s2.2 mal, nf bien
    assert r.puntos["p6"] == 1.5


def test_hoja_solucion_lleva_los_valores(ficha):
    s = tablas_tikz(ficha, solucion=True, cuadricula=False)
    for v in ("9,4", "551", "H–J–L", "I–J–L"):
        assert f"color{{blue}}{v}}}" in s


def test_ficha_define_donde_dibujar_la_puntuacion(ficha):
    for clave in ("mini_tabla_cm", "zona_mini_tabla_cm", "caja_nota_cm", "zona_nota_cm", "moodle_tarea"):
        assert clave in ficha.examen
