"""Reglas de puntuación y nota, replicando la rúbrica del aero_2026."""
from decimal import Decimal

import pytest

from pmule_examen.ficha import Ficha, Pregunta, Regla, ReglaNota
from pmule_examen.puntuar import puntua_alumno, puntua_pregunta, redondea_nota


def estados(**kw):
    return {k.replace("_", "."): v for k, v in kw.items()}


def p1():
    # 7 actividades x 5 columnas, como el apartado 1: columnas = último segmento del id
    ids = tuple(f"r1.{a}.{c}" for a in "ABC" for c in "12")
    return Pregunta(id="p1", maximo=2, reglas=(Regla("escala_columnas", (2, 1.5, 1, 0), ids, "ultimo"),)), ids


def todos_ok(ids):
    return {i: "ok" for i in ids}


def test_p1_escala_columnas():
    p, ids = p1()
    est = todos_ok(ids)
    assert puntua_pregunta(p, est) == 2
    est["r1.A.1"] = "mal"
    assert puntua_pregunta(p, est) == 1.5                          # un error en total
    est["r1.B.2"] = "mal"
    assert puntua_pregunta(p, est) == 1                            # dos errores en columnas distintas
    est["r1.C.1"] = "mal"
    assert puntua_pregunta(p, est) == 0                            # dos errores en la misma columna


def test_p5_escala_errores():
    ids = ("med.H", "med.I", "med.J")
    p = Pregunta("p5", 2, (Regla("escala_errores", (0.9, 0.5, 0), ids),))
    est = todos_ok(ids)
    assert puntua_pregunta(p, est) == 0.9
    est["med.H"] = "mal"
    assert puntua_pregunta(p, est) == 0.5
    est["med.I"] = "mal"
    assert puntua_pregunta(p, est) == 0
    est["med.J"] = "mal"
    assert puntua_pregunta(p, est) == 0                           # más errores que escalones: último valor


def test_por_casilla_suma():
    ids = ("s2.1", "s2.3", "s2.4", "s2.5")
    p = Pregunta("p6", 2, (Regla("por_casilla", (0.5,), ids),))
    est = {"s2.1": "ok", "s2.3": "mal", "s2.4": "ok", "s2.5": "ok"}
    assert puntua_pregunta(p, est) == 1.5


def test_todo_o_nada_y_ignorada_no_cuenta():
    ids = ("a", "b", "c")
    p = Pregunta("p2", 1, (Regla("todo_o_nada", (0.5,), ids),))
    assert puntua_pregunta(p, {"a": "ok", "b": "ok", "c": "ignorada"}) == 0.5
    assert puntua_pregunta(p, {"a": "ok", "b": "mal", "c": "ignorada"}) == 0


def test_casilla_sin_estado_cuenta_como_error():
    p = Pregunta("p2", 1, (Regla("todo_o_nada", (0.5,), ("a", "b")),))
    assert puntua_pregunta(p, {"a": "ok"}) == 0


def test_duda_como_ok_o_como_mal():
    p = Pregunta("p2", 1, (Regla("todo_o_nada", (0.5,), ("a", "b")),))
    est = {"a": "ok", "b": "duda"}
    assert puntua_pregunta(p, est, dudas_como="ok") == 0.5
    assert puntua_pregunta(p, est, dudas_como="mal") == 0


def ficha_con(preguntas, maximo=12):
    return Ficha(examen={}, tablas=(), casillas={}, preguntas=tuple(preguntas),
                 nota=ReglaNota(escala=10, maximo=maximo, decimales=1))


def test_dudosa_solo_si_cambia():
    p = Pregunta("p2", 1, (Regla("todo_o_nada", (0.5,), ("a", "b")),))
    q = Pregunta("p3", 1, (Regla("por_casilla", (0.5,), ("c",)),))
    f = ficha_con([p, q], maximo=1.5)
    r = puntua_alumno(f, {"a": "ok", "b": "duda", "c": "ok"})
    assert r.dudosas == frozenset({"p2"})
    r2 = puntua_alumno(f, {"a": "mal", "b": "duda", "c": "ok"})      # con 'a' mal la duda no cambia nada
    assert r2.dudosas == frozenset()
    assert r.puntos["p2"] == 0.5                                       # se guarda con la duda como correcta


def test_ajuste_manual_manda():
    p = Pregunta("p3", 2, (Regla("por_casilla", (0.5,), ("a", "b")),))
    f = ficha_con([p], maximo=2)
    r = puntua_alumno(f, {"a": "ok", "b": "ok"}, ajustes={"p3": 0.0})
    assert r.puntos["p3"] == 0.0 and r.total == 0


def test_redondeo_mitad_arriba():
    assert redondea_nota(9.9, 12, 10, 1) == Decimal("8.3")           # 8,25 sube
    assert redondea_nota(10, 12, 10, 1) == Decimal("8.3")            # 8,333…
    assert redondea_nota(12, 12, 10, 1) == Decimal("10.0")
    assert redondea_nota(0.6, 12, 10, 1) == Decimal("0.5")           # 0,5 exacto
    assert redondea_nota(0.7, 12, 10, 1) == Decimal("0.6")           # 0,583…


def test_nota_del_alumno():
    p = Pregunta("p5", 12, (Regla("escala_errores", (9.9, 0), ("a",)),))
    f = ficha_con([p], maximo=12)
    assert puntua_alumno(f, {"a": "ok"}).nota == Decimal("8.3")
