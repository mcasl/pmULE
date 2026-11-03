"""ackoff_mincut: Ackoff-Sasieni sin construir rutas, con las actividades ``inf`` fuera de todo corte."""
import random

import numpy as np
import pandas as pd
import pytest

import pmule
from test_rust_acelerador import tabla_aleatoria


def _caso(sem, p_inf=0.2):
    rnd = random.Random(sem)
    n = rnd.randint(5, 14)
    pg = pmule.ProjectGraph.from_dict_of_sets(tabla_aleatoria(n, sem), simplify=True)
    acts = list(pg.actual_activities)
    d = pd.Series({a: rnd.randint(2, 9) for a in acts}, dtype=float)
    m = pd.Series({a: max(1, int(d[a]) - rnd.randint(0, 3)) for a in acts}, dtype=float)
    c = pd.Series({a: (np.inf if rnd.random() < p_inf else rnd.randint(1, 9)) for a in acts}, dtype=float)
    return pg, d, m, c


@pytest.mark.parametrize("sem", range(60))
def test_mincut_mismo_coste_que_rutas_y_sin_inf(sem):
    pg, d, m, c = _caso(sem)
    _, b1, _, _ = pg.ackoff(d, m, c, reduction=40, tabla=False)
    tabla, b2, d2, a2 = pg.ackoff(d, m, c, reduction=40, metodo="mincut")
    assert tabla is None
    coste = lambda b, k: sum(c[x] for x in b[k])
    assert len(b1) == len(b2)
    for k in b2:
        assert np.isfinite(coste(b2, k)) and coste(b1, k) == coste(b2, k)
    infinitas = c.index[np.isinf(c)]
    assert (d2[infinitas] == d[infinitas]).all()       # las inf no se acortan nunca
    assert (a2[infinitas] == (d - m)[infinitas]).all()  # sus periodos disponibles quedan sin tocar
    assert (d2 >= m).all()


@pytest.mark.parametrize("sem", range(10))
def test_auto_equivale_a_rutas_con_pocas_rutas(sem):
    pg, d, m, c = _caso(sem)
    _, b1, _, _ = pg.ackoff(d, m, c, reduction=40, tabla=False)
    _, b2, _, _ = pg.ackoff(d, m, c, reduction=40, tabla=False, metodo="auto")
    assert b1 == b2


def test_auto_usa_mincut_con_muchas_rutas(monkeypatch):
    pg, d, m, c = _caso(3, p_inf=0)
    monkeypatch.setattr(pmule, "_MAX_RUTAS_ACKOFF", 0)
    tabla, _, _, _ = pg.ackoff(d, m, c, reduction=5, metodo="auto")
    assert tabla is None


def test_ruta_critica_solo_con_inf_detiene():
    # a -> b -> c, b = inf con periodos disponibles: el unico camino critico contiene a y c (finitas) y b
    pg = pmule.ProjectGraph.from_dict_of_sets({"A": set(), "B": {"A"}, "C": {"B"}}, simplify=True)
    d = pd.Series({"A": 3.0, "B": 3.0, "C": 3.0}); m = pd.Series({"A": 3.0, "B": 1.0, "C": 3.0})
    c = pd.Series({"A": 1.0, "B": np.inf, "C": 1.0})
    for metodo in ("rutas", "mincut"):
        _, best, dur, ava = pg.ackoff(d, m, c, reduction=5, metodo=metodo)
        assert best == {} and (dur == d).all() and ava["B"] == 2


def test_valida_enteros():
    pg, d, m, c = _caso(0)
    with pytest.raises(ValueError):
        pg.ackoff_mincut(d + 0.5, m, c)
    with pytest.raises(ValueError):
        pg.ackoff(d, m, c, metodo="otro")
