"""pmule_rs contra pmule.py (oraculo). Ejecutar con el venv de pmULE:
   PMULE_RS_PATH=<carpeta con pmule_rs*.so> .venv/bin/python -m pytest rust/tests -q
"""
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, os.environ.get("PMULE_RS_PATH", "/tmp/pmule_rs_wheel"))
import pmule  # noqa: E402
import pmule_rs  # noqa: E402
from pmule import PredecessorTable, ProjectGraph, _cpm_puro, _orden_topologico, _planificar_paralelo  # noqa: E402


def tabla_aleatoria(n, seed, ventana=6, grado=3):
    rng = random.Random(seed)
    nombres = [f"T{i:03d}" for i in range(n)]
    perm = nombres[:]
    rng.shuffle(perm)                       # los nombres no siguen el orden topologico
    tabla = {perm[0]: set()}
    for j in range(1, n):
        cand = perm[max(0, j - ventana):j]
        k = rng.randint(0, min(len(cand), grado))
        tabla[perm[j]] = set(rng.sample(cand, k))
    return tabla


CASOS = [(5 + 3 * s, s, 3 + s % 6, 2 + s % 3) for s in range(30)]


@pytest.mark.parametrize("n,seed,ventana,grado", CASOS)
def test_inmediatas_y_distantes(n, seed, ventana, grado):
    tabla = tabla_aleatoria(n, seed, ventana, grado)
    pt = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True)
    P = pmule_rs.Project(tabla)
    assert P.names() == sorted(tabla)
    assert {k: sorted(v) for k, v in pt.immediate_predecessor.items()} == P.immediate()
    M = P.distant_matrix()
    ix = {a: i for i, a in enumerate(P.names())}
    for a, dist in pt.distant_predecessor.items():
        assert sorted(dist) == P.distant(a)
        assert set(np.flatnonzero(M[ix[a]])) == {ix[x] for x in dist}
    assert list(P.n_ancestors()) == [len(pt.distant_predecessor[a]) for a in P.names()]


def test_ciclos():
    with pytest.raises(ValueError, match="ciclo"):
        pmule_rs.Project({"a": {"b"}, "b": {"c"}, "c": {"a"}})
    with pytest.raises(ValueError, match="ciclo"):
        pmule_rs.Project({"a": {"a"}})


def test_predecesora_no_declarada():
    P = pmule_rs.Project({"b": {"a"}})
    assert P.names() == ["a", "b"] and P.immediate() == {"a": [], "b": ["a"]}


@pytest.mark.parametrize("n,seed,ventana,grado", CASOS)
def test_cpm_entero_y_real(n, seed, ventana, grado):
    tabla = tabla_aleatoria(n, seed, ventana, grado)
    P = pmule_rs.Project(tabla)
    preds = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).immediate_predecessor
    rng = random.Random(seed)
    dur = {a: rng.randint(0, 9) for a in P.names()}
    ES, LS, T = _cpm_puro(preds, dur, _orden_topologico(preds))
    t = np.array([dur[a] for a in P.names()], dtype=np.int64)
    for r in (P.cpm_int(t), P.cpm(t.astype(float))):
        assert r["tau"] == T
        assert list(r["es"]) == [ES[a] for a in P.names()]
        assert list(r["ls"]) == [LS[a] for a in P.names()]
        assert list(r["total_float"]) == [LS[a] - ES[a] for a in P.names()]
        assert all(r["free_float"] >= 0) and all(r["free_float"] <= r["total_float"])


@pytest.mark.parametrize("n,seed,ventana,grado", CASOS)
def test_lotes_igual_que_roydag(n, seed, ventana, grado):
    tabla = tabla_aleatoria(n, seed, ventana, grado)
    P = pmule_rs.Project(tabla)
    dag = ProjectGraph.from_dict_of_sets(tabla, simplify=True).roy_dag()
    ix = {a: i for i, a in enumerate(P.names())}
    rng = np.random.default_rng(seed)
    T = rng.integers(0, 12, (len(ix), 70)).astype(float)
    T[:, ::5] = rng.lognormal(1, .5, (len(ix), 14))
    Ttopo = T[[ix[a] for a in dag.acts]]
    m1, t1 = dag.critical_mask(Ttopo)
    for blk in (1, 7, 64):
        m2, t2 = P.batch_critical_mask(T, blk)
        assert np.array_equal(t1, t2) and np.array_equal(P.batch_tau(T, blk), t1)
        assert np.array_equal(m1, m2[[ix[a] for a in dag.acts]])


@pytest.mark.parametrize("n,seed,ventana,grado", CASOS)
def test_sensibilidad_sin_rutas_igual_que_con_R(n, seed, ventana, grado):
    tabla = tabla_aleatoria(n, seed, ventana, grado)
    P = pmule_rs.Project(tabla)
    if P.route_counts()[2] > 2000:
        pytest.skip('demasiadas rutas para el oraculo basado en R')
    R = ProjectGraph.from_dict_of_sets(tabla, simplify=True).path_matrix(dummies=False)
    cols = list(R.columns)
    ix = {a: i for i, a in enumerate(P.names())}
    perm = [ix[a] for a in cols]
    rng = np.random.default_rng(seed)
    # duraciones >= 1 y muchos empates: con duraciones nulas el grafo de flechas de pmULE puede tener rutas «atajo»
    # (se saltan una actividad) que empatan con la ruta completa y cambian el reparto de la sensibilidad
    T = rng.integers(1, 4, (len(ix), 40)).astype(float)
    sens_sum = np.zeros(len(ix)); crit_sum = np.zeros(len(ix)); taus = []
    for j in range(T.shape[1]):
        t = np.ascontiguousarray(T[:, j])
        L = R.values @ t[perm]
        tau = L.max(); crit = np.isclose(L, tau)
        grad = R.values[crit].sum(axis=0) / crit.sum()
        g_rs, tau_rs = P.sensitivity(t)
        assert tau_rs == tau
        assert np.allclose(g_rs[perm], grad)
        sens_sum[perm] += grad; taus.append(tau)
    s = P.batch_sensitivity(T)
    assert np.array_equal(s["tau"], taus)
    assert np.allclose(s["sensitivity_mean"], sens_sum / T.shape[1])
    # indice de criticidad = frecuencia con que la actividad esta en alguna ruta critica
    esperado = np.zeros(len(ix))
    for j in range(T.shape[1]):
        L = R.values @ T[perm, j]; crit = np.isclose(L, L.max())
        esperado[perm] += (R.values[crit].sum(axis=0) > 0)
    assert np.allclose(s["criticality_index"], esperado / T.shape[1])


@pytest.mark.parametrize("n,seed,ventana,grado", CASOS)
def test_rutas_y_rutas_criticas(n, seed, ventana, grado):
    tabla = tabla_aleatoria(n, seed, ventana, grado)
    P = pmule_rs.Project(tabla)
    if P.route_counts()[2] > 2000:
        pytest.skip('demasiadas rutas para el oraculo basado en R')
    pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
    R = pg.path_matrix(dummies=False)
    nombres = P.names()
    esperadas = {tuple(c for c in R.columns if R.loc[r, c]) for r in R.index}
    ip, ind = P.routes()
    rutas = [tuple(nombres[i] for i in ind[ip[k]:ip[k + 1]]) for k in range(len(ip) - 1)]
    assert rutas == sorted(rutas)                                                       # orden lexicografico por nombres
    assert len(rutas) == len(set(rutas)) == P.route_counts()[2]
    propias = {tuple(sorted(r)) for r in rutas}
    assert propias <= {tuple(sorted(r)) for r in esperadas}                             # toda cadena del DAG es una fila de R
    for extra in {tuple(sorted(r)) for r in esperadas} - propias:                       # filas de R que no son cadenas: atajos
        assert any(set(extra) < set(r) for r in rutas)                                  # que se saltan actividades de una ruta
    rng = random.Random(seed)
    dur = {a: rng.randint(1, 4) for a in nombres}
    t = np.array([dur[a] for a in nombres], dtype=np.int64)
    ip, ind = P.critical_routes_int(t)
    crit = {frozenset(nombres[i] for i in ind[ip[k]:ip[k + 1]]) for k in range(len(ip) - 1)}
    assert crit == {frozenset(v) for v in pg.critical_path(dur).values()}
    ip2, ind2 = P.critical_routes(t.astype(float))
    assert np.array_equal(ip, ip2) and np.array_equal(ind, ind2)


@pytest.mark.parametrize("n,seed,ventana,grado", CASOS[:15])
def test_criticidad_blanda(n, seed, ventana, grado):
    tabla = tabla_aleatoria(n, seed, ventana, grado)
    P = pmule_rs.Project(tabla)
    dag = ProjectGraph.from_dict_of_sets(tabla, simplify=True).roy_dag()
    ix = {a: i for i, a in enumerate(P.names())}
    t = np.random.default_rng(seed).uniform(0.5, 9, len(ix))
    betas = np.array([0.0, 0.05, 0.5, 2.0, 40.0])
    crit_r, tau_r = dag.soft_criticality(t[[ix[a] for a in dag.acts]], betas)
    crit, tau = P.soft_criticality(t, betas, 2)
    assert np.allclose(crit[[ix[a] for a in dag.acts]], crit_r, atol=1e-12)
    assert np.allclose(tau, tau_r, equal_nan=True)
    with pytest.raises(ValueError):
        P.soft_criticality(t, np.array([-1.0]))


def datos_recursos(tabla, seed, K=2):
    P = pmule_rs.Project(tabla)
    nombres = P.names()
    preds = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).immediate_predecessor
    rng = np.random.default_rng(seed)
    dur = {a: int(rng.integers(0, 6)) for a in nombres}
    dem = {a: rng.integers(0, 4, K).astype(float) for a in nombres}
    return P, nombres, preds, dur, dem


@pytest.mark.parametrize("n,seed,ventana,grado", CASOS)
def test_planificacion_con_recursos(n, seed, ventana, grado):
    tabla = tabla_aleatoria(n, seed, ventana, grado)
    P, nombres, preds, dur, dem = datos_recursos(tabla, seed)
    K = 2; etiquetas = ["R1", "R2"]
    horizonte = sum(dur.values()) + 10; ancho = horizonte + max(dur.values()) + 1
    limite = np.array([[4.0] * ancho, [5.0] * ancho])
    orden = _orden_topologico(preds)
    inicio, fin, traza, _ = _planificar_paralelo(preds, orden, dur, dem, limite.copy(), horizonte, etiquetas)
    r = P.sgs_parallel(np.array([dur[a] for a in nombres], dtype=np.int64), np.array([dem[a] for a in nombres]), limite, horizonte, True)
    assert list(r["start"]) == [inicio[a] for a in nombres]
    assert list(r["fin"]) == [fin[a] for a in nombres]
    tr = [(p, nombres[a], "empieza" if e else "espera", ", ".join(etiquetas[k] for k in range(K) if m >> k & 1)) for p, a, e, m in r["trace"]]
    assert tr == traza


def test_recursos_infactible_y_lote():
    tabla = tabla_aleatoria(30, 3, 5, 3)
    P, nombres, preds, dur, dem = datos_recursos(tabla, 3)
    limite = np.array([[4.0] * 200, [5.0] * 200])
    D = np.random.default_rng(1).integers(0, 6, (len(nombres), 25)).astype(np.int64)
    demanda = np.array([dem[a] for a in nombres])
    horizonte = int(D.sum(axis=0).max()) + 10
    limite = np.array([[4.0] * (horizonte + 7), [5.0] * (horizonte + 7)])
    tm, st = P.sgs_batch(D, demanda, limite, horizonte)
    orden = _orden_topologico(preds)
    for j in range(D.shape[1]):
        d = {a: int(D[i, j]) for i, a in enumerate(nombres)}
        inicio, fin, _, _ = _planificar_paralelo(preds, orden, d, dem, limite.copy(), horizonte, ["R1", "R2"])
        assert tm[j] == max(fin.values()) and list(st[:, j]) == [inicio[a] for a in nombres]
    demanda_imposible = demanda.copy(); demanda_imposible[0, 0] = 99
    with pytest.raises(ValueError, match="factible"):
        P.sgs_parallel(np.array([5] * len(nombres), dtype=np.int64), demanda_imposible, limite, 20)
