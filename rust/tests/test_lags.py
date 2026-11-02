"""Nodos start/finish explicitos y CPM con desfases (pmule_rs.Project.cpm_lags) contra un oraculo independiente:
grafo de networkx con start/finish, camino mas largo por programacion dinamica y enumeracion de TODAS las rutas
start->finish para las sensibilidades (fraccion de rutas criticas por nudo y por arco)."""
import os
import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, os.environ.get("PMULE_RS_PATH", "/tmp/pmule_rs_wheel"))
import pmule_rs  # noqa: E402
from test_oracle import tabla_aleatoria  # noqa: E402


def oraculo(P, t, avail, deliver, arc):
    nombres = P.names()
    G = nx.DiGraph()
    edges = P.edges()
    srcs, snks, arcs = set(P.sources()), set(P.sinks()), P.arcs()
    lag = {}
    for a in nombres:
        if a in srcs: lag[("start", a)] = avail[nombres.index(a)]
        if a in snks: lag[(a, "finish")] = deliver[nombres.index(a)]
    for k, e in enumerate(arcs): lag[e] = arc[k]
    assert set(lag) == set(edges)
    dur = {a: t[i] for i, a in enumerate(nombres)}; dur["start"] = dur["finish"] = 0.0
    for (u, v), l in lag.items(): G.add_edge(u, v, w=l + dur[v])
    rutas = list(nx.all_simple_paths(G, "start", "finish"))
    largo = [sum(G[u][v]["w"] for u, v in zip(r, r[1:])) for r in rutas]
    tau = max(largo)
    crit = [r for r, l in zip(rutas, largo) if abs(l - tau) <= 1e-9 * max(1.0, abs(tau))]
    nodo = {a: sum(a in r for r in crit) / len(crit) for a in nombres}
    arco = {e: sum(any((u, v) == e for u, v in zip(r, r[1:])) for r in crit) / len(crit) for e in edges}
    return tau, nodo, arco, len(crit)


@pytest.mark.parametrize("seed", range(60))
def test_cpm_lags_contra_oraculo(seed):
    n = 6 + seed % 9
    P = pmule_rs.Project(tabla_aleatoria(n, seed, ventana=3 + seed % 3, grado=1 + seed % 3))
    if P.route_counts()[2] > 3000: pytest.skip("demasiadas rutas para enumerar")
    rng = np.random.default_rng(seed)
    nombres = P.names(); srcs, snks = set(P.sources()), set(P.sinks())
    entero = seed % 2 == 0                                   # enteros: muchos empates
    gen = (lambda k: rng.integers(0, 4, k).astype(float)) if entero else (lambda k: rng.uniform(0, 3, k))
    t = gen(len(nombres)) + (1 if entero else 0.1)
    avail = np.array([x if a in srcs else 0.0 for a, x in zip(nombres, gen(len(nombres)))])
    deliver = np.array([x if a in snks else 0.0 for a, x in zip(nombres, gen(len(nombres)))])
    arc = gen(len(P.arcs()))
    r = P.cpm_lags(t, avail, deliver, arc)
    tau, nodo, arco, nrut = oraculo(P, t, avail, deliver, arc)
    assert r["tau"] == pytest.approx(tau, rel=1e-12)
    assert r["n_routes"] == nrut
    assert np.allclose(r["node_sensitivity"], [nodo[a] for a in nombres], atol=1e-12)
    edges = P.edges()
    ns, na = len(P.sources()), len(P.arcs())
    esperado = [arco[e] for e in edges]
    got = list(r["avail_sensitivity"][[nombres.index(a) for a in P.sources()]]) + list(r["arc_sensitivity"]) \
        + list(r["deliver_sensitivity"][[nombres.index(a) for a in P.sinks()]])
    assert np.allclose(got, esperado, atol=1e-12)


def test_sin_desfases_coincide_con_cpm():
    P = pmule_rs.Project(tabla_aleatoria(40, 3))
    t = np.random.default_rng(1).uniform(1, 9, 40)
    a, b = P.cpm_lags(t), P.cpm(t)
    assert a["tau"] == pytest.approx(b["tau"], rel=1e-12)
    assert np.allclose(a["es"], b["es"]) and np.allclose(a["ef"], b["ef"])
    g, _ = P.sensitivity(t)
    assert np.allclose(a["node_sensitivity"], g, atol=1e-12)


def test_nodos_explicitos():
    P = pmule_rs.Project({"A": set(), "B": set(), "C": {"A", "B"}, "D": {"C"}})
    assert P.nodes() == ["start", "A", "B", "C", "D", "finish"]
    assert P.edges() == [("start", "A"), ("start", "B"), ("A", "C"), ("B", "C"), ("C", "D"), ("D", "finish")]
    with pytest.raises(ValueError):
        pmule_rs.Project({"start": set()}).nodes()
    with pytest.raises(ValueError):
        P.cpm_lags(np.ones(4), avail=np.array([0, 0, 1.0, 0]))        # C no es fuente
