"""Punto de cruce Python / Rust de cada función con umbral (para fijar los `_UMBRAL_*` de pmule.py).
Tiempos «en frío» (se vacía la caché de Project de Rust antes de cada llamada), mínimo de varias repeticiones.
Uso: PYTHONPATH=/tmp/pmule_rs_wheel python rust/tests/bench_umbrales.py"""
import os
import random
import sys
import time
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import pmule
from pmule import PredecessorTable, ProjectGraph, _orden_topologico, _planificar_paralelo


def tabla(n, seed, ventana=6, grado=3):
    rng = random.Random(seed)
    nombres = [f"T{i:04d}" for i in range(n)]
    t = {nombres[0]: set()}
    for j in range(1, n):
        cand = nombres[max(0, j - ventana):j]
        t[nombres[j]] = set(rng.sample(cand, rng.randint(0, min(len(cand), grado))))
    return t


def mejor(f, rep):
    m = 1e99
    for _ in range(rep):
        pmule._RS_CACHE_PREDS.clear()
        t0 = time.perf_counter()
        f()
        m = min(m, time.perf_counter() - t0)
    return m


def en(modo, f, rep):
    with mock.patch.dict(os.environ, {"PMULE_RS": modo}):
        return mejor(f, rep)


def fila(nombre, tam, f, rep=5):
    py, rs = en("0", f, rep), en("force", f, rep)
    print(f"{nombre:10s} {tam:>8} Python {py*1e3:9.3f} ms   Rust {rs*1e3:9.3f} ms   {'RUST' if rs < py else 'python'} x{py/rs:5.2f}", flush=True)


def planificador():
    for n in (5, 10, 20, 40, 60, 80, 120, 150, 250):
        t = tabla(n, n)
        preds = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in t.items()}, simplify=True).immediate_predecessor
        rng = np.random.default_rng(n)
        dur = {a: int(rng.integers(0, 6)) for a in t}
        dem = {a: rng.integers(0, 4, 2).astype(float) for a in t}
        hor = sum(dur.values()) + 10
        lim = np.array([[4.0] * (hor + 8)] * 1 + [[5.0] * (hor + 8)])
        orden = _orden_topologico(preds)
        fila("planific.", f"n={n}", lambda: _planificar_paralelo(preds, orden, dur, dem, lim.copy(), hor, ["R1", "R2"]))


def fondahl():
    for n in (5, 10, 20, 40, 80, 150, 300, 600):
        t = tabla(n, n)
        inm = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in t.items()}, simplify=True).immediate_predecessor
        fila("fondahl", f"n={n}", lambda: pmule.fondahl_construct(inm))


def simplifica():
    for n in (5, 10, 20, 40, 80, 150, 300, 600):
        t = tabla(n, n)

        def crear():
            with mock.patch.object(pmule, "_fondahl_rs_ok", lambda k: False):
                return PredecessorTable.from_dict_of_sets({k: set(v) for k, v in t.items()}, simplify=True).create_project()
        g = crear().pert_graph.number_of_edges()
        fila("simplify", f"n={n} e={g}", crear, rep=3)


def ackoff():
    for n, ven, gr in [(8, 3, 2), (12, 4, 2), (18, 4, 3), (25, 5, 3), (35, 6, 3), (45, 6, 3)]:
        t = tabla(n, 1, ven, gr)
        pg = ProjectGraph.from_dict_of_sets(t, simplify=True)
        rng = random.Random(n)
        d = pd.Series({a: float(rng.randint(2, 6)) for a in t})
        dmin = pd.Series({a: max(1.0, d[a] - rng.randint(0, 2)) for a in t})
        c = pd.Series({a: float(rng.randint(1, 5)) for a in t})
        r = len(pg.path_matrix(dummies=False))
        fila("ackoff", f"rutas={r}", lambda: pg.ackoff(d, dmin, c, reduction=10), rep=3)


if __name__ == "__main__":
    print("motor:", pmule.motor())
    for f in (planificador, fondahl, simplifica, ackoff):
        f()
