"""Ackoff: Python (producto cartesiano) frente a Rust (búsqueda ramificada). Uso:
PYTHONPATH=/tmp/pmule_rs_wheel python rust/tests/bench_ackoff.py"""
import os
import random
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import pmule
from pmule import ProjectGraph


def tabla(n, seed, ventana, grado):
    rng = random.Random(seed)
    nombres = [f"T{i:03d}" for i in range(n)]
    t = {nombres[0]: set()}
    for j in range(1, n):
        cand = nombres[max(0, j - ventana):j]
        t[nombres[j]] = set(rng.sample(cand, rng.randint(0, min(len(cand), grado))))
    return t


def caso(n, seed, ventana, grado, red):
    t = tabla(n, seed, ventana, grado)
    pg = ProjectGraph.from_dict_of_sets(t, simplify=True)
    rng = random.Random(seed)
    d = pd.Series({a: float(rng.randint(2, 6)) for a in t})
    dmin = pd.Series({a: max(1.0, d[a] - rng.randint(0, 2)) for a in t})
    c = pd.Series({a: float(rng.randint(1, 5)) for a in t})
    R = pg.path_matrix(dummies=False)
    out = {}
    for modo in ("force", "0"):
        os.environ["PMULE_RS"] = modo
        t0 = time.perf_counter()
        _, b, dd, _ = pg.ackoff(d, dmin, c, reduction=red)
        out[modo] = (time.perf_counter() - t0, b, dd)
    assert out["force"][1] == out["0"][1] and out["force"][2].equals(out["0"][2])
    print(f"n={n:3d} rutas={len(R):5d} pasos={len(out['force'][1]):2d}  Python {out['0'][0]:8.3f} s   Rust {out['force'][0]:7.3f} s")


if __name__ == "__main__":
    print("motor:", pmule.motor())
    for n, ven, gr, red in [(15, 4, 2, 10), (25, 5, 3, 10), (35, 6, 3, 10), (45, 6, 3, 10)]:
        caso(n, 1, ven, gr, red)
