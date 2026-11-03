"""`_ruta_crashing` incremental: ejecuta Ackoff / crashing_recursos una vez y reproduce cada r; debe dar lo mismo que
recomenzar desde cero para cada r (la implementación anterior, aquí como oráculo)."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from pmule import ProjectGraph
from test_rust_acelerador import con, tabla_aleatoria


def ruta_antigua(pg, data, duration_label, min_durations, costs, reduccion_max, resource_labels=None, maximos=None):
    """Implementación previa: una ejecución completa por cada r."""
    d0 = data[duration_label].astype(float)
    mind = pd.Series(min_durations, dtype=float).reindex(d0.index)
    ucr = pd.Series(costs, dtype=float).reindex(d0.index)
    con_rec = resource_labels is not None
    T0 = (pg.copy().asignar_multi(data.copy(), duration_label, resource_labels, maximos,
                                  report=False, tikz=False, dibujar=False).duracion
          if con_rec else pg.duration(d0))
    ruta = [(0, d0.copy(), 0.0, float(T0))]
    previo = float(T0)
    for r in range(1, int(reduccion_max) + 1):
        if con_rec:
            cr = pg.copy().crashing_recursos(data, duration_label, resource_labels, maximos, mind, ucr, reduccion=r)
            dur, coste, T = cr.duraciones.astype(float), float(cr.coste_total), float(cr.duracion_final)
        else:
            _, _, dur, _ = pg.ackoff(d0, mind, ucr, reduction=r, report=False)
            dur = pd.Series(dur, dtype=float).reindex(d0.index)
            coste = float(((d0 - dur) * ucr.replace(np.inf, 0.0)).sum())
            T = float(pg.duration(dur))
        if T >= previo - 1e-9:
            break
        ruta.append((r, dur, coste, T))
        previo = T
    return ruta


def datos(seed, n, con_recursos):
    tabla = tabla_aleatoria(n, seed, ventana=2 + seed % 4, grado=1 + seed % 3)
    pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
    rng = random.Random(seed)
    acts = list(tabla)
    data = pd.DataFrame({"duration": {a: rng.randint(2, 6) for a in acts}})
    if con_recursos:
        data["R"] = {a: rng.randint(0, 2) for a in acts}
    mind = {a: max(1, int(data.loc[a, "duration"]) - rng.randint(0, 2)) for a in acts}
    coste = {a: (float("inf") if rng.random() < 0.1 else float(rng.randint(1, 4))) for a in acts}
    return pg, data, mind, coste


class TestRutaCrashingIncremental(unittest.TestCase):

    def comparar(self, seed, n, reduccion_max, con_recursos):
        pg, data, mind, coste = datos(seed, n, con_recursos)
        kw = dict(resource_labels=["R"], maximos=[2]) if con_recursos else {}
        esperada = ruta_antigua(pg, data, "duration", mind, coste, reduccion_max, **kw)
        obtenida = pg._ruta_crashing(data, "duration", mind, coste, reduccion_max, **kw)
        self.assertEqual(len(esperada), len(obtenida), f"seed={seed}")
        for (r0, d0, c0, t0), (r1, d1, c1, t1) in zip(esperada, obtenida):
            self.assertEqual(r0, r1)
            self.assertAlmostEqual(c0, c1)
            self.assertAlmostEqual(t0, t1)
            self.assertTrue(d0.sort_index().equals(d1.sort_index()), f"seed={seed} r={r0}")

    def test_sin_recursos_python_y_rust(self):
        for modo in ("0", "force"):
            with con(modo):
                for seed in range(25):
                    with self.subTest(modo=modo, seed=seed):
                        self.comparar(seed, 8 + seed % 7, 6, False)

    def test_con_recursos(self):
        for modo in ("0", "force"):
            with con(modo):
                for seed in range(12):
                    with self.subTest(modo=modo, seed=seed):
                        self.comparar(seed, 6 + seed % 4, 5, True)


if __name__ == "__main__":
    unittest.main()
