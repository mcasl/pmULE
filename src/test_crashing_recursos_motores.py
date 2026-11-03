"""`crashing_recursos` da lo mismo con el planificador de Python (`PMULE_RS=0`) y con el camino rápido de Rust (`force`):
duración final, coste, duraciones por actividad y la tabla de pasos."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from pmule import ProjectGraph
from test_rust_acelerador import con, tabla_aleatoria


def datos(seed, n):
    tabla = tabla_aleatoria(n, seed, ventana=2 + seed % 4, grado=1 + seed % 3)
    pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
    rng = random.Random(seed)
    acts = list(tabla)
    data = pd.DataFrame({"duration": {a: rng.randint(2, 7) for a in acts},
                         "R1": {a: rng.randint(0, 2) for a in acts},
                         "R2": {a: rng.randint(0, 1) for a in acts}})
    mind = {a: max(1, int(data.loc[a, "duration"]) - rng.randint(0, 3)) for a in acts}
    coste = {a: (float("inf") if rng.random() < 0.1 else float(rng.randint(1, 4))) for a in acts}
    return pg, data, mind, coste


def ejecuta(modo, seed, n, reduccion):
    pg, data, mind, coste = datos(seed, n)
    with con(modo):
        return pg.copy().crashing_recursos(data, "duration", ["R1", "R2"], [2, 2], mind, coste, reduccion=reduccion)


class CrashingRecursosMotores(unittest.TestCase):
    def test_python_y_rust_dan_lo_mismo(self):
        for seed in range(20):
            n = 8 + seed % 9
            with self.subTest(seed=seed, n=n):
                a, b = ejecuta("0", seed, n, 6), ejecuta("force", seed, n, 6)
                self.assertEqual(a.duracion_final, b.duracion_final)
                self.assertAlmostEqual(float(a.coste_total), float(b.coste_total))
                self.assertTrue(a.duraciones.sort_index().equals(b.duraciones.sort_index()))
                ta, tb = getattr(a, "tabla", None), getattr(b, "tabla", None)
                if ta is not None and tb is not None:
                    self.assertTrue(pd.DataFrame(ta).equals(pd.DataFrame(tb)))


if __name__ == "__main__":
    unittest.main()
