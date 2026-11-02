"""R' canónica: ``path_matrix(dummies=False)`` = cadenas maximales del grafo de Roy reducido, independiente del dibujo del PERT."""
import unittest

import pandas as pd

from pmule import PredecessorTable, ProjectGraph

# A y B sin predecesoras; C tras B; D tras A y C; E tras A y B. El PERT simplificado tiene dos ficticias (@2→3, @3→4)
# encadenadas que dan un camino B → D que se salta C: una fila «atajo» en la R del grafo de flechas.
TABLA = {"A": set(), "B": set(), "C": {"B"}, "D": {"A", "C"}, "E": {"A", "B"}}


def cadenas_maximales(tabla):
    """Referencia independiente: DFS sobre las predecesoras inmediatas de ``PredecessorTable``."""
    inm = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).immediate_predecessor
    suc = {a: sorted(b for b in inm if a in inm[b]) for a in inm}
    rutas = []

    def dfs(camino):
        if not suc[camino[-1]]:
            rutas.append(list(camino))
        for s in suc[camino[-1]]:
            dfs(camino + [s])
    for a in sorted(a for a in inm if not inm[a]):
        dfs([a])
    return rutas


class TestRutasCanonicas(unittest.TestCase):
    def setUp(self):
        self.pg = ProjectGraph.from_dict_of_sets(TABLA, simplify=True)

    def test_sin_ficticias_son_las_cadenas_maximales(self):
        self.assertEqual(list(self.pg.paths(dummies=False).values()), cadenas_maximales(TABLA))
        self.assertEqual(list(self.pg.paths(dummies=False)), [f"Route_{i}" for i in range(1, 5)])
        R = self.pg.path_matrix(dummies=False)
        self.assertEqual(R.shape, (4, 5))
        self.assertEqual({tuple(c for c in R.columns if R.loc[r, c]) for r in R.index},
                         {("A", "D"), ("A", "E"), ("B", "C", "D"), ("B", "E")})

    def test_con_ficticias_conserva_los_caminos_del_pert(self):
        self.assertEqual(len(self.pg.paths(dummies=True)), 5)      # incluye B → @ → @ → D, que se salta C

    def test_sensibilidad_con_duracion_nula_no_depende_del_dibujo(self):
        d = {"A": 1, "B": 3, "C": 0, "D": 2, "E": 1}
        s = self.pg.tau_sensitivity(d)
        self.assertEqual(self.pg.tau(d), 5)
        self.assertEqual(s.to_dict(), {"A": 0.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 0.0})
        self.assertEqual({tuple(v) for v in self.pg.critical_path(d).values()}, {("B", "C", "D")})

    def test_aleatorios(self):
        import random
        for seed in range(25):
            rng = random.Random(seed)
            nombres = [f"T{i:02d}" for i in range(6 + seed % 9)]
            perm = nombres[:]; rng.shuffle(perm)
            tabla = {perm[0]: set()}
            for j in range(1, len(perm)):
                cand = perm[max(0, j - 4):j]
                tabla[perm[j]] = set(rng.sample(cand, rng.randint(0, min(3, len(cand)))))
            pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
            self.assertEqual(list(pg.paths(dummies=False).values()), cadenas_maximales(tabla), seed)


if __name__ == "__main__":
    unittest.main()
