"""La R interna es un ndarray (``_matriz_R_np``); ``path_matrix`` sólo la envuelve en pandas, y ``critical_path``,
``monte_carlo`` y las funciones de crashing/VAN la usan sin construir el DataFrame."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import pmule
from pmule import PredecessorTable
from test_rust_acelerador import con, tabla_aleatoria


def proyecto(n, seed):
    return PredecessorTable.from_dict_of_sets(tabla_aleatoria(n, seed), simplify=True).create_project()


class MatrizNumpy(unittest.TestCase):
    def test_path_matrix_envuelve_la_matriz_numpy(self):
        for modo in ("0", "force"):
            for seed in range(10):
                with self.subTest(modo=modo, seed=seed), con(modo):
                    pg = proyecto(10 + seed, seed)
                    M, rutas, acts = pg._matriz_R_np(dummies=False)
                    df = pg.path_matrix(dummies=False)
                    self.assertEqual(list(df.index), rutas)
                    self.assertEqual(list(df.columns), acts)
                    np.testing.assert_array_equal(df.values, M)
                    self.assertEqual(acts, list(pg.actual_activities))

    def test_la_matriz_numpy_es_de_solo_lectura_y_la_cache_no_se_contamina(self):
        with con("force"):
            pg = proyecto(12, 3)
            M, _, _ = pg._matriz_R_np(dummies=False)
            with self.assertRaises(ValueError):
                M[0, 0] = 5
            df = pg.path_matrix(dummies=False)
            df.iloc[0, 0] = 7
            self.assertNotEqual(pg.path_matrix(dummies=False).iloc[0, 0], 7)
            np.testing.assert_array_equal(pg._matriz_R_np(dummies=False)[0], M)

    def test_critical_path_igual_que_por_fuerza_bruta(self):
        for modo in ("0", "force"):
            for seed in range(15):
                with self.subTest(modo=modo, seed=seed), con(modo):
                    pg = proyecto(8 + seed, seed)
                    rng = np.random.default_rng(seed)
                    dur = {a: int(rng.integers(1, 9)) for a in pg.actual_activities}
                    rutas = pg.paths(dummies=False)
                    largo = {k: sum(dur[a] for a in r) for k, r in rutas.items()}
                    tau = max(largo.values())
                    esperado = {k: sorted(rutas[k]) for k, v in largo.items() if v == tau}
                    obtenido = pg.critical_path(dur)
                    self.assertEqual({k: sorted(v) for k, v in obtenido.items()}, esperado)

    def test_monte_carlo_sin_rust_usa_la_matriz_numpy(self):
        dist = None
        for seed in range(5):
            pg = proyecto(12, seed)
            rng = np.random.default_rng(seed)
            dist = {a: ("triangular", max(1, d - 1), d, d + 2)
                    for a, d in ((a, int(rng.integers(2, 9))) for a in pg.actual_activities)}
            with con("0"):
                with mock.patch.object(pmule.ProjectGraph, "path_matrix", side_effect=AssertionError("no debia construirse")):
                    r0 = pg.monte_carlo(dist, n_samples=300, seed=seed)
            with con("force"):
                r1 = pg.monte_carlo(dist, n_samples=300, seed=seed)
            with self.subTest(seed=seed):
                np.testing.assert_allclose(r0.tau_samples, r1.tau_samples, rtol=1e-9)
                pd.testing.assert_series_equal(r0.sensitivity_mean.sort_index(), r1.sensitivity_mean.sort_index(),
                                               rtol=1e-6, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
