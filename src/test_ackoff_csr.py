"""``pmule_rs.ackoff_csr`` (rutas en CSR) frente a ``pmule_rs.ackoff`` (lista de listas) y ``ackoff(tabla=False)`` sin matriz R."""
import os
import random
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import pmule
from pmule import PredecessorTable
from test_ackoff_sin_tabla import datos
from test_rust_acelerador import con, tabla_aleatoria

_rs = getattr(pmule, "_rs", None)


def _rutas_aleatorias(rng, n, r):
    return [sorted(rng.sample(range(n), rng.randint(1, min(n, 6)))) for _ in range(r)]


@unittest.skipIf(_rs is None or not hasattr(_rs, "ackoff_csr"), "pmule_rs sin ackoff_csr")
class TestAckoffCsr(unittest.TestCase):
    def test_igual_que_lista_de_listas(self):
        for semilla in range(40):
            rng = random.Random(semilla)
            n = rng.randint(3, 12)
            rutas = _rutas_aleatorias(rng, n, rng.randint(1, 25))
            dur = [rng.randint(1, 9) for _ in range(n)]
            ava = [rng.randint(0, d) for d in dur]
            cos = [float(rng.randint(1, 7)) if rng.random() > 0.15 else float("inf") for _ in range(n)]
            red = rng.randint(1, 8)
            ptr = np.concatenate([[0], np.cumsum([len(r) for r in rutas])]).astype(np.int64)
            ind = np.array([a for r in rutas for a in r], dtype=np.int64)
            with self.subTest(semilla=semilla):
                self.assertEqual(_rs.ackoff(rutas, dur, ava, cos, red), _rs.ackoff_csr(ptr, ind, dur, ava, cos, red))

    def test_entradas_invalidas(self):
        ptr, ind = np.array([0, 2], dtype=np.int64), np.array([0, 5], dtype=np.int64)
        with self.assertRaises(ValueError):
            _rs.ackoff_csr(ptr, ind, [1, 1], [0, 0], [1.0, 1.0], 1)           # actividad fuera de rango
        with self.assertRaises(ValueError):
            _rs.ackoff_csr(np.array([0, 3], dtype=np.int64), np.array([0, 1], dtype=np.int64), [1, 1], [0, 0], [1.0, 1.0], 1)  # indptr roto


@unittest.skipIf(_rs is None or not hasattr(_rs, "ackoff_csr"), "pmule_rs sin ackoff_csr")
class TestAckoffSinMatrizR(unittest.TestCase):
    def test_sin_tabla_no_construye_path_matrix_y_coincide_con_python(self):
        for seed in range(12):
            for n, red in ((8, 4), (15, 8), (25, 6)):
                tabla = tabla_aleatoria(n, seed)
                d, mind, coste = datos(tabla, seed)
                with con("0"):
                    pg = PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project()
                    _, b0, d0, p0 = pg.ackoff(d, mind, coste, reduction=red, tabla=False)
                with con("force"):
                    pg = PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project()
                    with mock.patch.object(pmule.ProjectGraph, "path_matrix", side_effect=AssertionError("no debia construirse")):
                        t1, b1, d1, p1 = pg.ackoff(d, mind, coste, reduction=red, tabla=False)
                with self.subTest(seed=seed, n=n):
                    self.assertIsNone(t1)
                    self.assertEqual(b0, b1)
                    pd.testing.assert_series_equal(d0, d1)
                    pd.testing.assert_series_equal(p0, p1)


if __name__ == "__main__":
    unittest.main()
