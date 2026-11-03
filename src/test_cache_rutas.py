"""Caché de la matriz de rutas R en ProjectGraph y enumeración con Rust: mismas rutas, mismo orden y mismo dtype que
Python; la caché se invalida al cambiar el grafo y no se contamina si el llamador modifica lo que recibe."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx
import pandas as pd

import pmule
from pmule import ProjectGraph
from test_rust_acelerador import SIN_RUST, con, escalera_de_rombos, tabla_aleatoria


def proyecto(seed, n):
    return ProjectGraph.from_dict_of_sets(tabla_aleatoria(n, seed, ventana=2 + seed % 5, grado=1 + seed % 3), simplify=True)


class TestCacheRutas(unittest.TestCase):

    def test_python_y_rust_dan_la_misma_matriz(self):
        if SIN_RUST:
            self.skipTest("pmule_rs no esta instalado")
        for seed in range(40):
            pg = proyecto(seed, 6 + seed % 25)
            with con("0"):
                p0, m0 = pg.paths(dummies=False), pg.copy().path_matrix(dummies=False)
            with con("force"):
                p1, m1 = pg.copy().paths(dummies=False), pg.copy().path_matrix(dummies=False)
            with self.subTest(seed=seed):
                self.assertEqual(p0, p1)
                pd.testing.assert_frame_equal(m0, m1)

    def test_rombos(self):
        if SIN_RUST:
            self.skipTest("pmule_rs no esta instalado")
        pg = ProjectGraph.from_dict_of_sets(escalera_de_rombos(7), simplify=True)
        with con("0"):
            m0 = pg.copy().path_matrix(dummies=False)
        with con("force"):
            m1 = pg.copy().path_matrix(dummies=False)
        self.assertEqual(m0.shape[0], 2 ** 7)
        pd.testing.assert_frame_equal(m0, m1)

    def test_con_ficticias_igual_que_antes(self):
        pg = proyecto(3, 12)
        R = pg.path_matrix(dummies=True)
        self.assertEqual(list(R.columns), list(pg.activities))
        self.assertTrue(set(R.to_numpy().ravel()) <= {0, 1})
        self.assertEqual(list(R.index), list(pg.paths(dummies=True)))

    def test_la_cache_se_reutiliza(self):
        pg = proyecto(5, 20)
        with con("0"):
            pg.path_matrix(dummies=False)
            llamadas = []
            original = pg._rutas_canonicas_py
            pg._rutas_canonicas_py = lambda: (llamadas.append(1), original())[1]
            pg.path_matrix(dummies=False)
            pg.paths(dummies=False)
        self.assertEqual(llamadas, [])

    def test_no_se_contamina_la_cache(self):
        pg = proyecto(7, 15)
        R = pg.path_matrix(dummies=False)
        R.iloc[:, :] = 5
        P = pg.paths(dummies=False)
        P["Route_1"].append("zzz")
        P.clear()
        R2 = pg.path_matrix(dummies=False)
        self.assertTrue(set(R2.to_numpy().ravel()) <= {0, 1})
        self.assertNotIn("zzz", pg.paths(dummies=False)["Route_1"])

    def test_se_invalida_al_cambiar_el_grafo(self):
        pg = ProjectGraph.from_dict_of_sets({"A": set(), "B": {"A"}, "C": {"A"}, "D": {"B", "C"}}, simplify=True)
        antes = pg.path_matrix(dummies=False)
        self.assertEqual(antes.shape[0], 2)
        # cambia la estructura: D pasa a depender sólo de B
        nuevo = ProjectGraph.from_dict_of_sets({"A": set(), "B": {"A"}, "C": {"A"}, "D": {"B"}}, simplify=True)
        pg.pert_graph = nx.DiGraph(nuevo.pert_graph)
        despues = pg.path_matrix(dummies=False)
        self.assertEqual(despues.shape[0], 2)
        self.assertFalse(antes.equals(despues))
        pd.testing.assert_frame_equal(despues, nuevo.path_matrix(dummies=False))


if __name__ == "__main__":
    unittest.main()
