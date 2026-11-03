"""El constructor de Fondahl en Python no tiene tope de nudos (antes: StopIteration por encima de 10 000)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pmule
from pmule import PredecessorTable
from test_rust_acelerador import SIN_RUST, con, tabla_aleatoria


class TestFondahlGrande(unittest.TestCase):

    def test_mas_de_10000_nudos_sin_rust(self):
        tabla = tabla_aleatoria(12000, 1, ventana=6, grado=3)
        with con("0"):
            g = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).create_project(simplify=False)
        self.assertGreater(g.pert_graph.number_of_nodes(), 10_000)

    @unittest.skipIf(SIN_RUST, "pmule_rs no esta instalado")
    def test_mismo_numero_de_nudos_con_rust(self):
        tabla = tabla_aleatoria(12000, 1, ventana=6, grado=3)
        with con("0"):
            a = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).create_project(simplify=False)
        with con("force"):
            b = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).create_project(simplify=False)
        self.assertEqual(list(a.pert_graph.nodes), list(b.pert_graph.nodes))


if __name__ == "__main__":
    unittest.main()
