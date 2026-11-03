"""`create_project` con Rust construye el nx.DiGraph en bloque (sin relabel ni contracted_nodes de networkx): debe ser el mismo
grafo que con networkx —nudos, arcos, actividades, orden de sucesores y de predecesores— y un nx.DiGraph de verdad."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx

import pmule
from pmule import PredecessorTable
from test_rust_acelerador import SIN_RUST, con, escalera_de_rombos, tabla_aleatoria


def crear(tabla, modo, simplify=True):
    with con(modo):
        return PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).create_project(simplify=simplify)


@unittest.skipIf(SIN_RUST or not hasattr(pmule._rs, "simplify_ops"), "pmule_rs.simplify_ops no esta instalado")
class TestGrafoEnBloque(unittest.TestCase):

    def iguales(self, tabla, simplify=True):
        ga, gb = crear(tabla, "0", simplify).pert_graph, crear(tabla, "force", simplify).pert_graph
        self.assertIsInstance(gb, nx.DiGraph)
        self.assertEqual(list(ga.nodes), list(gb.nodes))
        self.assertEqual(list(ga.edges(data="activity")), list(gb.edges(data="activity")))
        self.assertEqual(list(ga.in_edges(data="activity")), list(gb.in_edges(data="activity")))  # orden de predecesores
        for n in ga:
            self.assertEqual(list(ga.successors(n)), list(gb.successors(n)))
            self.assertEqual(list(ga.predecessors(n)), list(gb.predecessors(n)))
        self.assertEqual(ga.number_of_edges(), gb.number_of_edges())
        return gb

    def test_aleatorios_con_y_sin_simplificar(self):
        for seed in range(80):
            tabla = tabla_aleatoria(5 + seed % 35, seed, ventana=3 + seed % 6, grado=1 + seed % 4)
            for simplify in (True, False):
                with self.subTest(seed=seed, simplify=simplify):
                    self.iguales(tabla, simplify)

    def test_rombos_y_grande(self):
        self.iguales(escalera_de_rombos(10))
        self.iguales(tabla_aleatoria(400, 5, ventana=10, grado=4))

    def test_el_grafo_funciona_con_networkx(self):
        g = crear(tabla_aleatoria(60, 3, ventana=5, grado=3), "force").pert_graph
        self.assertTrue(nx.is_directed_acyclic_graph(g))
        h = g.copy()
        self.assertEqual(list(h.edges(data="activity")), list(g.edges(data="activity")))
        orden = list(nx.topological_sort(g))
        self.assertEqual(orden, [str(i) for i in range(1, len(orden) + 1)])  # etiquetas en orden topológico
        h.add_edge("x", "y", activity="z")           # se puede modificar
        h.remove_node(orden[0])
        self.assertEqual(g.number_of_nodes(), len(orden))
        self.assertEqual(sum(1 for _ in g.in_edges(orden[-1])), g.in_degree(orden[-1]))

    def test_las_ficticias_llevan_los_nudos_finales(self):
        g = crear(tabla_aleatoria(80, 9, ventana=4, grado=3), "force").pert_graph
        for s, t, act in g.edges(data="activity"):
            if act.startswith("@"):
                self.assertEqual(act, f"@{s}→{t}")


if __name__ == "__main__":
    unittest.main()
