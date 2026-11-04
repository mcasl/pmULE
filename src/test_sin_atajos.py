"""Modo opcional ``sin_atajos`` de la simplificación de ficticias (Python y Rust).

Por defecto la simplificación conserva las precedencias pero puede dejar caminos del PERT que saltan una actividad
(filas de R que no son filas de R'). Con ``sin_atajos=True`` sólo se aceptan operaciones que conservan las
predecesoras INMEDIATAS de cada actividad: R coincide con R' (a costa, a veces, de alguna ficticia más)."""
import os
import random
import unittest
from unittest import mock

import networkx as nx

import pmule
from pmule import PredecessorTable, ProjectGraph

# Ejercicio 03 (A–J): por defecto 3 ficticias y 2 rutas atajo (B → F saltando C y D); sin atajos 4 ficticias y 10 rutas.
EJ03 = {"A": set(), "B": set(), "C": {"B"}, "D": {"A"}, "E": {"B", "D"}, "F": {"B", "C", "D"},
        "G": set(), "H": {"G"}, "I": {"E", "F", "H"}, "J": {"E", "F", "H"}}
# A, B sin predecesoras; C tras B; D tras A y C; E tras A y B (test_rutas_canonicas): atajo B → D saltando C.
TABLA_CORTA = {"A": set(), "B": set(), "C": {"B"}, "D": {"A", "C"}, "E": {"A", "B"}}

SIN_RUST = pmule._rs is None
RUST_SIN_ATAJOS = (not SIN_RUST) and pmule._rs_soporta_sin_atajos()


def tabla_aleatoria(n, seed, ventana=5, grado=3):
    rng = random.Random(seed)
    nombres = [f"T{i:03d}" for i in range(n)]
    tabla = {nombres[0]: set()}
    for j in range(1, n):
        cand = nombres[max(0, j - ventana):j]
        tabla[nombres[j]] = set(rng.sample(cand, rng.randint(0, min(len(cand), grado))))
    return tabla


def con(modo):
    return mock.patch.dict(os.environ, {"PMULE_RS": modo})


def crear(tabla, modo="0", **kw):
    with con(modo):
        return ProjectGraph.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, **kw)


def n_ficticias(pg):
    return sum(1 for a in pg.activities if a.startswith("@"))


def filas_atajo(pg):
    """Filas de R del PERT (sin ficticias) que no son cadenas maximales de Roy."""
    canon = {frozenset(r) for r in pg.paths(dummies=False).values()}
    return [r for r in pg.paths(dummies=True).values()
            if frozenset(a for a in r if not a.startswith("@")) not in canon]


class TestSinAtajosPython(unittest.TestCase):
    def test_por_defecto_igual_que_siempre(self):
        for tabla in (EJ03, TABLA_CORTA, tabla_aleatoria(40, 3)):
            a, b = crear(tabla), crear(tabla, sin_atajos=False)
            self.assertEqual(list(a.pert_graph.nodes), list(b.pert_graph.nodes))
            self.assertEqual(list(a.pert_graph.edges(data="activity")), list(b.pert_graph.edges(data="activity")))

    def test_ej03(self):
        defecto, sin = crear(EJ03), crear(EJ03, sin_atajos=True)
        self.assertEqual((n_ficticias(defecto), len(defecto.paths(dummies=True)), len(filas_atajo(defecto))), (3, 12, 2))
        self.assertEqual((n_ficticias(sin), len(sin.paths(dummies=True)), len(filas_atajo(sin))), (4, 10, 0))
        self.assertEqual(sorted(map(sorted, sin.paths(dummies=False).values())),
                         sorted(sorted(a for a in r if not a.startswith("@")) for r in sin.paths(dummies=True).values()))

    def test_tabla_corta(self):
        self.assertTrue(filas_atajo(crear(TABLA_CORTA)))
        self.assertEqual(filas_atajo(crear(TABLA_CORTA, sin_atajos=True)), [])

    def test_aleatorios_sin_filas_atajo_y_misma_semantica(self):
        con_atajo = 0
        for seed in range(120):
            n = 5 + seed % 30
            tabla = tabla_aleatoria(n, seed, ventana=3 + seed % 6, grado=1 + seed % 4)
            with self.subTest(seed=seed):
                defecto, sin = crear(tabla), crear(tabla, sin_atajos=True)
                con_atajo += bool(filas_atajo(defecto))
                self.assertEqual(filas_atajo(sin), [])
                # mismas precedencias que el modo por defecto
                self.assertEqual(sin.distant_predecessor(dummies=False), defecto.distant_predecessor(dummies=False))
                G = sin.pert_graph
                self.assertTrue(nx.is_directed_acyclic_graph(G))
                self.assertEqual(sum(1 for x in G if G.in_degree(x) == 0), 1)
                self.assertEqual(sum(1 for x in G if G.out_degree(x) == 0), 1)
                self.assertEqual(sorted(a for a in sin.activities if not a.startswith("@")), sorted(tabla))
                self.assertGreaterEqual(n_ficticias(sin), 0)
        self.assertGreater(con_atajo, 0, "el generador debería producir algún caso con atajo")

    def test_sin_simplificar_no_hay_atajos(self):
        self.assertEqual(filas_atajo(crear(EJ03, simplify=False)), [])

    def test_predecessor_table_y_from_sm_aceptan_el_parametro(self):
        t = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in EJ03.items()})
        self.assertEqual(n_ficticias(t.create_project(sin_atajos=True)), 4)
        self.assertEqual(n_ficticias(t.create_project()), 3)


@unittest.skipIf(not RUST_SIN_ATAJOS, "la rueda pmule_rs instalada no soporta sin_atajos")
class TestSinAtajosRust(unittest.TestCase):
    """Rust toma las mismas decisiones que Python: mismo grafo (nudos, arcos, nombres y orden)."""

    def _iguales(self, tabla):
        ga = crear(tabla, "0", sin_atajos=True).pert_graph
        gb = crear(tabla, "force", sin_atajos=True).pert_graph
        self.assertEqual(list(ga.nodes), list(gb.nodes))
        self.assertEqual(list(ga.edges(data="activity")), list(gb.edges(data="activity")))

    def test_ej03_y_corta(self):
        self._iguales(EJ03)
        self._iguales(TABLA_CORTA)

    def test_aleatorios(self):
        for seed in range(150):
            n = 5 + seed % 40
            with self.subTest(seed=seed):
                self._iguales(tabla_aleatoria(n, seed, ventana=3 + seed % 6, grado=1 + seed % 4))

    def test_grande(self):
        self._iguales(tabla_aleatoria(400, 5, ventana=10, grado=4))

    def test_por_defecto_no_cambia_con_rust(self):
        for seed in range(40):
            tabla = tabla_aleatoria(5 + seed % 30, seed)
            a, b = crear(tabla, "0").pert_graph, crear(tabla, "force", sin_atajos=False).pert_graph
            self.assertEqual(list(a.edges(data="activity")), list(b.edges(data="activity")))

    def test_modo_auto_y_rama_python_de_simplify_local(self):
        # `_simplify_local` (rama que no pasa por _fondahl_en_bloque) también acepta el parámetro con Rust activo
        with con("force"):
            base = crear(EJ03, "force", simplify=False)
            g = pmule._simplify_local(base, sin_atajos=True)
        self.assertEqual(n_ficticias(g), 4)


if __name__ == "__main__":
    unittest.main()
