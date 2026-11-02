"""Desfases en el grafo de Roy con start/finish explícitos: ProjectGraph.tau(lags=), tau_sensitivity(lags=), lag_sensitivity,
edges_roy. El motor Python (enumera las cadenas de R′) y el de Rust (DP) deben coincidir."""
import os
import random
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import pmule
from pmule import PredecessorTable, ProjectGraph

SIN_RUST = pmule._rs is None


def tabla(n, seed, ventana=4, grado=3):
    rng = random.Random(seed)
    nom = [f"T{i:02d}" for i in range(n)]
    t = {nom[0]: set()}
    for j in range(1, n):
        cand = nom[max(0, j - ventana):j]
        t[nom[j]] = set(rng.sample(cand, rng.randint(0, min(len(cand), grado))))
    return t


def proyecto(n, seed):
    return ProjectGraph.from_dict_of_sets(tabla(n, seed), simplify=True)


def con(modo):
    return mock.patch.dict(os.environ, {"PMULE_RS": modo})


def datos(pg, seed, entero):
    rng = np.random.default_rng(seed)
    gen = (lambda: float(rng.integers(0, 4))) if entero else (lambda: float(rng.uniform(0, 3)))
    dur = {a: gen() + 1 for a in pg.actual_activities}
    lags = {e: gen() for e in pg.edges_roy() if rng.random() < 0.6}
    return dur, lags


class TestEdgesRoy(unittest.TestCase):
    def test_ejemplo(self):
        pg = ProjectGraph.from_dict_of_sets({"A": set(), "B": set(), "C": {"A", "B"}, "D": {"C"}, "E": {"A", "C"}}, simplify=True)
        self.assertEqual(pg.edges_roy(), [("start", "A"), ("start", "B"), ("A", "C"), ("B", "C"), ("C", "D"), ("C", "E"),
                                          ("D", "finish"), ("E", "finish")])

    def test_arco_no_inmediato(self):
        pg = ProjectGraph.from_dict_of_sets({"A": set(), "B": {"A"}, "C": {"B"}}, simplify=True)
        with self.assertRaises(ValueError):
            pg.tau({"A": 1, "B": 1, "C": 1}, lags={("A", "C"): 5})        # A→C es transitiva
        with self.assertRaises(ValueError):
            pg.tau({"A": 1, "B": 1, "C": 1}, lags={("B", "finish"): 5})   # B tiene sucesora


class TestLagsPython(unittest.TestCase):
    def test_a_mano(self):
        # A→C, B→C; τ = max(A+ℓ(A,C), B+ℓ(B,C)) + C, con disponibilidad de B = 2 y entrega tras C = 1
        pg = ProjectGraph.from_dict_of_sets({"A": set(), "B": set(), "C": {"A", "B"}}, simplify=True)
        d = {"A": 3, "B": 1, "C": 2}
        with con("0"):
            self.assertEqual(pg.tau(d), 5)
            self.assertEqual(pg.tau(d, lags={("start", "B"): 2, ("C", "finish"): 1}), 6)    # A: 3+2+1 = 6; B: 2+1+2+1 = 6
            self.assertEqual(pg.tau(d, lags={("start", "B"): 3}), 6)                        # B: 3+1+2 = 6 > A: 5
            s = pg.tau_sensitivity(d, lags={("start", "B"): 2, ("C", "finish"): 1})
            self.assertEqual(dict(s), {"C": 1.0, "A": 0.5, "B": 0.5})
            ls = pg.lag_sensitivity(d, lags={("start", "B"): 2, ("C", "finish"): 1})
            self.assertEqual(ls[("C", "finish")], 1.0)
            self.assertEqual(ls[("start", "B")], 0.5)
            self.assertEqual(ls[("start", "A")], 0.5)

    def test_sin_desfases_igual_que_siempre(self):
        pg = proyecto(15, 3)
        d, _ = datos(pg, 3, True)
        with con("0"):
            self.assertEqual(pg.tau(d, lags={}), pg.tau(d))
            self.assertEqual(pg.tau(d, lags={e: 0.0 for e in pg.edges_roy()}), pg.tau(d))
            a = pg.tau_sensitivity(d, lags={e: 0.0 for e in pg.edges_roy()}).sort_index()
            b = pg.tau_sensitivity(d).sort_index()
            np.testing.assert_allclose(a.values, b.values, atol=1e-12)


@unittest.skipIf(SIN_RUST or not hasattr(pmule._rs.Project, "cpm_lags"), "pmule_rs.cpm_lags no esta instalado")
class TestLagsRust(unittest.TestCase):
    def test_motores_coinciden(self):
        for seed in range(60):
            pg = proyecto(6 + seed % 10, seed)
            d, lags = datos(pg, seed, seed % 2 == 0)
            with self.subTest(seed=seed):
                with con("0"):
                    t0 = pg.tau(d, lags); n0 = pg.tau_sensitivity(d, lags).sort_index(); l0 = pg.lag_sensitivity(d, lags).sort_index()
                with con("force"):
                    t1 = pg.tau(d, lags); n1 = pg.tau_sensitivity(d, lags).sort_index(); l1 = pg.lag_sensitivity(d, lags).sort_index()
                self.assertAlmostEqual(t0, t1, places=9)
                np.testing.assert_allclose(n0.values, n1.values, atol=1e-12)
                self.assertEqual(list(l0.index), list(l1.index))
                np.testing.assert_allclose(l0.values, l1.values, atol=1e-12)
