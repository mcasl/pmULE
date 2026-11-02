"""Integración de pmule_rs en pmule.py: los dos motores (PMULE_RS=0 / force) dan lo mismo y el modo automático usa Rust
sólo donde el cálculo clásico es costoso. Se omite si la extensión no está instalada."""
import os
import random
import unittest
from unittest import mock

import numpy as np

import pmule
from pmule import PredecessorTable, ProjectGraph, _orden_topologico, _planificar_paralelo

SIN_RUST = pmule._rs is None


def tabla_aleatoria(n, seed, ventana=5, grado=3):
    rng = random.Random(seed)
    nombres = [f"T{i:03d}" for i in range(n)]
    tabla = {nombres[0]: set()}
    for j in range(1, n):
        cand = nombres[max(0, j - ventana):j]
        tabla[nombres[j]] = set(rng.sample(cand, rng.randint(0, min(len(cand), grado))))
    return tabla


def escalera_de_rombos(k):
    pred, ant = {"S": set()}, "S"
    for i in range(k):
        a, b, c = f"a{i}", f"b{i}", f"c{i}"
        pred[a], pred[b], pred[c] = {ant}, {ant}, {a, b}
        ant = c
    return pred


def con(modo):
    return mock.patch.dict(os.environ, {"PMULE_RS": modo})


@unittest.skipIf(SIN_RUST, "pmule_rs no esta instalado")
class TestMotorRust(unittest.TestCase):
    def test_motor(self):
        with con("0"):
            self.assertEqual(pmule.motor(), "python")
        with con("auto"):
            self.assertEqual(pmule.motor(), "rust")

    def test_tau_y_sensibilidad_iguales_en_ambos_motores(self):
        for seed in range(12):
            tabla = tabla_aleatoria(14 + 2 * seed, seed)
            pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
            rng = random.Random(seed)
            d = {a: rng.randint(0, 6) for a in tabla}     # incluye duraciones nulas: R' canonica, ambos motores coinciden
            with con("0"):
                tau0, s0 = pg.tau(d), pg.tau_sensitivity(d)
            with con("force"):
                tau1, s1 = pg.tau(d), pg.tau_sensitivity(d)
            self.assertEqual(tau0, tau1)
            self.assertTrue(np.allclose(s0.sort_index().values, s1.sort_index().values), seed)
            self.assertEqual(list(s1.values), sorted(s1.values, reverse=True))

    def test_monte_carlo_igual_en_ambos_motores(self):
        tabla = tabla_aleatoria(22, 4)
        pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
        dist = {a: ("triangular", 1.0, 2.0 + i % 5, 9.0) for i, a in enumerate(sorted(tabla))}
        with con("0"):
            r0 = pg.monte_carlo(dist, n_samples=3000, seed=11)
        with con("force"):
            r1 = pg.monte_carlo(dist, n_samples=3000, seed=11)
        # con duraciones reales R@T y la DP suman en distinto orden: iguales salvo el redondeo del ultimo digito
        self.assertTrue(np.allclose(r0.tau_samples, r1.tau_samples, rtol=1e-12, atol=0))
        self.assertTrue(np.allclose(r0.sensitivity_mean.sort_index().values, r1.sensitivity_mean.sort_index().values, atol=1e-3))

    def test_modo_auto_conserva_python_con_pocas_rutas_y_usa_rust_con_muchas(self):
        pocas = ProjectGraph.from_dict_of_sets(tabla_aleatoria(15, 2), simplify=True)
        muchas = ProjectGraph.from_dict_of_sets(escalera_de_rombos(12), simplify=True)      # 2**12 rutas
        with con("auto"):
            self.assertIsNone(pocas._rs_project())
            self.assertIsNotNone(muchas._rs_project())
            self.assertEqual(muchas.tau({a: 1 for a in escalera_de_rombos(12)}), 1 + 2 * 12)
        with con("0"):
            self.assertIsNone(muchas._rs_project())

    def test_cache_se_invalida_al_cambiar_el_grafo(self):
        pg = ProjectGraph.from_dict_of_sets(tabla_aleatoria(12, 1), simplify=True)
        with con("force"):
            p1 = pg._rs_project()
            self.assertIs(p1, pg._rs_project())
            pg.pert_graph = ProjectGraph.from_dict_of_sets(tabla_aleatoria(13, 1), simplify=True).pert_graph
            self.assertIsNot(p1, pg._rs_project())

    def datos_recursos(self, n, seed):
        tabla = tabla_aleatoria(n, seed, ventana=6, grado=3)
        preds = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).immediate_predecessor
        rng = np.random.default_rng(seed)
        dur = {a: int(rng.integers(0, 6)) for a in tabla}
        dem = {a: rng.integers(0, 4, 2).astype(float) for a in tabla}
        horizonte = sum(dur.values()) + 10
        ancho = horizonte + max(dur.values()) + 1
        return preds, dur, dem, np.array([[4.0] * ancho, [5.0] * ancho]), horizonte

    def test_planificador_igual_en_ambos_motores(self):
        for seed in range(15):
            preds, dur, dem, limite, horizonte = self.datos_recursos(12 + 5 * seed, seed)
            orden = _orden_topologico(preds)
            for ls in (None, pmule._cpm_puro(preds, dur, orden)[1]):
                with con("0"):
                    a = _planificar_paralelo(preds, orden, dur, dem, limite.copy(), horizonte, ["R1", "R2"], ls=ls)
                with con("force"):
                    b = _planificar_paralelo(preds, orden, dur, dem, limite.copy(), horizonte, ["R1", "R2"], ls=ls)
                self.assertEqual(list(a[0].items()), list(b[0].items()))      # mismo orden de insercion
                self.assertEqual(list(a[1].items()), list(b[1].items()))
                self.assertEqual(a[2], b[2])
                self.assertTrue(np.array_equal(a[3], b[3]))

    def test_planificador_infactible_igual_mensaje(self):
        preds, dur, dem, limite, horizonte = self.datos_recursos(20, 3)
        dem[sorted(dem)[0]] = np.array([99.0, 0.0])
        dur[sorted(dur)[0]] = 3
        orden = _orden_topologico(preds)
        msgs = []
        for modo in ("0", "force"):
            with con(modo), self.assertRaises(ValueError) as cm:
                _planificar_paralelo(preds, orden, dur, dem, limite.copy(), 15, ["R1", "R2"])
            msgs.append(str(cm.exception))
        self.assertEqual(msgs[0], msgs[1])


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(SIN_RUST or not hasattr(pmule._rs, "simplify_ops"), "pmule_rs.simplify_ops no esta instalado")
class TestSimplificacionRust(unittest.TestCase):
    """`_simplify_local` con las decisiones en Rust da EXACTAMENTE el mismo grafo (nudos, arcos, nombres y orden)."""

    @staticmethod
    def _crear(tabla, modo):
        with con(modo):
            return PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).create_project()

    def _iguales(self, tabla):
        a, b = self._crear(tabla, "0"), self._crear(tabla, "force")
        ga, gb = a.pert_graph, b.pert_graph
        self.assertEqual(list(ga.nodes), list(gb.nodes))
        self.assertEqual(list(ga.edges(data="activity")), list(gb.edges(data="activity")))

    def test_aleatorios(self):
        for seed in range(150):
            n = 5 + seed % 40
            with self.subTest(seed=seed):
                self._iguales(tabla_aleatoria(n, seed, ventana=3 + seed % 6, grado=1 + seed % 4))

    def test_rombos(self):
        self._iguales(escalera_de_rombos(12))

    def test_grande(self):
        self._iguales(tabla_aleatoria(400, 5, ventana=10, grado=4))


@unittest.skipIf(SIN_RUST or not hasattr(pmule._rs, "fondahl"), "pmule_rs.fondahl no esta instalado")
class TestFondahlRust(unittest.TestCase):
    """`fondahl_construct` en Rust da exactamente las mismas listas de arcos (y el mismo conjunto de nudos) que Python."""

    def test_aleatorios(self):
        for seed in range(200):
            tabla = tabla_aleatoria(4 + seed % 60, seed, ventana=2 + seed % 7, grado=1 + seed % 4)
            inm = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in tabla.items()}, simplify=True).immediate_predecessor
            if seed % 3 == 0:                                   # diccionario sin ordenar
                claves = list(inm); random.Random(seed).shuffle(claves); inm = {k: inm[k] for k in claves}
            with self.subTest(seed=seed):
                with con("0"):
                    py = pmule.fondahl_construct(inm)
                with con("force"):
                    rs = pmule.fondahl_construct(inm)
                self.assertEqual(py[1], rs[1])
                self.assertEqual(py[2], rs[2])
                self.assertEqual(py[0], rs[0])

    def test_rombos(self):
        inm = PredecessorTable.from_dict_of_sets(escalera_de_rombos(10), simplify=True).immediate_predecessor
        with con("0"):
            py = pmule.fondahl_construct(inm)
        with con("force"):
            rs = pmule.fondahl_construct(inm)
        self.assertEqual(py, rs)


@unittest.skipIf(SIN_RUST, "pmule_rs no esta instalado")
class TestAckoffRust(unittest.TestCase):
    """`ackoff` con Rust elige los mismos cortes que el producto cartesiano de Python (empates incluidos) y devuelve
    la misma tabla, duraciones y periodos disponibles."""

    @staticmethod
    def datos(seed, n):
        import pandas as pd
        tabla = tabla_aleatoria(n, seed, ventana=2 + seed % 5, grado=1 + seed % 3)
        pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
        rng = random.Random(seed)
        acts = list(tabla)
        d = pd.Series({a: rng.randint(1, 6) for a in acts}, dtype=float)
        dmin = pd.Series({a: max(0, int(d[a]) - rng.randint(0, 3)) for a in acts}, dtype=float)
        coste = pd.Series({a: (float("inf") if rng.random() < 0.1 else float(rng.randint(1, 4))) for a in acts})
        return pg, d, dmin, coste

    def comparar(self, seed, n, reduccion):
        pg, d, dmin, coste = self.datos(seed, n)
        with con("0"):
            t0, b0, d0, p0 = pg.ackoff(d, dmin, coste, reduction=reduccion)
        with con("force"):
            t1, b1, d1, p1 = pg.ackoff(d, dmin, coste, reduction=reduccion)
        self.assertEqual(b0, b1)
        self.assertTrue(d0.equals(d1))
        self.assertTrue(p0.equals(p1))
        self.assertTrue(t0.data.equals(t1.data))

    def test_aleatorios(self):
        for seed in range(60):
            with self.subTest(seed=seed):
                self.comparar(seed, 6 + seed % 9, 1 + seed % 14)

    def test_costes_iguales_muchos_empates(self):
        import pandas as pd
        for seed in range(15):
            pg, d, dmin, _ = self.datos(100 + seed, 10)
            coste = pd.Series(1.0, index=d.index)
            with con("0"):
                _, b0, d0, _ = pg.ackoff(d, dmin, coste, reduction=10)
            with con("force"):
                _, b1, d1, _ = pg.ackoff(d, dmin, coste, reduction=10)
            self.assertEqual(b0, b1, seed)
            self.assertTrue(d0.equals(d1), seed)

    def test_datos_no_enteros_usan_python(self):
        import pandas as pd
        pg, d, dmin, coste = self.datos(3, 9)
        d = d + 0.5
        with con("force"):
            self.assertIsNone(pg._ackoff_rs(pg.path_matrix(dummies=False), d, d - dmin, coste, pg.actual_activities, 5))

    def test_auto_usa_rust_tambien_con_pocas_rutas(self):
        """Umbral 0 (medido: Rust gana ya con 4 rutas): en modo auto se usa Rust siempre que los datos sean enteros."""
        pg, d, dmin, coste = self.datos(4, 8)
        with con("auto"):
            self.assertIsNotNone(pg._ackoff_rs(pg.path_matrix(dummies=False), d, d - dmin, coste, pg.actual_activities, 5))
        with con("0"):
            self.assertIsNone(pg._ackoff_rs(pg.path_matrix(dummies=False), d, d - dmin, coste, pg.actual_activities, 5))
