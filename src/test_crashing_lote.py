"""crashing_recursos con los candidatos de cada paso evaluados en un solo lote en Rust (``sgs_candidates``): mismos
resultados que el motor Python, y el lote coincide con evaluar los candidatos de uno en uno con ``sgs_parallel``."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import pmule
from pmule import ProjectGraph
from test_rust_acelerador import con, tabla_aleatoria


def caso(seed, n, K):
    tabla = tabla_aleatoria(n, seed, ventana=2 + seed % 4, grado=1 + seed % 3)
    pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
    rng = random.Random(seed)
    acts = list(tabla)
    data = pd.DataFrame({"duration": {a: rng.randint(2, 6) for a in acts}})
    labels = [f"R{k}" for k in range(K)]
    for lab in labels:
        data[lab] = {a: rng.randint(0, 2) for a in acts}
    mind = {a: max(1, int(data.loc[a, "duration"]) - rng.randint(0, 2)) for a in acts}
    coste = {a: (float("inf") if rng.random() < 0.1 else float(rng.randint(1, 4))) for a in acts}
    extra = None
    if seed % 2:
        extra = {a: [rng.randint(0, 1) for _ in labels] for a in acts}
    return pg, data, labels, [2 + k for k in range(K)], mind, coste, extra


def ejecutar(seed, n, K):
    pg, data, labels, maximos, mind, coste, extra = caso(seed, n, K)
    kw = dict(demanda_extra=extra) if extra else {}
    cr = pg.crashing_recursos(data, "duration", labels, maximos, mind, coste, **kw)
    return cr


class TestCrashingLote(unittest.TestCase):

    def test_mismos_resultados_que_python(self):
        for seed in range(14):
            for n, K in ((8, 1), (12, 2)):
                with self.subTest(seed=seed, n=n, K=K):
                    with con("0"):
                        a = ejecutar(seed, n, K)
                    with con("force"):
                        b = ejecutar(seed, n, K)
                    pd.testing.assert_frame_equal(a.pasos, b.pasos)
                    pd.testing.assert_series_equal(a.duraciones, b.duraciones)
                    self.assertEqual((a.duracion_inicial, a.duracion_final, a.coste_total, a.motivo_parada),
                                     (b.duracion_inicial, b.duracion_final, b.coste_total, b.motivo_parada))

    @unittest.skipIf(pmule._rs is None or not hasattr(getattr(pmule._rs, "Project", None), "sgs_candidates"),
                     "pmule_rs con sgs_candidates no está instalada")
    def test_lote_igual_que_uno_a_uno(self):
        rng = np.random.default_rng(3)
        for seed in range(10):
            n, K = 10 + seed, 1 + seed % 3
            tabla = tabla_aleatoria(n, seed, ventana=2 + seed % 4, grado=1 + seed % 3)
            nombres = list(tabla)
            P = pmule._rs.Project({a: set(p) for a, p in tabla.items()})
            nom = list(P.names())
            dur0 = rng.integers(2, 7, n).astype(np.int64)
            base = rng.integers(0, 3, (n, K)).astype(float)
            extra = rng.integers(0, 2, (n, K)).astype(float)
            limite = np.full((K, 400), 4.0)
            tope = np.full(K, 5.0 + 1e-9)
            C = 25
            red = np.minimum(rng.integers(0, 3, (C, n)), dur0 - 1).astype(np.int64)
            T, ok = P.sgs_candidates(dur0, red, base, extra, tope, limite, 300)
            for c in range(C):
                dem = base + extra * red[c][:, None]
                if (dem > tope).any():
                    self.assertFalse(ok[c])
                    continue
                try:
                    r = P.sgs_parallel(dur0 - red[c], np.ascontiguousarray(dem), limite, 300, False, None)
                except ValueError:
                    self.assertFalse(ok[c])
                    continue
                self.assertTrue(ok[c])
                self.assertEqual(int(T[c]), int(np.max(r["fin"])), f"seed={seed} c={c}")


if __name__ == "__main__":
    unittest.main()
