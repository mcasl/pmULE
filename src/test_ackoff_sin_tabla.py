"""`ackoff(tabla=False)` omite la tabla con estilo pero devuelve los mismos cortes, duraciones y periodos que
`ackoff(tabla=True)`, con los motores `0` y `force`, y con `report=True` sigue funcionando."""
import io
import os
import random
import sys
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import pmule
from pmule import PredecessorTable
from test_rust_acelerador import con, tabla_aleatoria


def datos(tabla, seed):
    rng = random.Random(seed)
    acts = list(tabla)
    d = pd.Series({a: float(rng.randint(2, 9)) for a in acts})
    mind = pd.Series({a: float(max(1, int(d[a]) - rng.randint(0, 3))) for a in acts})
    coste = pd.Series({a: float(rng.randint(1, 5)) for a in acts})
    return d, mind, coste


class AckoffSinTabla(unittest.TestCase):
    def comparar(self, modo, n, seed, reduccion):
        tabla = tabla_aleatoria(n, seed)
        d, mind, coste = datos(tabla, seed)
        with con(modo):
            pg = PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project()
            t1, b1, d1, p1 = pg.ackoff(d, mind, coste, reduction=reduccion)
            t0, b0, d0, p0 = pg.ackoff(d, mind, coste, reduction=reduccion, tabla=False)
        self.assertIsNotNone(t1)
        self.assertEqual(b1, b0)
        pd.testing.assert_series_equal(d1, d0)
        pd.testing.assert_series_equal(p1, p0)
        return t0

    def test_mismos_resultados_en_los_motores(self):
        for modo in ("0", "force"):
            for seed in range(12):
                for n, red in ((8, 4), (15, 8), (25, 6)):
                    with self.subTest(modo=modo, seed=seed, n=n):
                        t0 = self.comparar(modo, n, seed, red)
                        if modo == "force" and getattr(pmule, "_rs", None) is not None:
                            self.assertIsNone(t0)  # con Rust y sin report no se construye la tabla

    def test_sin_rust_la_tabla_se_construye_igualmente(self):
        tabla = tabla_aleatoria(10, 3)
        d, mind, coste = datos(tabla, 3)
        with con("0"):
            pg = PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project()
            t, _, _, _ = pg.ackoff(d, mind, coste, reduction=3, tabla=False)
        self.assertIsNotNone(t)

    def test_report_con_tabla_false(self):
        tabla = tabla_aleatoria(10, 4)
        d, mind, coste = datos(tabla, 4)
        with con("force"):
            pg = PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project()
            with redirect_stdout(io.StringIO()) as s1:
                _, b1, _, _ = pg.ackoff(d, mind, coste, reduction=3, report=True)
            with redirect_stdout(io.StringIO()) as s0:
                _, b0, _, _ = pg.ackoff(d, mind, coste, reduction=3, report=True, tabla=False)
        self.assertEqual(b1, b0)
        self.assertEqual(s1.getvalue(), s0.getvalue())


if __name__ == "__main__":
    unittest.main()
