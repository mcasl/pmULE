"""Tiempo de `_ruta_crashing` incremental frente a recomenzar en cada r (sin recursos)."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from test_ruta_crashing import datos, ruta_antigua

for n, seed in ((30, 3), (60, 5), (120, 7)):
    pg, data, mind, coste = datos(seed, n, False)
    t = time.perf_counter(); a = ruta_antigua(pg, data, "duration", mind, coste, 20); t_old = time.perf_counter() - t
    t = time.perf_counter(); b = pg._ruta_crashing(data, "duration", mind, coste, 20); t_new = time.perf_counter() - t
    print(f"n={n:4d} pasos={len(b) - 1:2d}  antes {t_old:7.3f} s  ahora {t_new:7.3f} s  x{t_old / max(t_new, 1e-9):.1f}")
