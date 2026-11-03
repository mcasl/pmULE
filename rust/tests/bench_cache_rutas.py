"""path_matrix(dummies=False): Python, Rust y caché (segunda llamada)."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from pmule import ProjectGraph
from test_rust_acelerador import con, escalera_de_rombos

for k in (8, 10, 12):
    pg = ProjectGraph.from_dict_of_sets(escalera_de_rombos(k), simplify=True)
    fila = [f"rombos {k:2d} ({2 ** k:5d} rutas)"]
    for modo in ("0", "force"):
        with con(modo):
            g = pg.copy()
            t = time.perf_counter(); g.path_matrix(dummies=False); t1 = time.perf_counter() - t
            t = time.perf_counter(); g.path_matrix(dummies=False); t2 = time.perf_counter() - t
        fila.append(f"modo {modo:5s}: 1ª {t1:7.3f} s, 2ª {t2:7.4f} s")
    print("  ".join(fila))
