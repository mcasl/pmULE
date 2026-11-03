"""Tiempo de las operaciones públicas más usadas con el motor por defecto (Rust) para decidir qué portar después.
Uso: python perfil_operaciones.py [n]   (grafo aleatorio de n actividades)"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np, pandas as pd
from pmule import PredecessorTable
from test_rust_acelerador import tabla_aleatoria

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
tabla = tabla_aleatoria(n, 1, ventana=6, grado=3)
rng = np.random.default_rng(0)
acts = list(tabla)
dur = {a: int(rng.integers(1, 9)) for a in acts}
pg = PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project()
data = pd.DataFrame({"duration": dur, "R": {a: int(rng.integers(0, 3)) for a in acts}})
dist = {a: ("triangular", max(1, d - 1), d, d + 2) for a, d in dur.items()}
mind = {a: max(1, d - 2) for a, d in dur.items()}
coste = {a: float(rng.integers(1, 5)) for a in acts}

def t(nombre, f):
    t0 = time.perf_counter()
    try:
        f(); print(f"{nombre:34s} {time.perf_counter() - t0:8.3f} s", flush=True)
    except Exception as e:
        print(f"{nombre:34s} ERROR {type(e).__name__}: {str(e)[:60]}", flush=True)

print(f"n = {n}, rutas = {pg.path_matrix(dummies=False).shape[0]}")
t("create_project (tabla -> grafo)", lambda: PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project())
t("distant_predecessor(dummies=False)", lambda: pg.distant_predecessor(dummies=False))
t("roy_dag", pg.roy_dag)
t("critical_path", lambda: pg.critical_path(dur))
t("calculate_pert", lambda: pg.calculate_pert(dur))
t("tau_sensitivity", lambda: pg.tau_sensitivity(dur))
t("monte_carlo (2000)", lambda: pg.monte_carlo(dist, n_samples=2000, seed=0) if hasattr(pg, "monte_carlo") else None)
t("svd_implicit(k=5)", lambda: pg.svd_implicit(k=5))
t("soft_criticality", lambda: pg.soft_criticality({a: float(d) for a, d in dur.items()}, 1.0))
t("asignar_multi (1 recurso)", lambda: pg.copy().asignar_multi(data.copy(), "duration", ["R"], [3], report=False, tikz=False, dibujar=False))
t("ackoff (reduccion=10)", lambda: pg.ackoff(pd.Series(dur, dtype=float), pd.Series(mind, dtype=float), pd.Series(coste), reduction=10))
t("crashing_van (reduccion_max=8)", lambda: pg.crashing_van(data, "duration", mind, coste, {a: 10.0 for a in acts}, 100.0, 12, 0.1, reduccion_max=8))
t("monte_carlo_crashing", lambda: pg.monte_carlo_crashing(dist, data, "duration", mind, coste, plazo=40, reduccion_max=4, n_samples=2000, seed=0))
t("crashing_recursos (reduccion=4)", lambda: pg.copy().crashing_recursos(data, "duration", ["R"], [3], mind, coste, reduccion=4))
