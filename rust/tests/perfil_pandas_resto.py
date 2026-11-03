"""Tiempo de lo que queda con pandas en el cálculo interno: tau/tau_sensitivity (sin Rust: PMULE_RS=0),
svd_approximation_error, path_matrix_SVD y create_project para n grandes.
Uso (desde src/):  PMULE_RS=0|force python ../rust/tests/perfil_pandas_resto.py n [crear]
  n      : actividades del grafo aleatorio (como perfil_operaciones.py)
  crear  : si se pasa, sólo mide create_project con ese n (sin construir R)"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import numpy as np
from pmule import PredecessorTable
from test_rust_acelerador import tabla_aleatoria

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
solo_crear = len(sys.argv) > 2
tabla = tabla_aleatoria(n, 1, ventana=6, grado=3)
rng = np.random.default_rng(0)
dur = {a: int(rng.integers(1, 9)) for a in tabla}

def t(nombre, f, rep=1):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        try:
            f()
        except Exception as e:
            print(f"{nombre:34s} ERROR {type(e).__name__}: {str(e)[:70]}", flush=True)
            return
        ts.append(time.perf_counter() - t0)
    print(f"{nombre:34s} min {min(ts):8.3f} s  mediana {sorted(ts)[len(ts)//2]:8.3f} s", flush=True)

print(f"PMULE_RS={os.environ.get('PMULE_RS', '(defecto)')}  n = {n}")
t("create_project", lambda: PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project(), rep=3)
if solo_crear:
    sys.exit()
pg = PredecessorTable.from_dict_of_sets(tabla, simplify=True).create_project()
print(f"rutas = {pg.path_matrix(dummies=False).shape[0]}")
t("tau", lambda: pg.tau(dur), rep=3)
t("tau_sensitivity", lambda: pg.tau_sensitivity(dur), rep=3)
t("svd_approximation_error", lambda: pg.svd_approximation_error(dur))
t("path_matrix_SVD(uv)", lambda: pg.path_matrix_SVD(dummies=False, compute_uv=True))
t("path_matrix_SVD(sin uv)", lambda: pg.path_matrix_SVD(dummies=False, compute_uv=False))
