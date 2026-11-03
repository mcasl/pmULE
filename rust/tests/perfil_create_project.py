"""Perfil de create_project (Rust por defecto): dónde se va el tiempo con n = 3 000."""
import cProfile, os, pstats, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from pmule import PredecessorTable
from test_rust_acelerador import tabla_aleatoria

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
T = PredecessorTable.from_dict_of_sets(tabla_aleatoria(n, 1, ventana=8, grado=3), simplify=True)
T.create_project()   # calentamiento
t = time.perf_counter(); T.create_project(); print(f"create_project n={n}: {time.perf_counter() - t:.3f} s")
pr = cProfile.Profile(); pr.enable(); T.create_project(); pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(14)
