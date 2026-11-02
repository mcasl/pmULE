"""Benchmark de pmule_rs frente a pmule.py. Uso: PMULE_RS_PATH=<carpeta> .venv/bin/python rust/tests/bench_core.py"""
import os, sys, time, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); sys.path.insert(0, os.environ.get("PMULE_RS_PATH", "/tmp/pmule_rs_wheel"))
import numpy as np, pmule, pmule_rs
from pmule import PredecessorTable, ProjectGraph, _make_sampler, _cpm_puro, _orden_topologico, _planificar_paralelo
def tab(n, seed, ventana=12, grado=5):
    rng = random.Random(seed); nom = [f"T{i:05d}" for i in range(n)]; t = {nom[0]: set()}
    for j in range(1, n):
        cand = nom[max(0, j - ventana):j]; t[nom[j]] = set(rng.sample(cand, rng.randint(0, min(len(cand), grado + 2))))
    return t
def tm(f, *a, rep=1, **k):
    t0 = time.perf_counter()
    for _ in range(rep): r = f(*a, **k)
    return (time.perf_counter() - t0) / rep, r
print("== construccion (tabla -> inmediatas/distantes)")
for n in (3000, 5000, 20000):
    T = tab(n, 17)
    dr, P = tm(pmule_rs.Project, T)
    line = f"n={n:6d} rust {dr*1e3:8.1f} ms  (aristas reducidas {P.n_edges})"
    if n <= 5000:
        dp, _ = tm(PredecessorTable.from_dict_of_sets, {k: set(v) for k, v in T.items()}, simplify=True); line += f" | python PredecessorTable {dp*1e3:8.1f} ms  x{dp/dr:.0f}"
    print(line, flush=True)
print("== CPM una instancia, n=3000")
T = tab(3000, 17); P = pmule_rs.Project(T); nom = P.names()
d = {a: random.Random(1).randint(1, 20) for a in nom}; dd = np.array([d[a] for a in nom], dtype=np.int64)
preds = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in T.items()}, simplify=True).immediate_predecessor; orden = _orden_topologico(preds)
dp, _ = tm(_cpm_puro, preds, d, orden, rep=3); dr, _ = tm(P.cpm_int, dd, rep=200)
print(f"python _cpm_puro {dp*1e3:.1f} ms | rust cpm_int {dr*1e3:.3f} ms  x{dp/dr:.0f}", flush=True)
print("== Monte Carlo sensibilidad por lotes, n=3000, 20000 replicas")
M = np.random.default_rng(1).integers(1, 20, (3000, 20000)).astype(float)
dr, s = tm(P.batch_sensitivity, M); print(f"rust batch_sensitivity {dr:.2f} s ({dr/20000*1e6:.1f} us/replica)", flush=True)
print("== Monte Carlo extremo a extremo vs pmule.monte_carlo (R), grafo con pocas rutas")
for seed in range(40):
    Tn = tab(26, seed, ventana=4, grado=2); Pn = pmule_rs.Project(Tn)
    if Pn.route_counts()[2] <= 400: break
print("rutas:", Pn.route_counts()[2], flush=True)
pg = ProjectGraph.from_dict_of_sets(Tn, simplify=True); acts = list(pg.path_matrix(dummies=False).columns)
dist = {a: ("triangular", 1.0, 3.0 + i % 4, 9.0) for i, a in enumerate(acts)}
N = 100000
dp, res = tm(pg.monte_carlo, dist, n_samples=N, seed=7)
def rust_mc():
    rng = np.random.default_rng(7); nn = Pn.names(); ix = {a: i for i, a in enumerate(nn)}
    Tm = np.zeros((len(nn), N))
    for a in acts: Tm[ix[a]] = _make_sampler(rng, dist[a])(N)
    return Pn.batch_sensitivity(Tm)
dr, out = tm(rust_mc)
ix = {a: i for i, a in enumerate(Pn.names())}
sm = res.sensitivity_mean
print(f"python monte_carlo {dp:.2f} s | rust {dr:.2f} s  x{dp/dr:.1f} | tau iguales: {np.array_equal(res.tau_samples, out['tau'])} | "
      f"sens max|dif|: {max(abs(sm[a]-out['sensitivity_mean'][ix[a]]) for a in acts):.2e}", flush=True)
print("== planificacion con recursos, n=100")
Tr = tab(100, 5, 8, 3); Pr = pmule_rs.Project(Tr); nn = Pr.names()
rng = np.random.default_rng(2); dur = {a: int(rng.integers(1, 8)) for a in nn}; dem = {a: rng.integers(0, 4, 2).astype(float) for a in nn}
pr = PredecessorTable.from_dict_of_sets({k: set(v) for k, v in Tr.items()}, simplify=True).immediate_predecessor
hz = sum(dur.values()) + 10; anc = hz + 8; lim = np.array([[5.0] * anc, [6.0] * anc])
dp, ref = tm(_planificar_paralelo, pr, _orden_topologico(pr), dur, dem, lim.copy(), hz, ["R1", "R2"], rep=3)
da = np.array([dur[a] for a in nn], dtype=np.int64); dm = np.array([dem[a] for a in nn])
dr, r = tm(Pr.sgs_parallel, da, dm, lim, hz, rep=50)
print(f"python {dp*1e3:.1f} ms | rust {dr*1e3:.3f} ms  x{dp/dr:.0f} | igual: {list(r['fin']) == [ref[1][a] for a in nn]}", flush=True)
D = np.random.default_rng(3).integers(1, 8, (len(nn), 2000)).astype(np.int64)
dr, _ = tm(Pr.sgs_batch, D, dm, lim, int(D.sum(axis=0).max()) + 10); print(f"sgs_batch 2000 replicas: {dr:.2f} s ({dr/2000*1e6:.0f} us/replica)", flush=True)
