"""Tiempo de create_project (Fondahl + simplificación) con y sin Rust. Uso: PYTHONPATH=/tmp/pmule_rs_wheel .venv/bin/python rust/tests/bench_crear.py"""
import os, sys, time, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pmule import PredecessorTable


def tab(n, seed, ventana=12, grado=5):
    rng = random.Random(seed); nom = [f"T{i:05d}" for i in range(n)]; t = {nom[0]: set()}
    for j in range(1, n):
        cand = nom[max(0, j - ventana):j]; t[nom[j]] = set(rng.sample(cand, rng.randint(0, min(len(cand), grado + 2))))
    return t


for n in (500, 1500, 3000, 5000):
    pt = PredecessorTable.from_dict_of_sets(tab(n, 17), simplify=True)
    fila = [f"n={n:5d}"]
    for modo in ("0", "force"):
        os.environ["PMULE_RS"] = modo
        t0 = time.perf_counter(); pg = pt.create_project(); fila.append(f"PMULE_RS={modo}: {time.perf_counter()-t0:6.2f} s ({len(pg.dummies)} ficticias)")
    print(" | ".join(fila), flush=True)
