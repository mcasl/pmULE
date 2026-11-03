"""Perfil de los cuadernos docentes (Ejercicio_NN): tiempo por cuaderno y funciones de pmule que más pesan.

Uso (desde src/):  PMULE_RS=force ../.venv/bin/python ../rust/tests/perfil_cuadernos.py [salida.txt]
Ejecuta cada cuaderno con nb_runner (sin salidas gráficas) bajo cProfile.
"""
import cProfile, pstats, sys, time, json, collections
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tests_ejercicios import nb_runner

nums = sorted(p.stem.split("_", 1)[1] for p in nb_runner.GOLDEN_DIR.glob("ejercicio_*.json"))
filas, agregado = [], collections.Counter()
llamadas = collections.Counter()
for num in nums:
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    try:
        nb_runner.run_notebook(num, stop_on_error=False)
    except Exception as e:  # noqa
        print("fallo", num, e)
    pr.disable()
    dt = time.perf_counter() - t0
    st = pstats.Stats(pr)
    top = []
    for (fn, ln, name), (cc, nc, tt, ct, _) in st.stats.items():
        if fn.endswith("pmule.py") or fn.endswith("pmule_rs") or "pmule" in fn.split("/")[-1]:
            top.append((ct, tt, nc, name))
            agregado[name] += ct
            llamadas[name] += nc
    top.sort(reverse=True)
    filas.append((dt, num, top[:3]))

filas.sort(reverse=True)
out = ["# Tiempo por cuaderno (s) y 3 funciones de pmule con más tiempo acumulado", ""]
tot = sum(f[0] for f in filas)
out.append(f"total {tot:.1f} s en {len(filas)} cuadernos")
for dt, num, top in filas:
    out.append(f"Ej{num}: {dt:6.2f} s   " + "; ".join(f"{n} {ct:.2f}s" for ct, tt, nc, n in top))
out += ["", "# Funciones de pmule por tiempo acumulado sumado (s) — ojo: incluye anidadas", ""]
for name, ct in agregado.most_common(30):
    out.append(f"{ct:8.2f}  {llamadas[name]:7d} llamadas  {name}")
txt = "\n".join(out)
print(txt)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(txt)
