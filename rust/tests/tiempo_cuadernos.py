"""Tiempo real (sin cProfile) de cada cuaderno y de las funciones de cálculo que más pesaban en el perfil.
Uso (desde src/):  PMULE_RS=force python ../rust/tests/tiempo_cuadernos.py [salida.txt]
Las funciones se envuelven con un cronómetro de pared (sólo la llamada más externa cuenta, sin doble cómputo)."""
import sys, time, collections, inspect, functools
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pmule
from tests_ejercicios import nb_runner

OBJETIVO = ["evaluar_desplazamiento", "evaluar_rango_de_desplazamientos", "desplazar", "asignar", "nivelar",
            "calculate_pert", "gantt", "gantt_cargas", "fotograma", "asignar_pasos_tikz", "nivelar_pasos_tikz",
            "ackoff_pasos_tikz", "plot_tikz_pert", "_disposicion_capas", "_trazado_pert"]
acum, nllam, nivel = collections.Counter(), collections.Counter(), [0]


def envolver(f, nombre):
    @functools.wraps(f)
    def g(*a, **k):
        if nivel[0] > 0:        # llamada anidada dentro de otra medida: no se suma
            return f(*a, **k)
        nivel[0] += 1
        t0 = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            acum[nombre] += time.perf_counter() - t0
            nllam[nombre] += 1
            nivel[0] -= 1
    return g


def instalar():
    for cls in [c for _, c in inspect.getmembers(pmule, inspect.isclass) if c.__module__ == "pmule"]:
        for n in OBJETIVO:
            if n in cls.__dict__ and callable(cls.__dict__[n]):
                setattr(cls, n, envolver(cls.__dict__[n], f"{cls.__name__}.{n}"))
    for n in OBJETIVO:
        f = getattr(pmule, n, None)
        if inspect.isfunction(f):
            setattr(pmule, n, envolver(f, n))


nums = sorted(p.stem.split("_", 1)[1] for p in nb_runner.GOLDEN_DIR.glob("ejercicio_*.json"))
nb_runner.run_notebook(nums[0], stop_on_error=False)   # calienta (imports, stubs)
instalar()
filas = []
for num in nums:
    acum.clear(); nllam.clear()
    t0 = time.perf_counter()
    nb_runner.run_notebook(num, stop_on_error=False)
    dt = time.perf_counter() - t0
    filas.append((dt, num, dict(acum), dict(nllam)))

tot = sum(f[0] for f in filas)
out = [f"total {tot:.1f} s en {len(filas)} cuadernos (sin cProfile)", ""]
glob_t, glob_n = collections.Counter(), collections.Counter()
for dt, num, a, n in sorted(filas, reverse=True):
    for k, v in a.items():
        glob_t[k] += v; glob_n[k] += n[k]
    top = sorted(a.items(), key=lambda x: -x[1])[:3]
    out.append(f"Ej{num}: {dt:6.2f} s   " + "; ".join(f"{k} {v:.2f}s ({n[k]})" for k, v in top))
out += ["", "# Suma por función (s, llamadas), llamada más externa", ""]
for k, v in glob_t.most_common():
    out.append(f"{v:8.2f}  {glob_n[k]:6d}  {k}")
txt = "\n".join(out)
print(txt)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(txt)
