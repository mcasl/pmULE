"""Captura la salida de ProjectGraph.gantt en todos los cuadernos (tabla, HTML con estilo y TikZ) para comparar
antes/después de reescribir gantt.  Uso (desde src/):
    PMULE_RS=force python ../rust/tests/captura_gantt.py guarda  /tmp/gantt_base.pkl
    PMULE_RS=force python ../rust/tests/captura_gantt.py compara /tmp/gantt_base.pkl"""
import sys, pickle, functools
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import pmule
from tests_ejercicios import nb_runner

capturas = []
original = pmule.ProjectGraph.gantt
nivel = [0]


@functools.wraps(original)
def envuelto(self, *a, **k):
    nivel[0] += 1
    try:
        res = original(self, *a, **k)
    finally:
        nivel[0] -= 1
    if nivel[0] == 0:
        sty, dibujo = res
        capturas.append((sty.data.copy(), sty.to_html(), dibujo))
    return res


pmule.ProjectGraph.gantt = envuelto
nums = sorted(p.stem.split("_", 1)[1] for p in nb_runner.GOLDEN_DIR.glob("ejercicio_*.json"))
for num in nums:
    nb_runner.run_notebook(num, stop_on_error=False)
    pmule.ProjectGraph.gantt = envuelto   # run_notebook reinstala stubs, no toca gantt; por si acaso

modo, ruta = sys.argv[1], sys.argv[2]
print(f"{len(capturas)} llamadas a gantt capturadas")
if modo == "guarda":
    pickle.dump(capturas, open(ruta, "wb"))
else:
    base = pickle.load(open(ruta, "rb"))
    assert len(base) == len(capturas), (len(base), len(capturas))
    malas = 0
    import re
    quita_uuid = lambda h: re.sub(r"T_[0-9a-f]{5,}", "T_x", h)   # cada Styler lleva un uuid aleatorio
    for i, ((d0, h0, t0), (d1, h1, t1)) in enumerate(zip(base, capturas)):
        h0, h1 = quita_uuid(h0), quita_uuid(h1)
        ok = d0.equals(d1) and list(d0.columns) == list(d1.columns) and list(d0.index) == list(d1.index) \
            and list(d0.dtypes) == list(d1.dtypes) and h0 == h1 and t0 == t1
        if not ok:
            malas += 1
            if malas <= 5:
                print("DIFERENCIA en la llamada", i, "tabla", d0.equals(d1), "dtypes", list(d0.dtypes) == list(d1.dtypes),
                      "html", h0 == h1, "tikz", t0 == t1)
    print("diferencias:", malas)
    sys.exit(1 if malas else 0)
