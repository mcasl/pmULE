# ---
# title: Creativo 39
# subtitle: "la sala de aprobaciones: la cola invisible — por qué se espera aunque la capacidad 'sobre'"
# coleccion: 22_creativos
# variante: colas-cuello-botella
# nivel: 3
# grafo: none
# lang: es
# documentclass: scrreprt
# papersize: A4
# classoption: []
# execute:
#     echo: False
#     enabled: true
#     freeze: false
# toc: true
# format:
#     html:
#         theme: cosmo
#         embed-resources: true
#         fig-responsive: true
# warning: false
# message: false
# jupyter: python3
# ---

# %%
import os, sys
import warnings
warnings.filterwarnings('ignore')
from IPython.display import display, Markdown, Math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)

_aqui = os.path.abspath('.')
while _aqui != os.path.dirname(_aqui) and not os.path.isfile(os.path.join(_aqui, 'src', 'pmule.py')):
    _aqui = os.path.dirname(_aqui)
sys.path.append(os.path.join(_aqui, 'src'))
from pmule import (PredecessorTable, ProjectGraph, EarnedValue,
                   pinta_tikz, tanto_por_uno, muestra_test,
                   plural, lista_y, ordena_ruta, limpia_tabla)


# %%
def pct(x, dec=1):
    """Un tanto por uno como porcentaje legible: 0.073 → «7,3 %»."""
    return f'{x * 100:.{dec}f} %'.replace('.', ',')


def a_gift(preguntas_test, titulo, semilla=1):
    r = np.random.default_rng(semilla)
    lineas = [f'$CATEGORY: {titulo}', '']
    for i, (q, ops, fb) in enumerate(preguntas_test, 1):
        correcta = ops[0]
        todas = [ops[j] for j in r.permutation(len(ops))]
        cuerpo = ' '.join((f'={v}' if v == correcta else f'~{v}') for v in todas)
        lineas.append(f'::{titulo} P{i}::{q} {{{cuerpo} ####{fb}}}')
        lineas.append('')
    return '\n'.join(lineas)

# %%
# %%capture
# %mkdir -p ~/temp
# %cd ~/temp


# %% [markdown]
# # Enunciado

# %% [markdown]
# En su programa de proyectos industriales, **todos los documentos técnicos** (planos, especificaciones, procedimientos) pasan por la **oficina de supervisión del cliente**, que los revisa de uno en uno. Los datos, medidos durante meses:
#
# - Llegan de media **2 documentos por semana** (λ), de forma irregular (llegadas tipo Poisson: los proyectos no se coordinan entre sí).
# - La supervisora revisa de media **2,2 documentos por semana** (μ), también con tiempos variables (unos planos llevan una hora, otros dos días: aproximación exponencial).
#
# Cada documento pendiente bloquea trabajos aguas abajo: se estima que cada semana de espera de un documento cuesta de media **1,2 k€** entre los proyectos del programa. El jefe de la oficina técnica no entiende las quejas: «revisamos 2,2 y llegan 2: **sobra capacidad**».

# %%
pregunta_1 = "1. Calcule la utilización de la supervisora. Con el modelo M/M/1, ¿cuántos documentos hay de media en el sistema (L) y cuánto espera de media un documento antes de ser revisado (Wq)? ¿Quién tiene razón, el jefe o las quejas?  "
pregunta_2 = "2. Dibuje la espera media Wq en función de la utilización ρ y explique la forma de la curva. ¿Qué pasa si las llegadas suben solo un 5 % (λ = 2,1)?  "
pregunta_3 = "3. Se puede contratar una segunda revisora idéntica (sistema M/M/2) por 45 k€/año. Con unos 100 documentos al año, ¿compensa? Calcule la espera con dos servidoras y compare costes anuales.  "
pregunta_4 = "4. Antes de contratar: ¿qué conseguiría reducir la *variabilidad* en lugar de aumentar la capacidad (lotes programados, citas, documentos homogéneos)? Use el caso límite determinista y extraiga la lección sobre dónde viven los retrasos de los proyectos.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
lam, mu_srv = 2.0, 2.2
coste_espera_sem = 1.2
docs_anno = 100
coste_revisora = 45.0

def mm1(lam, mu):
    rho = lam / mu
    L = rho / (1 - rho)
    Wq = rho / (mu - lam)
    return rho, L, Wq

def mm2_wq(lam, mu):
    '''Espera media en cola de un M/M/2 (Erlang C con c = 2).'''
    rho = lam / (2 * mu)
    a = lam / mu
    p0 = 1 / (1 + a + a ** 2 / (2 * (1 - rho)))
    C = (a ** 2 / (2 * (1 - rho))) * p0          # probabilidad de esperar
    return C / (2 * mu - lam)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
rho, L, Wq = mm1(lam, mu_srv)
Markdown(f'''- Utilización: ρ = λ/μ = {lam}/{mu_srv} = **{rho:.3f}** (la supervisora está ocupada el {pct(rho)} del tiempo).
- Documentos en el sistema: L = ρ/(1 − ρ) = {rho:.3f}/{1 - rho:.3f} = **{L:.1f} documentos** de media.
- Espera media antes de la revisión: Wq = ρ/(μ − λ) = {rho:.3f}/{mu_srv - lam:.1f} = **{Wq:.1f} semanas**.

**Respuesta:** los dos dicen verdad y solo uno tiene razón. Es cierto que la capacidad media supera a la demanda media ({mu_srv} &gt; {lam}) — por eso la cola no crece sin límite —, pero con llegadas y revisiones **variables**, trabajar al {pct(rho)} de ocupación produce **{Wq:.1f} semanas de espera media por documento**: las rachas de llegadas coinciden con revisiones lentas y la cola se forma, y con tan poco margen ({mu_srv - lam:.1f} doc/semana) tarda muchísimo en vaciarse. La espera cuesta ≈ {Wq * coste_espera_sem:.1f} k€ por documento: las quejas tienen razón.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| fig-cap: "La espera media crece sin límite al acercarse la utilización a 1"
#| label: fig-hockey
rhos = np.linspace(0.3, 0.98, 100)
wqs = [mm1(r * mu_srv, mu_srv)[2] for r in rhos]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(rhos, wqs)
ax.axvline(rho, color='red', linestyle='--', label=f'hoy: ρ = {rho:.2f}, Wq = {Wq:.1f} sem')
ax.set_xlabel('utilización ρ'); ax.set_ylabel('espera media Wq (semanas)'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
rho_b, L_b, Wq_b = mm1(2.1, mu_srv)
Markdown(f'''**Respuesta:** la curva es un palo de hockey: plana hasta ρ ≈ 0,7 y vertical después, porque Wq ∝ 1/(μ − λ) y el denominador se agota. Con λ = 2,1 (un 5 % más de documentos), ρ = {rho_b:.3f} y la espera salta de {Wq:.1f} a **{Wq_b:.1f} semanas** — un 5 % más de carga, un {pct(Wq_b / Wq - 1)} más de espera. En la zona alta de la curva, el sistema no degrada con elegancia: **explota**. Por eso planificar recursos compartidos «al 95 % de ocupación, que es lo eficiente» es fabricar colas.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
Wq_2 = mm2_wq(lam, mu_srv)
coste_hoy = docs_anno * Wq * coste_espera_sem
coste_con2 = docs_anno * Wq_2 * coste_espera_sem + coste_revisora

#| tbl-cap: "Una revisora frente a dos"
#| label: tbl-decision
display(pd.DataFrame([
    ('una revisora (M/M/1)', round(Wq, 2), round(coste_hoy, 1), '—'),
    ('dos revisoras (M/M/2)', round(Wq_2, 2), round(docs_anno * Wq_2 * coste_espera_sem, 1), f'{coste_revisora:.0f} de salario'),
], columns=['sistema', 'Wq (semanas)', 'coste de esperas al año (k€)', 'coste añadido (k€)']).set_index('sistema'))

# %%
Markdown(f'''**Respuesta:** con dos revisoras la espera cae de {Wq:.1f} a **{Wq_2:.2f} semanas** (no a la mitad: ¡a casi nada! — dos servidores no son el doble de uno, son un sistema con colchón) y el coste anual pasa de {coste_hoy:.0f} k€ de esperas a {docs_anno * Wq_2 * coste_espera_sem:.0f} + {coste_revisora:.0f} = **{coste_con2:.0f} k€**: {'se ahorra ' + f'{coste_hoy - coste_con2:.0f} k€ al año: compensa de sobra' if coste_con2 < coste_hoy else 'no compensa'}. La paradoja de presentarlo al comité: se propone contratar a una persona que estará **ociosa la mitad del tiempo**, y es la decisión correcta — su ocio es exactamente lo que compra la ausencia de cola.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
Markdown(f'''**Respuesta:** en el caso límite determinista (un documento llega *exactamente* cada {1 / lam:.1f} semanas y la revisión dura *exactamente* {1 / mu_srv:.2f}), la cola es **cero** con la misma λ y la misma μ: toda la espera del apartado 1 la fabrica la **variabilidad**, no la falta de capacidad. De ahí las palancas baratas antes de contratar: citas y calendario de entregas (alisa las llegadas), lotes homogéneos y listas de comprobación (alisa los tiempos de revisión), y prioridad a los documentos que bloquean caminos críticos (no reduce Wq medio, pero pone las esperas donde no duelen). La fórmula de aproximación general lo dice en una línea: espera ≈ (variabilidad) × (utilización amplificada) × (tiempo de servicio) — se puede atacar cualquiera de los tres factores, y solo uno exige contratar.

Lección final para dirección de proyectos: los cronogramas modelan las **actividades**, pero buena parte del plazo real de un programa vive **entre** ellas, en las colas de los recursos compartidos (aprobaciones, laboratorios, grúas, comités). Un recurso compartido muy utilizado y variable es un generador de retrasos que ningún Gantt enseña — hasta que se le pone un λ y un μ delante, que es lo que este ejercicio ha hecho.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Un recurso con capacidad media mayor que la demanda media (μ > λ) …', ['puede acumular esperas largas si llegadas y servicios son variables y ρ es alta', 'no genera colas: sobra capacidad', 'genera colas solo si λ > μ', 'genera colas constantes e iguales al cociente λ/μ'],
     'La cola la fabrica la variabilidad amplificada por la utilización, no el déficit medio.'),
    ('Cerca de la saturación (ρ → 1), un pequeño aumento de la carga…', ['dispara la espera de forma no lineal: el sistema explota en vez de degradar', 'aumenta la espera proporcionalmente', 'no afecta si μ > λ', 'reduce la variabilidad'],
     'Wq ∝ 1/(μ − λ): el denominador se agota.'),
    ('Que el segundo servidor de un recurso compartido vaya a estar ocioso parte del tiempo…', ['es justamente lo que compra la ausencia de cola: el ocio del servidor es el colchón del sistema', 'demuestra que no hace falta', 'obliga a repartir la carga al 50 %', 'solo se justifica si ρ > 1'],
     'Eficiencia del recurso y fluidez del sistema son objetivos enfrentados.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_39.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 39 — la sala de aprobaciones'))
muestra_test(preguntas_test)
