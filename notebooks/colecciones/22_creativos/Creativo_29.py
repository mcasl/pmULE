# ---
# title: Creativo 29
# subtitle: "diseña la red: 8 actividades, camino crítico de 30, dos rutas críticas y una holgura por encargo"
# coleccion: 22_creativos
# variante: diseno-inverso-red
# nivel: 3
# grafo: pert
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

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
def holgura_libre(proyecto, prelaciones, duraciones):
    """Holgura libre de cada actividad: mín ES de los sucesores − EF (fin de proyecto si no hay sucesores)."""
    cal = proyecto.calendar(duraciones)
    pred = prelaciones.immediate_predecessor
    fin = float(cal['fin_mas_temprano'].max())
    hl = {}
    for a in cal.index:
        sucesores = [s for s, ps in pred.items() if a in ps]
        tope = min((float(cal.loc[s, 'inicio_mas_temprano']) for s in sucesores), default=fin)
        hl[a] = int(tope - float(cal.loc[a, 'fin_mas_temprano']))
    return pd.Series(hl)


def verifica(tabla, objetivo_duracion=30, criticos_exigidos=2, actividad='F', th_exigida=5, hl_exigida=0):
    """Comprobación objetiva de los requisitos del encargo sobre una tabla candidata."""
    prel = PredecessorTable.from_dataframe_of_strings(tabla, activity='activity', predecessor='predecessor')
    p = prel.create_project()
    cal = p.calendar(tabla['duration'])
    hl = holgura_libre(p, prel, tabla['duration'])
    dur = int(p.duration(tabla['duration']))
    n_criticas = len(p.critical_path(tabla['duration']))
    checks = pd.Series({
        '8 actividades': len(tabla) == 8,
        f'duración = {objetivo_duracion}': dur == objetivo_duracion,
        f'exactamente {criticos_exigidos} caminos críticos': n_criticas == criticos_exigidos,
        f'H_total({actividad}) = {th_exigida}': int(cal.loc[actividad, 'H_total']) == th_exigida,
        f'H_libre({actividad}) = {hl_exigida}': int(hl[actividad]) == hl_exigida,
        'alguna actividad con H_libre > 0': bool((hl > 0).any()),
    })
    return p, cal, hl, dur, n_criticas, checks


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
# Este ejercicio invierte el flujo habitual: en vez de analizar una red dada, hay que **construir una red que cumpla un pliego de condiciones**. Diseñe un proyecto (tabla de prelaciones con duraciones) que cumpla **todas** estas condiciones a la vez:
#
# 1. Exactamente **8 actividades** (A–H), sin prelaciones redundantes.
# 2. Duración del proyecto: **exactamente 30 días**.
# 3. **Exactamente dos** caminos críticos.
# 4. La actividad **F** debe tener **holgura total 5** y **holgura libre 0**.
# 5. Alguna actividad debe tener **holgura libre estrictamente positiva**.
#
# Entregue la tabla y la comprobación de cada condición. (Hay muchas soluciones válidas: se puntúa que la suya cumpla el pliego y que sepa demostrarlo.)

# %%
pregunta_1 = "1. Antes de diseñar: ¿qué estructura obliga cada condición? Razone qué hace falta para tener dos caminos críticos exactos, y qué significa estructuralmente «holgura total 5 con holgura libre 0».  "
pregunta_2 = "2. Proponga una tabla que cumpla el pliego y verifíquela condición a condición (calendario, caminos críticos, holguras total y libre).  "
pregunta_3 = "3. Demuestre que la solución no es única: proponga una segunda red, estructuralmente distinta, que también cumpla.  "
pregunta_4 = "4. ¿Cómo corregiría este ejercicio de forma objetiva? Escriba la lista de comprobaciones automáticas y señale los dos errores más probables del diseñador novato.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %% [markdown]
# **Respuesta:**
#
# - **Dos caminos críticos exactos** exigen dos rutas cuya suma de duraciones empate en 30 **y** que ninguna tercera ruta llegue a 30: hay que diseñar el empate y, a la vez, mantener todo lo demás estrictamente por debajo. El error típico es lograr el empate y que una tercera ruta empate también sin querer.
# - **H_total(F) = 5 con H_libre(F) = 0** es la condición fina: F puede retrasarse 5 días sin mover el proyecto (su cadena termina 5 días antes que el camino crítico), pero **no puede retrasarse nada sin molestar a su sucesor inmediato** (que empieza exactamente cuando F acaba). Estructuralmente: F necesita un **sucesor pegado** (sin hueco), y debe ser el *último eslabón holgado antes del final de su cadena quien acumule el hueco*: la holgura total de la cadena existe, pero «vive» aguas abajo de F. Es exactamente la diferencia entre holgura total (de la cadena) y libre (propia) que el pliego obliga a dominar.
# - La condición 5 exige que ese hueco aguas abajo exista de verdad en algún punto (una actividad cuyo sucesor no la espera pegada).

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "Solución propuesta"
#| label: tbl-solucion1
solucion_1 = pd.DataFrame([
#  activity, predecessor, duration
    ('A'     , '---'      , 10),
    ('B'     , '---'      , 10),
    ('C'     , 'A'        , 20),
    ('D'     , 'B'        , 20),
    ('E'     , 'B'        , 5 ),
    ('F'     , 'A'        , 5 ),
    ('G'     , 'F'        , 10),
    ('H'     , 'E'        , 5 ),
], columns=['activity', 'predecessor', 'duration']).set_index('activity')
display(solucion_1)

p1, cal1, hl1, dur1, ncrit1, checks1 = verifica(solucion_1)

# %%
#| fig-cap: "Grafo PERT de la solución, con tiempos y camino crítico"
#| label: fig-pert1
p1.display_pert_pasos(solucion_1['duration'])

# %%
#| tbl-cap: "Calendario con holguras total y libre"
#| label: tbl-verificacion1
tabla_v = cal1.copy()
tabla_v['H_libre'] = hl1
display(tabla_v)

# %%
#| tbl-cap: "El pliego, condición a condición"
#| label: tbl-checks1
display(checks1.map({True: '✓', False: '✗'}).to_frame('¿cumple?'))

# %%
Markdown(f'''**Respuesta:** la red dura **{dur1} días** con **{ncrit1} caminos críticos** (A–C y B–D, empatados a 30). La cadena de F (A–F–G) termina en el día 25: F tiene H_total = {int(cal1.loc['F', 'H_total'])}, pero como **G empieza exactamente cuando F acaba** (día 15), su H_libre = {int(hl1['F'])}: toda la holgura de esa cadena la acumula G (H_libre de G = {int(hl1['G'])} &gt; 0, que de paso cumple la condición 5, junto con H, cuya cadena B–E–H acaba el día 20). Todas las casillas del pliego en ✓.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
#| tbl-cap: "Segunda solución, estructuralmente distinta (los dos caminos críticos comparten actividades)"
#| label: tbl-solucion2
solucion_2 = pd.DataFrame([
#  activity, predecessor, duration
    ('A'     , '---'      , 8 ),
    ('B'     , 'A'        , 12),
    ('C'     , 'A'        , 12),
    ('D'     , 'B,C'      , 10),
    ('E'     , 'A'        , 9 ),
    ('F'     , 'E'        , 5 ),
    ('G'     , 'F'        , 3 ),
    ('H'     , 'E'        , 4 ),
], columns=['activity', 'predecessor', 'duration']).set_index('activity')
display(solucion_2)

p2, cal2, hl2, dur2, ncrit2, checks2 = verifica(solucion_2)

# %%
#| tbl-cap: "Verificación de la segunda solución"
#| label: tbl-checks2
tabla_v2 = cal2.copy(); tabla_v2['H_libre'] = hl2
display(tabla_v2)
display(checks2.map({True: '✓', False: '✗'}).to_frame('¿cumple?'))

# %%
Markdown(f'''**Respuesta:** esta segunda red también dura {dur2} con {ncrit2} caminos críticos — pero aquí los dos caminos **comparten tramo** (A y D son comunes: A–B–D y A–C–D), mientras que en la primera eran disjuntos. La cadena de F es ahora A–E–F–G (8 + 9 + 5 + 3 = 25): H_total(F) = {int(cal2.loc['F', 'H_total'])}, H_libre(F) = {int(hl2['F'])} (G la espera pegada) y el hueco lo acumulan G y H al final de sus cadenas. Dos topologías distintas, el mismo pliego: el enunciado no tiene *la* solución, tiene un **espacio de soluciones**, y saber moverse por él es la prueba de que las holguras se entienden de verdad.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta — corrección objetiva:** el ejercicio se corrige ejecutando sobre la tabla entregada exactamente las comprobaciones de la función `verifica` de esta resolución:
#
# 1. `len(tabla) == 8`;
# 2. `duration(tabla) == 30`;
# 3. `len(critical_path(tabla)) == 2` (ni uno, ni tres);
# 4. `H_total(F) == 5` y `H_libre(F) == 0`;
# 5. `(H_libre > 0).any()`;
# 6. y sin prelaciones redundantes (ninguna prelación directa que ya esté implicada por otras — la depuración de la colección de prelaciones).
#
# Cada condición es un booleano: la nota no depende del corrector, aunque cada alumno entregue una red diferente — así se evalúa **diseño** con la objetividad de un cálculo. Los dos errores más probables del novato: (a) el **tercer camino crítico accidental** (empata una ruta que no vigilaba: la condición 3 falla por exceso), y (b) confundir las holguras y entregar una F con H_total 5 **y** H_libre 5 (una F cuyo sucesor no la espera pegada — holgura libre donde el pliego exigía cero): es la manera más limpia de descubrir quién cree que holgura total y libre son sinónimos.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Una actividad con holgura total 5 y holgura libre 0…', ['puede retrasarse 5 sin mover el proyecto, pero cualquier retraso desplaza a su sucesor inmediato', 'no puede retrasarse en absoluto', 'puede retrasarse 5 sin molestar a nadie', 'es crítica'],
     'La holgura de su cadena vive aguas abajo: la total es de la cadena, la libre es propia.'),
    ('Para que una red tenga exactamente dos caminos críticos hay que…', ['diseñar el empate a la duración objetivo y mantener toda otra ruta estrictamente por debajo', 'duplicar la actividad más larga', 'que las dos rutas no compartan actividades', 'igualar todas las holguras a cero'],
     'El error típico es el tercer empate accidental.'),
    ('Un problema de diseño con muchas soluciones válidas puede corregirse objetivamente si…', ['las condiciones del pliego son comprobables automáticamente sobre cualquier entrega', 'se da una solución oficial única', 'se puntúa la semejanza con la solución del profesor', 'no puede: el diseño es subjetivo'],
     'Cada condición es un booleano ejecutable: diseño evaluado con la objetividad de un cálculo.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_29.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 29 — diseña la red'))
muestra_test(preguntas_test)
