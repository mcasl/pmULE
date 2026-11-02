# ---
# title: Creativo 22
# subtitle: "¿cuánto pagarías por saberlo? El valor de la información de un estudio geotécnico, con la red delante"
# coleccion: 22_creativos
# variante: valor-informacion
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
# Proyecto de **construcción de un depósito elevado**. El plan (duraciones en semanas):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                  , predecessor, duration
    ('A'     , 'Replanteo y accesos'       , '---'      , 2       ),
    ('C'     , 'Cimentación'               , 'A'        , 4       ),
    ('D'     , 'Fuste, depósito y pruebas' , 'C'        , 6       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# El plazo contractual es la **semana 14**, con penalización de **4 k€/semana**. El problema es el terreno: hay una probabilidad del **50 %** de encontrar rellenos antrópicos bajo la cimentación. Antes de empezar hay que elegir **una** de dos estrategias constructivas:
#
# - **E1 — cimentación directa:** la de la tabla (C = 4 semanas). Pero si el terreno sale malo, hay que recalcular y recimentar sobre la marcha: C pasa a **8 semanas** y cuesta **14 k€** extra.
# - **E2 — cimentación profunda preventiva:** micropilotes desde el principio: C = **5 semanas** pase lo que pase, con un sobrecoste fijo de **12 k€**.
#
# Un **estudio geotécnico** previo (sondeos) revelaría el terreno con certeza **antes** de elegir estrategia, sin consumir plazo. Presupuesto del laboratorio: **6 k€**.

# %%
pregunta_1 = "1. Calcule, con la red, el fin y la penalización de cada combinación (estrategia × terreno). Resuma las cuatro casillas en una tabla de costes totales (sobrecostes + penalización).  "
pregunta_2 = "2. Sin estudio: calcule el coste esperado de E1 y de E2 y decida. ¿Qué estrategia elige y cuánto espera pagar?  "
pregunta_3 = "3. Con estudio: construya el árbol (primero se conoce el terreno, luego se elige), calcule el coste esperado con información y el **valor de la información** (VOI). ¿Se paga el estudio de 6 k€? ¿Cuál es el precio máximo razonable?  "
pregunta_4 = "4. ¿En qué condiciones un estudio perfecto vale exactamente cero? Compruébelo recalculando el VOI en este escenario alternativo: el cliente renegocia el plazo a la semana 16 y recimentar sobre la marcha cuesta solo 10 k€. Enuncie la regla general.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
plazo, pen = 14, 4
p_malo = 0.5
extra_E1_malo, dur_C_E1_malo = 14, 8
extra_E2, dur_C_E2 = 12, 5
coste_estudio = 6
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()

def resultado(dur_C, sobrecoste):
    d = datos_proyecto['duration'].copy(); d['C'] = dur_C
    fin = int(proyecto.duration(d))
    return fin, sobrecoste + pen * max(0, fin - plazo)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Gantt del plan con E1 y terreno bueno"
#| label: fig-gantt
_g, _dibujo = proyecto.gantt(datos_proyecto, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
#| tbl-cap: "Las cuatro casillas: fin y coste total de cada combinación"
#| label: tbl-casillas
fin_11, c_11 = resultado(4, 0)                      # E1, bueno
fin_1m, c_1m = resultado(dur_C_E1_malo, extra_E1_malo)   # E1, malo
fin_21, c_21 = resultado(dur_C_E2, extra_E2)        # E2, bueno
fin_2m, c_2m = resultado(dur_C_E2, extra_E2)        # E2, malo
casillas = pd.DataFrame({
    'terreno bueno (p = 0,5)': [f'fin {fin_11}, coste {c_11} k€', f'fin {fin_21}, coste {c_21} k€'],
    'terreno malo (p = 0,5)': [f'fin {fin_1m}, coste {c_1m} k€', f'fin {fin_2m}, coste {c_2m} k€'],
}, index=['E1 — directa', 'E2 — profunda preventiva'])
display(casillas)

# %%
Markdown(f'''**Respuesta:** con E1 y terreno bueno el proyecto acaba en la semana {fin_11} (coste 0); con E1 y terreno malo, en la {fin_1m}: {fin_1m - plazo} semanas de penalización ({pen * (fin_1m - plazo)} k€) más los {extra_E1_malo} de recimentar = **{c_1m} k€**. E2 cuesta {extra_E2} k€ y termina en la semana {fin_21} pase lo que pase (sin penalización). La red hace su parte: C es crítica, así que cada semana suya va entera a la fecha final.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
E_E1 = (1 - p_malo) * c_11 + p_malo * c_1m
E_E2 = (1 - p_malo) * c_21 + p_malo * c_2m
mejor_sin = 'E1' if E_E1 < E_E2 else 'E2'
coste_sin_info = min(E_E1, E_E2)
Markdown(f'''- E[coste de E1] = {1 - p_malo}·{c_11} + {p_malo}·{c_1m} = **{E_E1:.1f} k€**;
- E[coste de E2] = {extra_E2} k€ fijos (= {E_E2:.1f}).

**Respuesta:** sin información se elige **{mejor_sin}**, con coste esperado **{coste_sin_info:.1f} k€**. (Nótese lo ajustado: la apuesta barata y la prudencia cara casi empatan — el caso ideal para preguntarse si conviene saber más antes de elegir.)''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
mejor_bueno = min(c_11, c_21)
mejor_malo = min(c_1m, c_2m)
coste_con_info = (1 - p_malo) * mejor_bueno + p_malo * mejor_malo
VOI = coste_sin_info - coste_con_info

#| tbl-cap: "El árbol con información: primero el terreno, luego la estrategia"
#| label: tbl-arbol
arbol = pd.DataFrame([
    ('terreno bueno', 1 - p_malo, f'E1 ({c_11}) frente a E2 ({c_21})', 'E1' if c_11 <= c_21 else 'E2', mejor_bueno),
    ('terreno malo', p_malo, f'E1 ({c_1m}) frente a E2 ({c_2m})', 'E1' if c_1m <= c_2m else 'E2', mejor_malo),
], columns=['rama', 'probabilidad', 'elección disponible', 'se elige', 'coste (k€)']).set_index('rama')
display(arbol)

# %%
Markdown(f'''Coste esperado **con** información = {1 - p_malo}·{mejor_bueno} + {p_malo}·{mejor_malo} = **{coste_con_info:.1f} k€**. El valor de la información perfecta es la diferencia:

VOI = {coste_sin_info:.1f} − {coste_con_info:.1f} = **{VOI:.1f} k€**

**Respuesta:** el estudio de {coste_estudio} k€ **{'sí' if coste_estudio < VOI else 'no'} se paga**: cuesta {coste_estudio} y vale {VOI:.1f}. El precio máximo razonable por los sondeos es exactamente el VOI, **{VOI:.1f} k€**. Obsérvese qué compra la información: no cambia el terreno, cambia la **estrategia en la rama mala** (permite elegir E2 solo cuando hace falta y ahorrarse los {extra_E2} k€ cuando no). «Saber siempre es bueno» es falso en sentido económico: saber vale lo que vale poder decidir distinto.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
plazo_b, extra_E1_malo_b = 16, 10
c_11b = 0 + pen * max(0, fin_11 - plazo_b)
d_tmp = datos_proyecto['duration'].copy(); d_tmp['C'] = dur_C_E1_malo
c_1mb = extra_E1_malo_b + pen * max(0, int(proyecto.duration(d_tmp)) - plazo_b)
c_2b = extra_E2 + pen * max(0, fin_21 - plazo_b)
E_E1_b = (1 - p_malo) * c_11b + p_malo * c_1mb
coste_sin_b = min(E_E1_b, c_2b)
coste_con_b = (1 - p_malo) * min(c_11b, c_2b) + p_malo * min(c_1mb, c_2b)
VOI_b = coste_sin_b - coste_con_b
Markdown(f'''En el escenario alternativo (plazo 16, recimentar a {extra_E1_malo_b} k€): E1 cuesta {c_11b} con terreno bueno y {c_1mb} con terreno malo (el fin en la semana {int(proyecto.duration(d_tmp))} ya no penaliza), y E2 sigue costando {c_2b}. **E1 es óptima en las dos ramas**: sin información se elige E1 ({E_E1_b:.1f} k€ esperados) y con información… también se elige E1 en ambas. Coste con información {coste_con_b:.1f} y **VOI = {VOI_b:.1f} k€**.

**Respuesta:** la información perfecta vale cero cuando **una estrategia es óptima en todas las ramas** (dominancia): si harías lo mismo supieras lo que supieras, saber no cambia nada y no vale nada. Regla general: VOI = E[coste eligiendo antes] − E[coste eligiendo después de saber], que es **cero si la decisión no puede cambiar** y positivo solo en la medida en que alguna rama cambiaría la elección. Antes de pagar por reducir incertidumbre —sondeos, prototipos, estudios de mercado—, la pregunta no es «¿me dirá algo?» sino «¿me hará hacer algo distinto?».''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El valor de la información perfecta (VOI) es…', ['la diferencia entre el coste esperado decidiendo tras conocer y el de decidir sin conocer', 'el coste del estudio que la produce', 'la reducción de la varianza del resultado', 'el coste del peor escenario evitado'],
     'Se compara el óptimo rama a rama contra el óptimo a ciegas.'),
    ('Un estudio perfecto vale exactamente cero cuando…', ['la misma estrategia es óptima en todas las ramas (dominancia)', 'las probabilidades son 50/50', 'el estudio no consume plazo', 'las dos estrategias cuestan lo mismo en media'],
     'Si la decisión no puede cambiar, saber no vale nada.'),
    ('La información sobre un riesgo compra, en términos de decisión…', ['la posibilidad de aplicar a cada escenario su mejor respuesta', 'la eliminación del riesgo', 'una menor probabilidad del escenario malo', 'plazo adicional'],
     'No cambia el mundo: cambia lo que haces en cada mundo.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_22.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 22 — cuánto pagarías por saberlo'))
muestra_test(preguntas_test)
