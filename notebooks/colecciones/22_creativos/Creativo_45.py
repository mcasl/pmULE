# ---
# title: Creativo 45
# subtitle: "calidad: pagar antes o pagar después — y dónde colocar la inspección para que el tiempo no cueste"
# coleccion: 22_creativos
# variante: coste-calidad-holguras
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
def criticas_txt(proyecto, duraciones):
    cal = proyecto.calendar(duraciones)
    return ' / '.join('–'.join(ordena_ruta(list(r), cal)) for r in proyecto.critical_path(duraciones).values())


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
# Proyecto de **estructura metálica de un puente grúa** (duraciones en semanas). La penalización por retraso sobre la duración de la red es de **6 k€/semana**:

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                     , predecessor, duration
    ('A'     , 'Ingeniería y acopios'         , '---'      , 3       ),
    ('C'     , 'Fabricación de vigas carril'  , 'A'        , 8       ),
    ('B'     , 'Obra civil de pilares'        , 'A'        , 4       ),
    ('D'     , 'Placas de anclaje y recrecidos', 'B'       , 3       ),
    ('E'     , 'Montaje de la estructura'     , 'C,D'      , 4       ),
    ('F'     , 'Carga de prueba y entrega'    , 'E'        , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# El historial del taller dice que, **sin inspección específica de soldaduras**, hay un **25 %** de probabilidad de que en el montaje (E) aparezcan defectos en las vigas que obliguen a un retrabajo: **30 k€** de coste directo y **+3 semanas en E**. El departamento de calidad ofrece una **inspección con ensayos no destructivos (I)**: dura **1 semana**, cuesta **5 k€** y deja la probabilidad de retrabajo en el **5 %**. Hay dos maneras de encajarla:
#
# - **En serie:** I entre la fabricación y el montaje (tras C, antes de E).
# - **Aprovechando la holgura:** las vigas salen del taller por lotes; la inspección puede hacerse **durante la última semana de C sobre los primeros lotes** (I en paralelo con el final de C, sin alargar la cadena), a cambio de inspeccionar con menos margen: deja la probabilidad en el **8 %**, no en el 5 %.

# %%
pregunta_1 = "1. Calcule la red sin inspección: duración, camino crítico, holguras. ¿Cuál es el coste esperado del no-hacer-nada (coste del retrabajo + penalización, con su probabilidad)?  "
pregunta_2 = "2. Opción en serie: recalcule la red con I entre C y E y evalúe el coste total esperado (inspección + su efecto en plazo + retrabajo residual).  "
pregunta_3 = "3. Opción en paralelo: evalúela igual. Construya la tabla de decisión de las tres alternativas y elija.  "
pregunta_4 = "4. ¿Cambiaría la decisión si la cadena de C tuviera 2 semanas de holgura (por ejemplo, con D de 5 semanas)? Recalcule la opción en serie en ese escenario y formule la regla: ¿qué decide dónde «cabe gratis» la calidad?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
pen = 6.0
p0, coste_retrabajo, delta_E = 0.25, 30.0, 3
coste_I, p_serie, p_paralelo = 5.0, 0.05, 0.08
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
dur_base = int(proyecto.duration(datos_proyecto['duration']))

def coste_esperado(dur_plan, p_retrabajo, coste_fijo=0.0):
    '''Coste esperado = fijo + penalización por el plan (si excede la base) + p·(retrabajo + penalización de sus 2 semanas).'''
    pen_plan = pen * max(0, dur_plan - dur_base)
    pen_retrabajo = pen * delta_E          # las 2 semanas de retrabajo caen en E, crítica
    return coste_fijo + pen_plan + p_retrabajo * (coste_retrabajo + pen_retrabajo)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT sin inspección"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras"
#| label: tbl-calendario
display(proyecto.calendar(datos_proyecto['duration']))

# %%
c_nada = coste_esperado(dur_base, p0)
Markdown(f'''**Respuesta:** {dur_base} semanas por **{criticas_txt(proyecto, datos_proyecto['duration'])}**; la cadena B–D lleva {int(proyecto.calendar(datos_proyecto['duration']).loc['B', 'H_total'])} semana de holgura. Sin inspección, con probabilidad {p0:.0%} el retrabajo cuesta {coste_retrabajo:.0f} k€ y añade {delta_E} semanas a E (crítica): coste esperado = {p0:.2f}·({coste_retrabajo:.0f} + {delta_E}·{pen:.0f}) = **{c_nada:.2f} k€**. Este es el «coste del fallo» contra el que compite la prevención.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
datos_serie = datos_enunciado.copy()
datos_serie.loc['I'] = ['Inspección END de las vigas', 'C', 1]
datos_serie.loc['E', 'predecessor'] = 'I,D'
datos_serie = datos_serie.loc[['A', 'C', 'I', 'B', 'D', 'E', 'F']]
p_serie_proj = PredecessorTable.from_dataframe_of_strings(datos_serie, activity='activity', predecessor='predecessor').create_project()
dur_serie = int(p_serie_proj.duration(datos_serie['duration']))
c_serie = coste_esperado(dur_serie, p_serie, coste_I)

# %%
#| fig-cap: "Gantt con la inspección en serie"
#| label: fig-ganttSerie
_g, _dibujo = p_serie_proj.gantt(datos_serie, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''**Respuesta:** con I en serie el proyecto pasa a **{dur_serie} semanas** ({dur_serie - dur_base:+d}): la inspección cae en pleno camino crítico y su semana se paga a {pen:.0f} k€. Coste total esperado = {coste_I:.0f} (inspección) + {pen * (dur_serie - dur_base):.0f} (su semana) + {p_serie:.2f}·({coste_retrabajo:.0f} + {delta_E * pen:.0f}) = **{c_serie:.2f} k€**.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
c_paralelo = coste_esperado(dur_base, p_paralelo, coste_I)

#| tbl-cap: "Tabla de decisión"
#| label: tbl-decision
decision = pd.DataFrame([
    ('sin inspección', dur_base, 0.0, f'{p0:.0%}', round(c_nada, 2)),
    ('inspección en serie (p → 5 %)', dur_serie, coste_I, f'{p_serie:.0%}', round(c_serie, 2)),
    ('inspección en paralelo con el final de C (p → 8 %)', dur_base, coste_I, f'{p_paralelo:.0%}', round(c_paralelo, 2)),
], columns=['alternativa', 'duración del plan', 'coste de inspección (k€)', 'prob. de retrabajo', 'coste total esperado (k€)']).set_index('alternativa')
display(decision)

# %%
mejor = decision['coste total esperado (k€)'].idxmin()
Markdown(f'''**Respuesta:** gana **{mejor}** ({decision['coste total esperado (k€)'].min():.2f} k€). La inspección en paralelo es *técnicamente peor* (deja un 8 % en vez de un 5 %) y aun así *económicamente mejor*, porque no consume camino crítico: su semana es gratis. La calidad tiene dos precios —el de hacerla y el de **cuándo** hacerla— y el segundo lo pone la red, no el laboratorio. {'De hecho, la inspección en serie ni siquiera bate al no-hacer-nada: su semana de camino crítico se come todo lo que la mejor eficacia ahorraba.' if c_serie > c_nada else ''}''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
datos_b = datos_serie.copy()
datos_b.loc['D', 'duration'] = 5
p_b = PredecessorTable.from_dataframe_of_strings(datos_b, activity='activity', predecessor='predecessor').create_project()
datos_b0 = datos_enunciado.copy(); datos_b0.loc['D', 'duration'] = 5
p_b0 = PredecessorTable.from_dataframe_of_strings(datos_b0, activity='activity', predecessor='predecessor').create_project()
dur_b0 = int(p_b0.duration(datos_b0['duration']))
dur_b_serie = int(p_b.duration(datos_b['duration']))
c_serie_b = coste_I + pen * max(0, dur_b_serie - dur_b0) + p_serie * (coste_retrabajo + delta_E * pen)
c_paralelo_b = coste_I + p_paralelo * (coste_retrabajo + delta_E * pen)
Markdown(f'''Con D de 5 semanas, la red base dura {dur_b0} y la cadena A–C (la de las vigas) pasa a tener **holgura**: insertar I en serie deja el proyecto en {dur_b_serie} semanas ({'sin coste de plazo' if dur_b_serie == dur_b0 else f'+{dur_b_serie - dur_b0}'}). La serie costaría entonces {c_serie_b:.2f} k€ y la paralela {c_paralelo_b:.2f}: **ganaría la serie**, que ahora inspecciona mejor (5 %) y también gratis.

**Respuesta:** la decisión se invierte, y la regla queda a la vista: la calidad «cabe gratis» donde hay **holgura**, y la holgura la reparte la red, no el plan de calidad. De ahí la práctica correcta: los puntos de inspección se colocan mirando el cronograma — buscando las cadenas con holgura aguas abajo del trabajo a verificar — y cuando no hay holgura donde hace falta, crearla (adelantar lotes, inspecciones solapadas) es parte del diseño del plan de calidad. Prevención contra fallo es la primera cuenta; **dónde** prevenir es la segunda, y es de redes.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El coste total de una inspección incluye…', ['su coste directo más el efecto en el plazo según dónde caiga en la red', 'solo su coste directo', 'su coste directo menos el retrabajo evitado', 'una semana de camino crítico siempre'],
     'La misma inspección es gratis en una cadena holgada y carísima en la crítica.'),
    ('Una inspección técnicamente peor puede ser económicamente mejor cuando…', ['no consume camino crítico y la diferencia de eficacia vale menos que las semanas ahorradas', 'su coste directo es menor', 'el retrabajo es barato', 'la probabilidad inicial es baja'],
     'Dos precios: hacerla y cuándo hacerla; el segundo lo pone la red.'),
    ('La prevención compite económicamente contra…', ['el coste esperado del fallo: probabilidad × (retrabajo + su efecto en plazo)', 'el presupuesto de calidad', 'la penalización contractual', 'el coste de la inspección en serie'],
     'Pagar antes contra pagar después, con la probabilidad delante.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_45.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 45 — calidad: pagar antes o pagar después'))
muestra_test(preguntas_test)
