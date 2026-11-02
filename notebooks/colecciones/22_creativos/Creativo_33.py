# ---
# title: Creativo 33
# subtitle: "el drag del camino crítico: la actividad crítica más larga no es la que más estorba"
# coleccion: 22_creativos
# variante: critical-path-drag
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
# Proyecto de **puesta en marcha de una línea de pintura** (duraciones en semanas). Cada semana que el proyecto dure de menos vale **8 k€** (la línea empieza a producir antes):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                   , predecessor, duration
    ('A'     , 'Ingeniería y permisos'      , '---'      , 2       ),
    ('B'     , 'Cabina y túnel de pintura'  , 'A'        , 12      ),
    ('C'     , 'Transportador aéreo'        , 'A'        , 9       ),
    ('D'     , 'Conexionado de la cabina'   , 'B'        , 3       ),
    ('E'     , 'Montaje del transportador'  , 'C'        , 5       ),
    ('F'     , 'Pruebas y primera serie'    , 'D,E'      , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# En el comité, el director mira el camino crítico y sentencia: «la clave del proyecto es B, la cabina: 12 semanas, el 63 % del camino crítico. Todo el esfuerzo de aceleración, a B.» Este ejercicio pone números a esa frase con una métrica poco conocida: el ***drag*** (Devaux), lo que cada actividad crítica **añade** a la duración del proyecto.

# %% [markdown]
# ## Criterio de referencia
#
# La holgura total mide cuánto puede retrasarse una actividad **no crítica** sin mover el proyecto; para las críticas vale cero y no distingue entre ellas. El *drag* es su simétrico: cuánto se **acortaría** el proyecto si la actividad desapareciera (duración cero) — es decir, cuánto estorba. Para una actividad crítica, drag = mín(su duración, la menor holgura total de los caminos paralelos que no pasan por ella). El valor de acelerar una actividad está acotado por su drag, no por su duración.

# %%
pregunta_1 = "1. Calcule la red: duración, camino crítico y holguras. ¿Qué dice (y qué no dice) la tabla de holguras sobre dónde invertir?  "
pregunta_2 = "2. Calcule el drag de cada actividad crítica recalculando la red con su duración a cero. Ordene las críticas por drag y compare con su orden por duración.  "
pregunta_3 = "3. ¿Por qué B, con 12 semanas, tiene el drag que tiene? Explíquelo con la ruta paralela, y verifique la fórmula drag = mín(duración, holgura mínima paralela).  "
pregunta_4 = "4. Convierta el drag en dinero (drag × 8 k€): ¿cuánto vale como máximo acelerar cada actividad? Si acelerar B dos semanas cuesta 10 k€ y acelerar A una semana cuesta 5 k€, ¿qué conviene? Compare la respuesta con la intuición del director.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
valor_semana = 8
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion = int(proyecto.duration(datos_proyecto['duration']))
criticas = sorted(calendario.index[calendario['H_total'] == 0])

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT con el camino crítico"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras"
#| label: tbl-calendario
display(calendario)

# %%
Markdown(f'''**Respuesta:** {duracion} semanas, camino crítico **{criticas_txt(proyecto, datos_proyecto['duration'])}**; C y E llevan {int(calendario.loc['C', 'H_total'])} semana{'s' if int(calendario.loc['C', 'H_total']) != 1 else ''} de holgura. La tabla dice dónde **no** invertir (en lo holgado) pero, dentro de las críticas —todas con holgura cero—, no dice nada: cuatro ceros idénticos para cuatro actividades que, como se verá, estorban cantidades muy distintas.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
def drag(a):
    d = datos_proyecto['duration'].copy()
    d[a] = 0
    return duracion - int(proyecto.duration(d))

#| tbl-cap: "Drag de las actividades críticas"
#| label: tbl-drag
tabla_drag = pd.DataFrame({a: {'duración': int(datos_proyecto.loc[a, 'duration']),
                               'drag (semanas)': drag(a)} for a in criticas}).T
tabla_drag = tabla_drag.sort_values('drag (semanas)', ascending=False)
display(tabla_drag)

# %%
mayor_drag = tabla_drag.index[0]
mas_larga = tabla_drag['duración'].idxmax()
Markdown(f'''**Respuesta:** ordenadas por drag: {'; '.join(f"{a}: {int(tabla_drag.loc[a, 'drag (semanas)'])}" for a in tabla_drag.index)}. La más larga es **{mas_larga}** ({int(tabla_drag.loc[mas_larga, 'duración'])} semanas) pero {'no es la que más estorba' if mayor_drag != mas_larga else 'coincide con la de más drag'}: el orden por drag **no** es el orden por duración. Quitar B entera (12 semanas) solo acortaría el proyecto {drag('B')} semana{'s' if drag('B') != 1 else ''}.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
H_C = int(calendario.loc['C', 'H_total'])
Markdown(f'''En cuanto B se acorta {H_C} semana{'s' if H_C != 1 else ''}, la ruta paralela A–C–E–F (que iba {H_C} por detrás) pasa a ser crítica, y seguir acortando B ya no mueve el proyecto: el drag de B está **acotado por la holgura de su ruta paralela**, no por sus 12 semanas. En cambio A y F no tienen camino paralelo (todo pasa por ellas): su drag es su duración entera — cada una de sus semanas es una semana del proyecto, sin red de seguridad.

**Respuesta:** drag(B) = mín(duración de B, holgura mínima de los caminos que no pasan por B) = mín(12, {H_C}) = **{drag('B')}**, y lo mismo para D (mín(3, {H_C}) = {drag('D')}); drag(A) = {drag('A')} y drag(F) = {drag('F')} (cuellos de botella absolutos). La fórmula se verifica con los recálculos del apartado 2. El drag es, en el fondo, «la holgura de los demás vista desde la actividad»: estorbo hasta donde los otros aguantan.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| tbl-cap: "Valor máximo de acelerar cada actividad crítica"
#| label: tbl-valor
tabla_valor = tabla_drag.copy()
tabla_valor['valor máximo (drag × 8 k€)'] = tabla_valor['drag (semanas)'] * valor_semana
display(tabla_valor)

# %%
d_B2 = datos_proyecto['duration'].copy(); d_B2['B'] -= 2
gana_B2 = duracion - int(proyecto.duration(d_B2))
d_A1 = datos_proyecto['duration'].copy(); d_A1['A'] -= 1
gana_A1 = duracion - int(proyecto.duration(d_A1))
Markdown(f'''- Acelerar **B dos semanas** (10 k€): el proyecto solo gana **{gana_B2} semana{'s' if gana_B2 != 1 else ''}** (la paralela frena la segunda): valor {gana_B2 * valor_semana} k€ − 10 = **{gana_B2 * valor_semana - 10:+g} k€**.
- Acelerar **A una semana** (5 k€): gana **{gana_A1}** entera (drag {drag('A')}): valor {gana_A1 * valor_semana} − 5 = **{gana_A1 * valor_semana - 5:+g} k€**.

**Respuesta:** conviene acelerar **A**, la actividad modesta de 2 semanas por la que pasa todo, y la segunda semana de B es dinero tirado. La intuición del director («el 63 % del camino crítico») confunde **tamaño** con **estorbo**: el drag pone techo al valor de cada aceleración antes de pedir presupuestos, y señala que las joyas del cronograma suelen ser los embudos cortos por los que pasa todo —permisos, pruebas, puestas en marcha—, no las barras largas que llenan el Gantt.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El drag de una actividad crítica es…', ['lo que el proyecto se acortaría si la actividad desapareciera', 'su duración', 'su holgura total', 'el número de rutas que pasan por ella'],
     'Mide cuánto estorba, no cuánto dura.'),
    ('El drag de una actividad crítica con caminos paralelos vale…', ['mín(su duración, la menor holgura total de los caminos que no pasan por ella)', 'su duración siempre', 'la holgura del camino crítico', 'cero'],
     'Acortarla solo rinde hasta que la ruta paralela se vuelve crítica.'),
    ('El valor máximo de acelerar una actividad crítica está acotado por…', ['su drag multiplicado por el valor de la semana', 'su duración por el valor de la semana', 'su CUR', 'el valor del proyecto'],
     'Más allá del drag, las semanas pagadas no mueven la fecha.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_33.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 33 — el drag del camino crítico'))
muestra_test(preguntas_test)
