# ---
# title: Creativo 12
# subtitle: "el informe del becario: una prelación invertida, una ficticia de más y cuánto daño hacen"
# coleccion: 22_creativos
# variante: grafo-erroneo-cuantificado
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
def criticas_txt(proyecto, duraciones):
    cal = proyecto.calendar(duraciones)
    return ' / '.join('–'.join(ordena_ruta(list(r), cal)) for r in proyecto.critical_path(duraciones).values())


def ficticias(proyecto):
    """Actividades ficticias (@…) del grafo PERT del proyecto."""
    return sorted({data['activity'] for _, _, data in proyecto.pert_graph.edges(data=True) if data['activity'].startswith('@')})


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
# El cliente describe así su proyecto de **instalación de una planta de frío industrial** (duraciones en semanas):
#
# - Al empezar pueden arrancar a la vez el **proyecto técnico (A**, 3**)** y la **tramitación de suministros (B**, 2**)**.
# - Con el proyecto técnico (A) terminado pueden empezar la **obra de la sala (C**, 2**)**.
# - La **compra de los equipos (D**, 4**)** necesita el proyecto técnico (A) y los suministros (B).
# - El **montaje frigorífico (E**, 3**)** necesita la sala (C).
# - La **instalación eléctrica (F**, 2**)** necesita la sala (C) y los equipos (D).
# - La **carga de refrigerante y vacío (G**, 5**)** necesita los equipos (D).
# - Las **pruebas y puesta en marcha (H**, 2**)** necesitan E, F y G.
#
# Un becario ha transcrito la tabla y dibujado el grafo. Su versión de la tabla es esta:

# %%
#| tbl-cap: "La tabla del becario (contiene un error de transcripción)"
#| label: tbl-becario
tabla_becario = pd.DataFrame([
#  activity, predecessor, duration
    ('A'     , '---'      , 3),
    ('B'     , '---'      , 2),
    ('C'     , 'A'        , 2),
    ('D'     , 'A,B,G'    , 4),
    ('E'     , 'C'        , 3),
    ('F'     , 'C,D'      , 2),
    ('G'     , '---'      , 5),
    ('H'     , 'E,F,G'    , 2),
], columns=['activity', 'predecessor', 'duration']).set_index('activity')
tabla_becario

# %% [markdown]
# Además, en su dibujo AOA el becario ha usado **tres actividades ficticias**, y presume de ello («cuantas más ficticias, más riguroso»).

# %%
pregunta_1 = "1. Construya la tabla de prelaciones correcta a partir del texto del cliente y levante el grafo (construcción paso a paso). ¿Cuál es la duración y el camino crítico correctos?  "
pregunta_2 = "2. Localice el error de transcripción del becario comparando su tabla con la correcta. ¿Qué prelación está invertida?  "
pregunta_3 = "3. Cuantifique el daño: calcule duración, camino crítico y calendario con la tabla del becario y compare con los correctos. ¿Qué decisiones de obra saldrían mal con el plan del becario (qué actividades cree holgadas que son críticas, o al revés)?  "
pregunta_4 = "4. Sobre las ficticias: ¿cuántas actividades ficticias necesita de verdad el grafo AOA correcto y para qué sirve cada una? ¿Qué tiene de malo añadir una ficticia innecesaria, si «no dura nada»?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Tabla de prelaciones correcta (del texto del cliente)"
#| label: tbl-correcta
tabla_correcta = pd.DataFrame([
#  activity, predecessor, duration
    ('A'     , '---'      , 3),
    ('B'     , '---'      , 2),
    ('C'     , 'A'        , 2),
    ('D'     , 'A,B'      , 4),
    ('E'     , 'C'        , 3),
    ('F'     , 'C,D'      , 2),
    ('G'     , 'D'        , 5),
    ('H'     , 'E,F,G'    , 2),
], columns=['activity', 'predecessor', 'duration']).set_index('activity')
display(tabla_correcta)

proyecto_ok = PredecessorTable.from_dataframe_of_strings(tabla_correcta, activity='activity', predecessor='predecessor').create_project()

# %%
#| fig-cap: "Construcción del grafo correcto, fila a fila del cuadro de prelaciones"
#| label: fig-construccion
proyecto_ok.display_pert_construccion()

# %%
#| fig-cap: "Grafo PERT correcto con tiempos y camino crítico"
#| label: fig-pertOk
proyecto_ok.display_pert_pasos(tabla_correcta['duration'])

# %%
dur_ok = int(proyecto_ok.duration(tabla_correcta['duration']))
cal_ok = proyecto_ok.calendar(tabla_correcta['duration'])
Markdown(f'''**Respuesta:** la red correcta dura **{dur_ok} semanas**, con camino crítico **{criticas_txt(proyecto_ok, tabla_correcta['duration'])}**.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "Comparación fila a fila de las dos tablas"
#| label: tbl-comparacion
comparacion = pd.DataFrame({'correcta': tabla_correcta['predecessor'], 'becario': tabla_becario['predecessor']})
comparacion['veredicto'] = np.where(comparacion['correcta'] == comparacion['becario'], '✓', '✗')
display(comparacion)

# %%
Markdown('''**Respuesta:** el texto dice «la carga de refrigerante (G) **necesita los equipos (D)**»: la prelación correcta es **D → G**. El becario escribió **G → D** (su D depende de G y su G no depende de nada): una prelación **invertida**. Es el error de transcripción más peligroso que existe, porque la tabla resultante sigue siendo una tabla válida —sin ciclos, sin huecos— y nada avisa: solo la comparación con la fuente lo descubre.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
proyecto_mal = PredecessorTable.from_dataframe_of_strings(tabla_becario, activity='activity', predecessor='predecessor').create_project()
dur_mal = int(proyecto_mal.duration(tabla_becario['duration']))
cal_mal = proyecto_mal.calendar(tabla_becario['duration'])

# %%
#| fig-cap: "Grafo PERT de la tabla del becario"
#| label: fig-pertMal
proyecto_mal.display_pert_pasos(tabla_becario['duration'])

# %%
#| tbl-cap: "Holguras totales: red correcta frente a red del becario"
#| label: tbl-holguras
holguras = pd.DataFrame({'H_total correcta': cal_ok['H_total'].astype(int), 'H_total becario': cal_mal['H_total'].astype(int)})
holguras['distinta'] = np.where(holguras['H_total correcta'] != holguras['H_total becario'], '✗', '')
display(holguras.T)

# %%
mal_clasificadas = holguras[(holguras['H_total correcta'] == 0) != (holguras['H_total becario'] == 0)]
Markdown(f'''**Respuesta:** la red del becario da **{dur_mal} semanas** (la correcta, {dur_ok}) con camino crítico **{criticas_txt(proyecto_mal, tabla_becario['duration'])}** (el correcto, {criticas_txt(proyecto_ok, tabla_correcta['duration'])}). Peor que el error en la cifra total es el error en las holguras: {lista_y(list(mal_clasificadas.index)) if len(mal_clasificadas) else 'varias actividades'} cambian de clasificación entre crítica y holgada. Con el plan del becario, la obra concentraría la vigilancia (y las prisas, y las horas extra) en actividades equivocadas, y descubriría el camino crítico real cuando ya fuera tarde. Además, su plan hace empezar la carga de refrigerante **antes de comprar los equipos**, que en obra se detectaría… el primer día de la carga.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
fict = ficticias(proyecto_ok)
Markdown(f'''El grafo AOA correcto necesita **{plural(len(fict), 'actividad ficticia', 'actividades ficticias')}** ({lista_y(fict)}; pueden verse en el grafo del apartado 1). Hacen falta exactamente donde dos actividades comparten parte de sus predecesoras pero no todas (C depende solo de A; D, de A **y** B; F, de C **y** D): sin la ficticia, el grafo afirmaría prelaciones que el cliente no ha dicho.

**Respuesta:** una ficticia innecesaria no añade duración, pero **sí añade prelaciones**: obliga a actividades a esperar a predecesoras que no son suyas, puede alargar el camino crítico y, como mínimo, recorta holguras que existen de verdad. «No dura nada» no significa «no restringe nada»: el daño de una ficticia de más es el mismo que el de una prelación de más. El rigor del grafo no está en cuántas ficticias tiene, sino en que afirme exactamente las prelaciones del cuadro: ni una más, ni una menos.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Una prelación invertida en la transcripción de una tabla…', ['puede pasar todas las validaciones formales: solo la comparación con la fuente la detecta', 'siempre crea un ciclo que delata el error', 'no cambia el camino crítico', 'hace imposible dibujar el grafo'],
     'La tabla errónea sigue siendo válida; por eso es el error más peligroso.'),
    ('Una actividad ficticia innecesaria en un grafo AOA…', ['añade prelaciones falsas: puede alargar el camino crítico y recorta holguras reales', 'es inofensiva porque dura cero', 'mejora la legibilidad sin efectos', 'solo afecta a la numeración de los nodos'],
     'Duración cero no es restricción cero.'),
    ('El mayor daño de planificar con una red equivocada es…', ['vigilar como holgadas actividades que son críticas (y al revés)', 'equivocar la duración total en una semana', 'tener que redibujar el grafo', 'usar más ficticias de la cuenta'],
     'La duración se corrige sola con la realidad; la vigilancia mal puesta cuesta el proyecto.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_12.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 12 — el informe del becario'))
muestra_test(preguntas_test)
