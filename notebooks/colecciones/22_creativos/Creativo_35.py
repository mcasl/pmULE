# ---
# title: Creativo 35
# subtitle: "el histograma imposible: perseguir la demanda o nivelar la plantilla — y lo que la holgura ahorra antes de contratar"
# coleccion: 22_creativos
# variante: chase-vs-level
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
                   pinta_tikz, plot_cargas, tanto_por_uno, muestra_test,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
def cargas_de(gantt_df):
    """Serie de cargas semanales (fila Total) de un Gantt de cargas de pmule."""
    cargas = gantt_df.data.loc['Total'].drop('H_total', errors='ignore')
    cargas = cargas[[c for c in cargas.index if not isinstance(c, str)]]
    return cargas.astype(float)


def coste_chase(cargas, coste_mov):
    """Contratar/despedir siguiendo la demanda: movimientos de plantilla × coste por movimiento."""
    niveles = [0.0] + list(cargas) + [0.0]
    return sum(abs(b - a) for a, b in zip(niveles, niveles[1:])) * coste_mov, \
           sum(abs(b - a) for a, b in zip(niveles, niveles[1:]))


def coste_level(cargas, N, coste_ocio):
    """Plantilla fija N: coste del ocio (N − demanda) en las semanas con demanda."""
    if (cargas > N).any():
        return np.inf, np.inf
    ocio = float((N - cargas).sum())
    return ocio * coste_ocio, ocio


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
# Proyecto de **montaje de una planta embotelladora** (duraciones en semanas; operarios que ocupa cada actividad):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                  , predecessor, duration, resources
    ('A'     , 'Implantación y replanteo'  , '---'      , 2       , 3        ),
    ('B'     , 'Bancadas y estructuras'    , 'A'        , 3       , 6        ),
    ('C'     , 'Tuberías y servicios'      , 'A'        , 5       , 3        ),
    ('D'     , 'Montaje de la línea'       , 'B'        , 4       , 5        ),
    ('E'     , 'Eléctrico e instrumentación', 'C'       , 3       , 3        ),
    ('F'     , 'Pruebas y arranque'        , 'D,E'      , 2       , 4        ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'resources']).set_index('activity')
datos_enunciado

# %% [markdown]
# La contrata puede dimensionar la plantilla de dos maneras:
#
# - ***Chase* (perseguir la demanda):** contratar y despedir cada semana según la carga. Cada **movimiento** de un operario (alta o baja) cuesta **1,2 k€** (selección, formación, finiquito).
# - ***Level* (plantilla fija):** mantener N operarios del principio al fin del proyecto. Cada semana de operario **ocioso** cuesta **0,9 k€**.

# %%
pregunta_1 = "1. Construya el histograma de cargas del plan de inicios más tempranos. ¿Pico y perfil?  "
pregunta_2 = "2. Calcule el coste de la estrategia *chase* y el de la estrategia *level* para la N mínima factible. ¿Cuál gana sobre este histograma?  "
pregunta_3 = "3. Antes de contratar a nadie: nivele el histograma moviendo actividades dentro de su holgura (nivelación de pmule) y recalcule ambas estrategias sobre el histograma nivelado. ¿Cuánto dinero vale la nivelación en cada estrategia?  "
pregunta_4 = "4. ¿Existe una N fija mejor que la mínima tras nivelar? Barra N y encuentre el óptimo de la estrategia level; compare el mejor chase con el mejor level y formule la regla de decisión general (qué ratio de costes decide).  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
coste_mov, coste_ocio = 1.2, 0.9
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Gantt con las cargas de operarios (inicios más tempranos)"
#| label: fig-ganttCargas
gantt_inicial, dibujo = proyecto.copy().gantt_cargas(datos_proyecto.copy(), 'duration', 'resources', report=False, tikz=True, params=GANTT_PARAMS)
pinta_tikz(dibujo)

# %%
#| fig-cap: "Histograma de cargas inicial"
#| label: fig-cargas
plot_cargas(gantt_df=gantt_inicial, limite_maximo_recursos=None)

# %%
cargas_0 = cargas_de(gantt_inicial)
Markdown(f'''**Respuesta:** cargas semanales {lista_y([f'{int(c)}' for c in cargas_0])}: pico de **{int(cargas_0.max())} operarios**, con el perfil en diente de sierra típico de los inicios más tempranos — todo lo holgado se amontona al principio.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
c_chase_0, movs_0 = coste_chase(cargas_0, coste_mov)
N_min_0 = int(cargas_0.max())
c_level_0, ocio_0 = coste_level(cargas_0, N_min_0, coste_ocio)

#| tbl-cap: "Chase frente a level sobre el histograma inicial"
#| label: tbl-estrategias0
display(pd.DataFrame([
    ('chase', f'{int(movs_0)} movimientos × {coste_mov}', round(c_chase_0, 1)),
    (f'level (N = {N_min_0})', f'{int(ocio_0)} semanas-operario ociosas × {coste_ocio}', round(c_level_0, 1)),
], columns=['estrategia', 'cálculo', 'coste (k€)']).set_index('estrategia'))

# %%
Markdown(f'''**Respuesta:** sobre el histograma de inicios tempranos, chase cuesta **{c_chase_0:.1f} k€** y level (con la plantilla mínima factible, el pico de {N_min_0}) cuesta **{c_level_0:.1f} k€**: gana **{'chase' if c_chase_0 < c_level_0 else 'level'}**. Pero ojo: estamos optimizando la plantilla sobre un histograma que nadie ha intentado alisar todavía.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
proyecto_niv = proyecto.copy()
desplazamientos, cuadrados, datos_niv, gantt_niv, dibujo_niv = proyecto_niv.nivelar(
    datos_proyecto.copy(), 'duration', 'resources', report=False)

#| fig-cap: "Gantt nivelado (desplazando actividades dentro de su holgura)"
#| label: fig-ganttNivelado
pinta_tikz(dibujo_niv)

# %%
#| fig-cap: "Histograma de cargas nivelado"
#| label: fig-cargasNiveladas
plot_cargas(gantt_df=gantt_niv, limite_maximo_recursos=None)

# %%
cargas_1 = cargas_de(gantt_niv)
c_chase_1, movs_1 = coste_chase(cargas_1, coste_mov)
N_min_1 = int(cargas_1.max())
c_level_1, ocio_1 = coste_level(cargas_1, N_min_1, coste_ocio)

#| tbl-cap: "Chase frente a level sobre el histograma nivelado"
#| label: tbl-estrategias1
display(pd.DataFrame([
    ('chase', f'{int(movs_1)} movimientos × {coste_mov}', round(c_chase_1, 1)),
    (f'level (N = {N_min_1})', f'{int(ocio_1)} semanas-operario ociosas × {coste_ocio}', round(c_level_1, 1)),
], columns=['estrategia', 'cálculo', 'coste (k€)']).set_index('estrategia'))

# %%
Markdown(f'''**Respuesta:** la nivelación (gratis: solo mueve actividades dentro de su holgura, sin tocar la fecha de fin) deja las cargas en {lista_y([f'{int(c)}' for c in cargas_1])} —pico {N_min_1}— y abarata **las dos** estrategias: chase pasa de {c_chase_0:.1f} a **{c_chase_1:.1f} k€** (−{c_chase_0 - c_chase_1:.1f}) y level de {c_level_0:.1f} a **{c_level_1:.1f} k€** (−{c_level_0 - c_level_1:.1f}). La holgura es la primera herramienta de recursos humanos del proyecto: alisar antes de contratar. Un histograma en dientes de sierra no es un dato: es un plan sin terminar.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| tbl-cap: "Barrido de la plantilla fija N (sobre el histograma nivelado)"
#| label: tbl-barrido
filas = []
for N in range(N_min_1, N_min_1 + 4):
    c, ocio = coste_level(cargas_1, N, coste_ocio)
    filas.append({'N': N, 'semanas-operario ociosas': int(ocio), 'coste level (k€)': round(c, 1)})
barrido = pd.DataFrame(filas).set_index('N')
display(barrido)

# %%
N_opt = int(barrido['coste level (k€)'].idxmin())
mejor_level = float(barrido['coste level (k€)'].min())
ganador = 'level' if mejor_level < c_chase_1 else 'chase'
Markdown(f'''El barrido confirma que subir N por encima del pico solo añade ocio: el óptimo de level es **N = {N_opt}** ({mejor_level:.1f} k€). (Bajar de {N_min_1} es infactible sin alargar el proyecto: las semanas de pico no se cubren.)

**Respuesta:** tras nivelar, el mejor level ({mejor_level:.1f} k€) contra el mejor chase ({c_chase_1:.1f} k€): gana **{ganador}**. La regla general: chase paga el **perímetro** del histograma (la suma de subidas y bajadas × coste del movimiento) y level paga el **área vacía** del rectángulo N × duración (ocio × su coste). Decide el ratio coste del movimiento / coste del ocio: movimientos caros y proyecto corto → plantilla fija; ocio caro y perfil muy variable → perseguir la demanda. Y la nivelación, que reduce a la vez el perímetro y el vacío, conviene **siempre y antes que nada**, porque es la única palanca gratuita de la terna.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La estrategia chase paga, esencialmente…', ['el perímetro del histograma: cada subida y bajada de plantilla', 'el área bajo el histograma', 'el pico de demanda', 'el ocio de las semanas valle'],
     'Contratar y despedir cuesta por movimiento: cuanto más dientes de sierra, más caro.'),
    ('La estrategia level con plantilla N paga…', ['el hueco entre N y la demanda: las semanas-operario ociosas', 'los movimientos de plantilla', 'una prima por el pico', 'nada, si N cubre el pico'],
     'El rectángulo N × duración menos el área de demanda es ocio que se paga.'),
    ('Nivelar el histograma usando las holguras antes de dimensionar plantilla…', ['conviene siempre: abarata chase y level a la vez sin tocar la fecha de fin', 'solo conviene con la estrategia level', 'alarga el proyecto a cambio de alisar', 'solo conviene si el pico supera el límite'],
     'Es la palanca gratuita: reduce perímetro y vacío a la vez.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_35.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 35 — el histograma imposible'))
muestra_test(preguntas_test)
