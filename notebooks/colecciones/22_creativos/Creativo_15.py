# ---
# title: Creativo 15
# subtitle: "Montecarlo a mano: dos caminos casi iguales y el sesgo de convergencia que el PERT clásico no ve"
# coleccion: 22_creativos
# variante: merge-bias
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
from itertools import product
from scipy.stats import norm
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)

_aqui = os.path.abspath('.')
while _aqui != os.path.dirname(_aqui) and not os.path.isfile(os.path.join(_aqui, 'src', 'pmule.py')):
    _aqui = os.path.dirname(_aqui)
sys.path.append(os.path.join(_aqui, 'src'))
from pmule import (PredecessorTable, ProjectGraph, EarnedValue,
                   pinta_tikz, tanto_por_uno, muestra_test, display_histograma_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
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
# El proyecto de **cambio de versión de un ERP** tiene cuatro actividades. Tras el arranque (A) se trabajan en paralelo la **migración de datos (B)** y el **desarrollo de las integraciones (C)**; la **validación final (D)** necesita a las dos:

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                 , predecessor, duration
    ('A'     , 'Preparación del entorno'  , '---'      , 2       ),
    ('B'     , 'Migración de datos'       , 'A'        , 5       ),
    ('C'     , 'Integraciones'            , 'A'        , 5       ),
    ('D'     , 'Validación y arranque'    , 'B,C'      , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# Las duraciones de A y D son fiables. Las de B y C, no: el equipo las describe así — «**B y C pueden durar 4, 5 o 6 semanas, cada valor con la misma probabilidad, y de forma independiente entre sí**». La dirección quiere comprometer la **semana 9**.
#
# El analista de la oficina de proyectos razona: «la media de B es 5 y la de C es 5; el camino crítico dura 2 + 5 + 2 = 9 de media, así que la semana 9 se cumple más o menos la mitad de las veces. Firmemos.»

# %%
pregunta_1 = "1. Calcule la red con las duraciones medias: duración, caminos críticos y holguras. ¿Qué parte del razonamiento del analista reproduce este cálculo?  "
pregunta_2 = "2. Enumere los 9 escenarios posibles de (B, C) con sus probabilidades y calcule en cada uno la duración del proyecto. Obtenga la duración esperada real y compárela con la del analista. ¿De dónde sale la diferencia?  "
pregunta_3 = "3. Calcule la probabilidad real de terminar en la semana 9 y compárela con el «más o menos la mitad» del analista. Generalice: ¿cuándo el PERT clásico (un solo camino) es optimista y por qué?  "
pregunta_4 = "4. ¿Qué pasaría con el sesgo si C durase 3, 4 o 5 semanas (la misma incertidumbre, pero una media menor)? Recalcule y extraiga la regla práctica sobre caminos «casi críticos».  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
plazo = 9
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
valores = [4, 5, 6]
dA, dD = 2, 2

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT con las duraciones medias"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras con las medias"
#| label: tbl-calendario
display(proyecto.calendar(datos_proyecto['duration']))

# %%
dur_media = int(proyecto.duration(datos_proyecto['duration']))
Markdown(f'''**Respuesta:** con las medias, el proyecto dura **{dur_media} semanas** y hay **dos caminos críticos empatados** (A–B–D y A–C–D), ambos de duración {dur_media} y holgura cero. Hasta aquí el analista tiene razón: la media del proyecto *calculada con las medias* es 9. Su error empieza al creer que esa es la media *del proyecto*.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "Los 9 escenarios de (B, C), equiprobables (1/9 cada uno)"
#| label: tbl-escenarios
filas = []
for b, c in product(valores, valores):
    filas.append({'B': b, 'C': c, 'máx(B, C)': max(b, c), 'duración = 2 + máx + 2': dA + max(b, c) + dD,
                  '¿cumple la semana 9?': '✓' if dA + max(b, c) + dD <= plazo else '✗'})
escenarios = pd.DataFrame(filas)
display(escenarios)

E_max = float(escenarios['máx(B, C)'].mean())
E_T = float(escenarios['duración = 2 + máx + 2'].mean())

# %%
Markdown(f'''La duración del proyecto no es 2 + B + 2 ni 2 + C + 2: es 2 + **máx(B, C)** + 2, porque D espera a las dos ramas. Y la esperanza del máximo no es el máximo de las esperanzas:

E[máx(B, C)] = ({' + '.join(str(int(v)) for v in escenarios['máx(B, C)'])}) / 9 = **{E_max:.2f}**, mientras que máx(E[B], E[C]) = máx(5, 5) = 5.

**Respuesta:** la duración esperada real es 2 + {E_max:.2f} + 2 = **{E_T:.2f} semanas**, no 9. La diferencia ({E_T - 9:.2f} semanas) es el **sesgo de convergencia** (*merge bias*): en cada nudo donde confluyen caminos inciertos, el que se retrasa manda, y los retrasos de uno no se compensan con los adelantos del otro. La media del proyecto es mayor que la media del peor camino.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
p_real = float((escenarios['duración = 2 + máx + 2'] <= plazo).mean())
Markdown(f'''P(T ≤ {plazo}) = P(máx(B, C) ≤ 5) = P(B ≤ 5)·P(C ≤ 5) = (2/3)·(2/3) = 4/9 = **{pct(p_real)}**, frente al «más o menos la mitad» del analista. Para cumplir la fecha **tienen que cumplir las dos ramas a la vez**, y las probabilidades de sucesos independientes se multiplican: con dos ramas al 67 % cada una, el proyecto queda al 44 %; con cinco ramas parecidas quedaría al 13 %.

**Respuesta:** la probabilidad real es **4/9 ≈ {p_real * 100:.0f} %**. El PERT clásico es optimista siempre que hay **caminos paralelos de duraciones comparables con incertidumbre**: analiza el camino crítico como si fuera el único que puede llegar tarde, cuando basta con que falle cualquiera. Cuanto más empatados los caminos y más inciertas las duraciones, mayor el sesgo; esta es exactamente la carencia que la simulación Montecarlo corrige (aquí la «simulación» cabe en 9 filas).''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
valores_C2 = [3, 4, 5]
filas2 = []
for b, c in product(valores, valores_C2):
    filas2.append({'B': b, 'C': c, 'máx': max(b, c), 'duración': dA + max(b, c) + dD})
esc2 = pd.DataFrame(filas2)
E_T2 = float(esc2['duración'].mean())
p_real2 = float((esc2['duración'] <= plazo).mean())

#| tbl-cap: "Con C en {3, 4, 5}: escenarios y duración"
#| label: tbl-escenarios2
display(esc2)

# %%
Markdown(f'''**Respuesta:** con C ∈ {{3, 4, 5}} la duración esperada baja a **{E_T2:.2f} semanas** y P(T ≤ {plazo}) sube a **{pct(p_real2)}**: al separarse las medias (C deja de competir con B casi siempre), el máximo casi coincide con B y el sesgo de convergencia casi desaparece (queda {E_T2 - 9:.2f} frente a {E_T - 9:.2f}).

Regla práctica: el peligro no son los caminos críticos —esos ya se vigilan—, sino los **casi críticos con incertidumbre**: un camino 1 o 2 semanas por detrás del crítico, con varianza, es un segundo billete de lotería del retraso. En la revisión del cronograma hay que listar los caminos por duración **y por varianza**, no solo señalar el más largo.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('En un nudo donde convergen dos caminos inciertos de igual media…', ['la duración esperada del proyecto es mayor que la media de cada camino', 'la duración esperada es la media de los caminos', 'los retrasos de uno se compensan con los adelantos del otro', 'la varianza del proyecto es la suma de varianzas'],
     'E[máx] > máx(E): el que se retrasa manda; es el sesgo de convergencia.'),
    ('La probabilidad de cumplir el plazo con dos ramas paralelas independientes, cada una al 67 %…', ['es 0,67 × 0,67 ≈ 44 %', 'es 67 %', 'es la media, 67 %', 'es 1 − 0,67² ≈ 55 %'],
     'Tienen que cumplir todas a la vez: las probabilidades se multiplican.'),
    ('El PERT clásico de un solo camino es más optimista cuanto…', ['más empatados están los caminos y más varianza tienen', 'más largo es el camino crítico', 'menos actividades tiene la red', 'mayor es el plazo'],
     'Los caminos casi críticos con incertidumbre son los que el método no ve.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_15.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 15 — Montecarlo a mano'))
muestra_test(preguntas_test)
