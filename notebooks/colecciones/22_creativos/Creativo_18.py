# ---
# title: Creativo 18
# subtitle: "el proyecto heredado sin papeles: del Gantt ejecutado a la red — ingeniería inversa y lo que no se puede saber"
# coleccion: 22_creativos
# variante: ingenieria-inversa-gantt
# nivel: 3
# grafo: roy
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
                   pinta_tikz, tanto_por_uno, muestra_test, gantt_tramos_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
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
# Su empresa quiere repetir una **nave logística** que construyó hace años otra delegación, hoy cerrada. De aquel proyecto solo sobrevive una hoja: el **Gantt ejecutado** (fechas reales de inicio y fin de cada actividad, en semanas desde el arranque). No hay cuadro de prelaciones, ni red, ni memoria.

# %%
#| tbl-cap: "Lo único que queda: el Gantt ejecutado"
#| label: tbl-asbuilt
as_built = pd.DataFrame([
#  activity, descripcion                   , inicio, fin
    ('A'     , 'Replanteo y movimiento de tierras', 0 , 2 ),
    ('B'     , 'Acometidas y urbanización'  , 0     , 3 ),
    ('C'     , 'Cimentación'                , 2     , 6 ),
    ('D'     , 'Red de incendios'           , 3     , 7 ),
    ('E'     , 'Estructura metálica'        , 6     , 9 ),
    ('F'     , 'Solera y pavimentos'        , 7     , 10),
    ('G'     , 'Cubierta y cerramientos'    , 9     , 11),
    ('H'     , 'Instalaciones y entrega'    , 11    , 13),
], columns=['activity', 'descripcion', 'inicio', 'fin']).set_index('activity')
as_built['duracion'] = as_built['fin'] - as_built['inicio']
as_built

# %%
#| fig-cap: "El Gantt ejecutado, tal como sobrevivió"
#| label: fig-asbuilt
pinta_tikz(gantt_tramos_tikz({f'{a} — {as_built.loc[a, "descripcion"]}': [(int(as_built.loc[a, 'inicio']), int(as_built.loc[a, 'duracion']))] for a in as_built.index}))

# %% [markdown]
# Para repetir el proyecto no bastan las fechas: hacen falta las **prelaciones**, porque las duraciones cambiarán. El trabajo es reconstruirlas.

# %%
pregunta_1 = "1. Deduzca del Gantt una tabla de prelaciones compatible y mínima. Regla de trabajo: si una actividad empieza exactamente cuando otra termina, la prelación es *plausible*; si empieza más tarde, es *posible pero no necesaria*; si empieza antes de que la otra acabe, es *imposible*. Justifique cada fila.  "
pregunta_2 = "2. Levante la red Roy con su tabla y compruebe que su calendario de inicios más tempranos reproduce exactamente el Gantt ejecutado.  "
pregunta_3 = "3. ¿Qué actividades tuvieron que ser críticas, si su tabla es la verdadera? ¿Y qué actividades pudieron ser críticas o no serlo, dependiendo de prelaciones que el Gantt no permite decidir? Señale al menos una ambigüedad concreta.  "
pregunta_4 = "4. Haga explícito qué información se pierde en cada representación: ¿qué sabe la red que el Gantt no dice, y qué sabe el Gantt que la red no dice? ¿Por qué «guardar el Gantt» no es «guardar el plan»?  "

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
#| tbl-cap: "Deducción: ¿quién pudo esperar a quién?"
#| label: tbl-deduccion
filas = []
for a in as_built.index:
    ini = int(as_built.loc[a, 'inicio'])
    exactas = [b for b in as_built.index if b != a and int(as_built.loc[b, 'fin']) == ini]
    posibles = [b for b in as_built.index if b != a and int(as_built.loc[b, 'fin']) < ini]
    filas.append({'actividad': a, 'empieza en': ini,
                  'terminan justo entonces (prelación plausible)': lista_y(exactas) if exactas else '—',
                  'terminaron antes (posible, no necesaria)': lista_y(posibles) if posibles else '—'})
display(pd.DataFrame(filas).set_index('actividad'))

# %%
#| tbl-cap: "Tabla de prelaciones deducida (mínima)"
#| label: tbl-deducida
tabla_deducida = pd.DataFrame([
#  activity, predecessor, duration
    ('A'     , '---'      , 2),
    ('B'     , '---'      , 3),
    ('C'     , 'A'        , 4),
    ('D'     , 'B'        , 4),
    ('E'     , 'C'        , 3),
    ('F'     , 'D'        , 3),
    ('G'     , 'E'        , 2),
    ('H'     , 'G'        , 2),
], columns=['activity', 'predecessor', 'duration']).set_index('activity')
display(tabla_deducida)

# %% [markdown]
# Justificación fila a fila: C empieza en la semana 2, cuando termina A (plausible A→C); D empieza en la 3, cuando termina B; E en la 6, cuando termina C; F en la 7, cuando termina D; G en la 9, cuando termina E; H en la 11, cuando termina G. F termina en la semana 10 y H empieza en la 11: **F→H es posible pero no necesaria** (hay un hueco de 1 semana), así que la tabla mínima no la incluye — y esa duda reaparecerá en el apartado 3.

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
proyecto = PredecessorTable.from_dataframe_of_strings(tabla_deducida, activity='activity', predecessor='predecessor').create_project()

#| fig-cap: "Red Roy construida desde la tabla deducida"
#| label: fig-roy
proyecto.display_roy_pasos(tabla_deducida['duration'])

# %%
#| tbl-cap: "Comprobación: calendario temprano de la red frente al Gantt ejecutado"
#| label: tbl-comprobacion
calendario = proyecto.calendar(tabla_deducida['duration'])
comprueba = pd.DataFrame({'inicio (red)': calendario['inicio_mas_temprano'].astype(int),
                          'inicio (Gantt)': as_built['inicio'],
                          'fin (red)': calendario['fin_mas_temprano'].astype(int),
                          'fin (Gantt)': as_built['fin']})
comprueba['coincide'] = np.where((comprueba['inicio (red)'] == comprueba['inicio (Gantt)']) & (comprueba['fin (red)'] == comprueba['fin (Gantt)']), '✓', '✗')
display(comprueba)

# %%
Markdown(f'''**Respuesta:** la red deducida, programada a inicios más tempranos, reproduce el Gantt {'en todas las actividades' if (comprueba['coincide'] == '✓').all() else 'salvo en ' + lista_y(list(comprueba.index[comprueba['coincide'] == '✗']))}. Eso **no demuestra** que la tabla sea la verdadera: demuestra que es *una* tabla compatible. (Nada garantiza, además, que el proyecto original fuera a inicios más tempranos: una actividad pudo empezar tarde por recursos o por decisión, y entonces el hueco que vemos no es holgura sino historia.)''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
duracion = int(proyecto.duration(tabla_deducida['duration']))
cal = proyecto.calendar(tabla_deducida['duration'])
criticas = sorted(cal.index[cal['H_total'] == 0])

# ¿Y si F→H fuera real?
tabla_alt = tabla_deducida.copy()
tabla_alt.loc['H', 'predecessor'] = 'G,F'
proyecto_alt = PredecessorTable.from_dataframe_of_strings(tabla_alt, activity='activity', predecessor='predecessor').create_project()
cal_alt = proyecto_alt.calendar(tabla_alt['duration'])

#| tbl-cap: "Holguras con la tabla mínima y con F→H añadida"
#| label: tbl-ambiguedad
ambig = pd.DataFrame({'H_total (tabla mínima)': cal['H_total'].astype(int),
                      'H_total (con F→H)': cal_alt['H_total'].astype(int)})
display(ambig.T)

# %%
Markdown(f'''**Respuesta:** con la tabla mínima, la cadena **{'–'.join(criticas)}** cubre las {duracion} semanas sin un solo hueco: si las prelaciones deducidas son reales, esas actividades **tuvieron que ser críticas** (cualquier retraso suyo habría movido la entrega). En cambio, la rama B–D–F terminó en la semana 10 y nadie la esperó hasta la 11: pudo llevar {int(cal.loc['F', 'H_total'])} semana{'s' if int(cal.loc['F', 'H_total']) != 1 else ''} de holgura… **o ninguna**, si la prelación F→H existía y F simplemente terminó pronto. La tabla de holguras muestra la diferencia: con F→H, la holgura de B, D y F {'cambia' if not ambig.iloc[0].equals(ambig.iloc[1]) else 'no cambia'}. El Gantt ejecutado **no puede decidir** entre las dos historias: la criticidad es una propiedad de las restricciones, y las restricciones no dejan huella cuando no muerden.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta:**
#
# - **La red sabe, y el Gantt no dice:** las **prelaciones** (el porqué de cada fecha), las **holguras** (qué podía moverse), qué pasaría si una duración cambia (el Gantt no se puede recalcular) y qué esperas fueron obligadas y cuáles elegidas.
# - **El Gantt sabe, y la red no dice:** las **fechas reales** (con sus retrasos, adelantos e interrupciones), es decir, lo que de verdad ocurrió — incluidas las decisiones de recursos y de calendario que la red no modela.
# - El flujo habitual tabla → red → Gantt **pierde información a sabiendas** en cada paso (la red olvida descripciones y supuestos; el Gantt olvida las prelaciones). Por eso es reproducible hacia delante y ambiguo hacia atrás: muchos planes distintos producen el mismo Gantt.
#
# «Guardar el Gantt» no es «guardar el plan» por la misma razón por la que guardar los resultados de un cálculo no es guardar la fórmula: sirve para enseñar qué pasó, no para volver a calcular. El entregable que había que archivar era el **cuadro de prelaciones con sus supuestos** — una hoja igual de pequeña que la que sobrevivió.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Que una red deducida reproduzca exactamente un Gantt ejecutado demuestra que…', ['es una red compatible: pueden existir otras que también lo reproduzcan', 'es la red verdadera del proyecto', 'las actividades sin huecos eran críticas con seguridad', 'el proyecto se ejecutó a inicios más tempranos'],
     'Hacia atrás el problema es ambiguo: muchas redes producen el mismo Gantt.'),
    ('Un hueco entre el fin de una actividad y el inicio de su posible sucesora puede ser…', ['holgura real, o una prelación que no existía, o una espera por recursos: el Gantt no distingue', 'siempre holgura total', 'siempre un error de ejecución', 'la prueba de que no había prelación'],
     'Las restricciones no dejan huella cuando no muerden.'),
    ('Del flujo tabla → red → Gantt, la representación que permite recalcular el plan si cambian las duraciones es…', ['la tabla de prelaciones (o la red)', 'el Gantt, que ya tiene las fechas', 'cualquiera de las tres', 'ninguna'],
     'El Gantt es un resultado, no un modelo: sin prelaciones no hay recálculo.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_18.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 18 — el proyecto heredado sin papeles'))
muestra_test(preguntas_test)
