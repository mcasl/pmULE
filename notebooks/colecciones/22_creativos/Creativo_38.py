# ---
# title: Creativo 38
# subtitle: "el índice de criticidad: con qué frecuencia manda cada ruta, y qué estimación merece el esfuerzo (tornado)"
# coleccion: 22_creativos
# variante: criticidad-tornado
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
# Proyecto de **traslado de un centro de datos** (duraciones medias y desviaciones típicas, en semanas):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                       , predecessor, duration, sd
    ('A'     , 'Diseño y plan de migración'     , '---'      , 3       , 0.3),
    ('B'     , 'Acondicionamiento de la sala'   , 'A'        , 6       , 1.5),
    ('C'     , 'Red y electrónica nueva'        , 'A'        , 7       , 0.5),
    ('D'     , 'Migración de servidores'        , 'B,C'      , 4       , 1.0),
    ('E'     , 'Pruebas y repliegue'            , 'D'        , 2       , 0.3),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'sd']).set_index('activity')
datos_enunciado

# %% [markdown]
# El plan determinista señala un único camino crítico y el comité pregunta dos cosas que parecen la misma y no lo son: *«¿qué actividades hay que vigilar en ejecución?»* y *«¿qué estimaciones merecen más trabajo de afinado antes de aprobar el plan?»*.

# %%
pregunta_1 = "1. Resuelva la red determinista: duración, camino crítico y holguras. Con solo esto, ¿qué respondería a las dos preguntas del comité?  "
pregunta_2 = "2. Simule (Montecarlo) y calcule el índice de criticidad de cada ruta y de cada actividad (fracción de réplicas en que está en la ruta más larga). Compare con la sensibilidad empírica de pmule. ¿Sorpresas respecto al análisis determinista?  "
pregunta_3 = "3. Construya el diagrama de tornado: para cada actividad, el recorrido de la duración esperada del proyecto cuando su duración se fija en su P10 y en su P90 (las demás, aleatorias). Ordene.  "
pregunta_4 = "4. Responda ya con fundamento a las dos preguntas del comité, y explique por qué criticidad y tornado no ordenan igual (vigilar no es lo mismo que afinar).  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
N = 20000
rng = np.random.default_rng(20261102)
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
R = proyecto.path_matrix(dummies=False)
acts = list(R.columns)
mu = datos_proyecto['duration'].reindex(acts).values.astype(float)
sd = datos_proyecto['sd'].reindex(acts).values.astype(float)

def simula(fijar=None, valor=None, n=N):
    d = rng.normal(mu, sd, size=(n, len(acts)))
    if fijar is not None:
        d[:, acts.index(fijar)] = valor
    L = d @ R.values.T                     # duración de cada ruta en cada réplica
    return d, L

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT determinista"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras deterministas"
#| label: tbl-calendario
display(proyecto.calendar(datos_proyecto['duration']))

# %%
dur_det = int(proyecto.duration(datos_proyecto['duration']))
Markdown(f'''**Respuesta:** {dur_det} semanas por **{criticas_txt(proyecto, datos_proyecto['duration'])}**; B lleva 1 semana de holgura. El análisis determinista contestaría lo mismo a las dos preguntas del comité: «vigile y afine C, D y E; B tiene holgura». Las dos próximas secciones enseñarán que esa respuesta única es dos medias verdades.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
d_sim, L_sim = simula()
idx_max = L_sim.argmax(axis=1)
rutas = list(R.index)
criticidad_rutas = pd.Series({rutas[i]: float((idx_max == i).mean()) for i in range(len(rutas))})
pert_critica = R.values[idx_max]            # pertenencia de cada actividad a la ruta ganadora, por réplica
criticidad_acts = pd.Series(pert_critica.mean(axis=0), index=acts)

#| tbl-cap: "Índice de criticidad de rutas y actividades (Montecarlo propio)"
#| label: tbl-criticidad
tabla_crit = pd.DataFrame({'actividades': [' - '.join(R.columns[R.loc[r] == 1]) for r in rutas],
                           'criticidad (%)': (criticidad_rutas * 100).round(1)}, index=rutas)
display(tabla_crit)
display((criticidad_acts * 100).round(1).to_frame('criticidad de la actividad (%)').T)

# %%
resultado = proyecto.monte_carlo({a: ('normal', f['duration'], f['sd']) for a, f in datos_proyecto.iterrows()},
                                 n_samples=N, seed=20261102)
display((resultado.sensitivity_mean * 100).round(1).to_frame('sensibilidad media de pmule (%)').T)

# %%
crit_B = float(criticidad_acts['B'] * 100)
Markdown(f'''**Respuesta:** la ruta «crítica» determinista manda solo el {criticidad_rutas.max() * 100:.0f} % de las veces; la otra, el {criticidad_rutas.min() * 100:.0f} %. **B, la actividad «holgada», es crítica en el {crit_B:.0f} % de las réplicas**: su semana de holgura es pequeña frente a su σ de 1,5. La sensibilidad de `monte_carlo` de pmule coincide (es el mismo índice calculado en vectorizado). Sorpresa para el comité: la actividad que el plan determinista mandaba despreocuparse es la segunda más peligrosa en ejecución.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
#| tbl-cap: "Tornado: E[duración] fijando cada actividad en su P10 y su P90"
#| label: tbl-tornado
filas = []
for a in acts:
    i = acts.index(a)
    p10, p90 = norm.ppf(0.10, mu[i], sd[i]), norm.ppf(0.90, mu[i], sd[i])
    _, L_bajo = simula(fijar=a, valor=p10)
    _, L_alto = simula(fijar=a, valor=p90)
    filas.append({'actividad': a, 'E[T] con su P10': L_bajo.max(axis=1).mean(),
                  'E[T] con su P90': L_alto.max(axis=1).mean(),
                  'recorrido (semanas)': L_alto.max(axis=1).mean() - L_bajo.max(axis=1).mean()})
tornado = pd.DataFrame(filas).set_index('actividad').sort_values('recorrido (semanas)', ascending=False).round(2)
display(tornado)

# %%
#| fig-cap: "Diagrama de tornado"
#| label: fig-tornado
fig, ax = plt.subplots(figsize=(7, 3))
base = float(L_sim.max(axis=1).mean())
y = np.arange(len(tornado))
ax.barh(y, tornado['E[T] con su P90'] - base, left=base, color='indianred', label='su P90')
ax.barh(y, tornado['E[T] con su P10'] - base, left=base, color='steelblue', label='su P10')
ax.set_yticks(y); ax.set_yticklabels(tornado.index); ax.invert_yaxis()
ax.axvline(base, color='k', linewidth=0.8)
ax.set_xlabel('duración esperada del proyecto (semanas)'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
Markdown(f'''**Respuesta:** el tornado ordena {lista_y(list(tornado.index))} (recorridos: {', '.join(f"{v:.2f}" for v in tornado['recorrido (semanas)'])} semanas). Mandan **B y D**: mucha σ y posición influyente; C, pese a ser «la crítica», tiene σ pequeña y apenas mueve el proyecto entre su P10 y su P90.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
Markdown(f'''**Respuesta al comité:**

- *¿Qué vigilar en ejecución?* Lo que diga la **criticidad**: C, D y E casi siempre, y **B en torno a un {crit_B:.0f} % de las veces** — en obra, B merece seguimiento de actividad crítica, porque una de cada {1 / (crit_B / 100):.0f} réplicas lo es. (La holgura determinista de 1 semana es una media verdad: existe de media, no existe muchos de los días.)
- *¿Qué estimación afinar antes de aprobar el plan?* Lo que diga el **tornado**: B y D, cuyas horquillas mueven la fecha esperada {float(tornado['recorrido (semanas)'].max()):.1f} y {float(tornado['recorrido (semanas)'].iloc[1]):.1f} semanas; gastar días de ingeniería en afinar C o E es pulir cifras que no mueven nada.

No ordenan igual porque miden cosas distintas: la **criticidad** es probabilidad de estar en el cuello (importa para la *atención* durante la ejecución, aunque la actividad mueva poco la fecha); el **tornado** es capacidad de mover el resultado (importa para la *inversión en información*, aunque la actividad casi nunca sea la crítica). Vigilar es gestionar lo que puede torcerse; afinar es gastar en saber — dos presupuestos, dos listas.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El índice de criticidad de una actividad es…', ['la fracción de réplicas simuladas en que la actividad está en la ruta más larga', 'su holgura total dividida por la duración', 'su contribución a la varianza del proyecto', 'uno menos su holgura relativa'],
     'Es una probabilidad de criticidad, no una propiedad determinista.'),
    ('Una actividad con holgura determinista pequeña y desviación típica grande…', ['puede ser crítica en muchas réplicas: la holgura media no existe la mitad de los días', 'nunca es crítica', 'es crítica exactamente la mitad de las veces', 'debe comprimirse'],
     'Comparar holgura con σ es la lectura probabilista de la tabla de holguras.'),
    ('Criticidad y tornado ordenan distinto porque…', ['una mide probabilidad de estar en el cuello (vigilar) y el otro capacidad de mover la fecha (afinar)', 'usan semillas distintas', 'el tornado ignora la red', 'la criticidad ignora la varianza'],
     'Atención en ejecución e inversión en información son presupuestos distintos.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_38.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 38 — el índice de criticidad'))
muestra_test(preguntas_test)
