# ---
# title: Creativo 43
# subtitle: "sprint contra Gantt: el mismo proyecto pronosticado por PERT y por velocidad — cuál creer y cuándo"
# coleccion: 22_creativos
# variante: agil-vs-pert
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
                   pinta_tikz, tanto_por_uno, muestra_test, display_normal_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
def detalle_estimaciones(datos, a='a', m='m', b='b'):
    filas = {}
    for act, fila in datos.iterrows():
        A, M, B = float(fila[a]), float(fila[m]), float(fila[b])
        filas[act] = {'D = (a + 4m + b)/6': f'({A:g} + 4·{M:g} + {B:g})/6 = {(A + 4 * M + B) / 6:.2f}',
                      'σ² = ((b − a)/6)²': f'(({B:g} − {A:g})/6)² = {((B - A) / 6) ** 2:.3f}'}
    return pd.DataFrame(filas).T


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
# El desarrollo del **portal de clientes** de una aseguradora se estimó, antes de empezar, al modo clásico: fases con tres valores (semanas):

# %%
#| tbl-cap: "Estimación inicial por fases (tres valores)"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                 , predecessor, a , m , b
    ('A'     , 'Análisis y arquitectura'  , '---'      , 3 , 4 , 6 ),
    ('B'     , 'Núcleo y servicios'       , 'A'        , 8 , 10, 14),
    ('C'     , 'Portal web y app'         , 'A'        , 7 , 9 , 13),
    ('D'     , 'Integración y seguridad'  , 'B,C'      , 3 , 4 , 6 ),
    ('E'     , 'Piloto y despliegue'      , 'D'        , 2 , 3 , 4 ),
], columns=['activity', 'descripcion', 'predecessor', 'a', 'm', 'b']).set_index('activity')
datos_enunciado

# %% [markdown]
# El equipo, sin embargo, trabaja en **sprints de 2 semanas** sobre un backlog de **240 puntos** (que cubre todo el alcance). Tras 4 sprints (8 semanas), las velocidades observadas son **28, 34, 30 y 32 puntos por sprint**. La dirección pregunta por la fecha de fin con un **80 % de confianza**, y recibe dos respuestas que no se parecen.

# %%
pregunta_1 = "1. Pronóstico clásico: calcule la red PERT (medias y varianzas), su duración esperada, su σ y la fecha que da un 80 % de confianza.  "
pregunta_2 = "2. Pronóstico por velocidad: con la media y la desviación típica de los 4 sprints, estime las semanas restantes para los puntos pendientes y su fecha al 80 % (propague la incertidumbre con una simulación sencilla).  "
pregunta_3 = "3. Compare los dos pronósticos en la semana 8. ¿Cuál debe creer la dirección y por qué? ¿Qué sabía cada método que el otro no?  "
pregunta_4 = "4. Generalice: ¿cuándo es mejor cada método a lo largo de la vida del proyecto, y qué principio común los une con el earned schedule y con la corrección por clase de referencia?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
backlog_total = 240.0
sprint_sem = 2
velocidades = np.array([28, 34, 30, 32], dtype=float)
semanas_transcurridas = len(velocidades) * sprint_sem
confianza = 0.80
datos_proyecto = datos_enunciado.copy()
datos_proyecto['duration'] = (datos_proyecto['a'] + 4 * datos_proyecto['m'] + datos_proyecto['b']) / 6
datos_proyecto['varianza'] = ((datos_proyecto['b'] - datos_proyecto['a']) / 6) ** 2
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Medias y varianzas por fase"
#| label: tbl-estimaciones
display(detalle_estimaciones(datos_enunciado))

# %%
#| fig-cap: "Red PERT con las duraciones medias"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'].round(2))

# %%
R = proyecto.path_matrix(dummies=False)
L = R @ datos_proyecto['duration'].reindex(R.columns)
V = R @ datos_proyecto['varianza'].reindex(R.columns)
T_pert = float(L.max()); s_pert = float(np.sqrt(V[L == L.max()].max()))
z80 = float(norm.ppf(confianza))
fecha_pert = T_pert + z80 * s_pert
Markdown(f'''**Respuesta:** duración esperada **{T_pert:.1f} semanas** (σ = {s_pert:.2f}, por el camino crítico); la fecha con el {confianza:.0%} de confianza es {T_pert:.1f} + {z80:.3f}·{s_pert:.2f} = **semana {fecha_pert:.1f}**. Este pronóstico se hizo el día 0 y, tal cual, **no ha aprendido nada** de las 8 semanas ya trabajadas.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
v_media, v_sd = float(velocidades.mean()), float(velocidades.std(ddof=1))
pendientes = backlog_total - float(velocidades.sum())
rng = np.random.default_rng(20261103)
N = 20000
fines = []
for _ in range(N):
    hecho, sprints = 0.0, 0
    while hecho < pendientes:
        hecho += max(5.0, rng.normal(v_media, v_sd))
        sprints += 1
    fines.append(semanas_transcurridas + sprints * sprint_sem)
fines = np.array(fines)
fecha_vel_media = float(fines.mean())
fecha_vel_80 = float(np.quantile(fines, confianza))

# %%
#| tbl-cap: "Pronóstico por velocidad"
#| label: tbl-velocidad
display(pd.Series({'velocidad media (ptos/sprint)': v_media, 'desv. típica': round(v_sd, 2),
                   'puntos pendientes': pendientes,
                   'sprints restantes (medios)': round(pendientes / v_media, 2),
                   'fin esperado (semana)': round(fecha_vel_media, 1),
                   f'fin al {confianza:.0%} (semana)': fecha_vel_80}).to_frame('valor').T)

# %%
Markdown(f'''**Respuesta:** quedan {pendientes:.0f} puntos a {v_media:.1f} ± {v_sd:.1f} por sprint: unos {pendientes / v_media:.1f} sprints más. La simulación (sorteando la velocidad de cada sprint futuro) da fin esperado en la **semana {fecha_vel_media:.1f}** y fin al {confianza:.0%} en la **semana {fecha_vel_80:.0f}**. Nótese que el redondeo a sprints completos es parte del modelo: no se entrega a mitad de sprint.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
Markdown(f'''**Respuesta:** en la semana 8, el pronóstico creíble es el de **velocidad** (fin ≈ {fecha_vel_media:.0f}, al 80 % ≈ {fecha_vel_80:.0f}), por una razón que no tiene que ver con marcos de trabajo: está hecho **con datos de este equipo haciendo este proyecto**, mientras el PERT ({T_pert:.1f} ± {s_pert:.2f}) sigue siendo una opinión del día 0. A las 8 semanas, el equipo ha demostrado una capacidad de ~{v_media / sprint_sem:.0f} puntos/semana sobre un backlog medido: 4 observaciones reales valen más que 15 estimaciones de despacho.

Pero cada método sabía algo que el otro no: el PERT conocía la **estructura** (que B y C van en paralelo y D las espera: si el backlog restante estuviera dominado por trabajo no paralelizable de D y E, la velocidad histórica —lograda con dos frentes abiertos— sobreestimaría el futuro); la velocidad conoce la **evidencia**. El pronóstico profesional en la semana 8 usa las dos: ritmo observado, corregido por la estructura de lo que queda.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta:**
#
# - **Día 0:** solo existe la estimación estructural (PERT, red, tres valores, clase de referencia): no hay nada que medir todavía. Es el territorio del plan.
# - **Primer tercio:** la evidencia empieza a pesar: velocidades, rendimientos, CPI/SPI. Los pronósticos se vuelven mezcla: estructura corregida con datos (exactamente lo que hacía la corrección por clase de referencia con el histórico, pero ahora el «histórico» es el propio proyecto).
# - **De ahí en adelante:** mandan los métodos empíricos — velocidad en ágil, *earned schedule* en predictivo, la red re-estimada con duraciones reales en cualquiera. El plan original queda como línea base contractual, no como pronóstico.
#
# El principio común a velocidad, earned schedule y clase de referencia es uno: **un pronóstico es bueno en la medida en que incorpora la evidencia más reciente sobre el ritmo real, estructurada por lo que falta**. El PMBOK 8 trata lo predictivo y lo adaptativo como un continuo precisamente por esto: las etiquetas cambian el vocabulario (puntos o k€, sprints o semanas), no la estadística. Un jefe de proyecto que en la semana 8 sigue defendiendo la fecha del día 0 contra sus propios datos no está siendo «predictivo»: está sin actualizar.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('En la semana 8, con 4 sprints medidos, el mejor pronóstico de fin es…', ['el basado en la velocidad observada, corregido por la estructura de lo que queda', 'el PERT del día 0, que es más riguroso', 'la media de ambos', 'el plazo contractual'],
     'La evidencia del propio proyecto manda; la estructura la matiza.'),
    ('Lo que el pronóstico por velocidad NO ve y la red sí es…', ['la estructura de lo pendiente: paralelismos y cuellos que pueden cambiar el ritmo logrado', 'la incertidumbre de la velocidad', 'los puntos pendientes', 'la duración de los sprints'],
     'La velocidad pasada se logró con cierta estructura; si la que queda es distinta, extrapolar engaña.'),
    ('Velocidad ágil, earned schedule y clase de referencia comparten el principio de…', ['pronosticar con la evidencia más reciente del ritmo real, no con la opinión inicial', 'eliminar las estimaciones subjetivas', 'medir en puntos de historia', 'recalcular el camino crítico'],
     'Son tres vocabularios para la misma estadística de actualización.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_43.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 43 — sprint contra Gantt'))
muestra_test(preguntas_test)
