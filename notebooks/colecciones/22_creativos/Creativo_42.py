# ---
# title: Creativo 42
# subtitle: "el cambio de alcance: insertar el módulo en la red, ponerle precio justo y re-anclar la línea base"
# coleccion: 22_creativos
# variante: control-cambios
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
# Proyecto de **sistema de control de una depuradora** (duraciones en semanas; BAC en k€; costes indirectos: **4 k€/semana** de duración del proyecto; margen contractual sobre coste: **10 %**):

# %%
#| tbl-cap: "Plan original"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                     , predecessor, duration, BAC
    ('A'     , 'Ingeniería del sistema'       , '---'      , 3       , 30 ),
    ('B'     , 'Armarios y cableado'          , 'A'        , 5       , 60 ),
    ('C'     , 'Desarrollo del software base' , 'A'        , 6       , 70 ),
    ('D'     , 'Instrumentación de campo'     , 'B'        , 3       , 40 ),
    ('E'     , 'Integración y pruebas'        , 'C,D'      , 3       , 35 ),
    ('F'     , 'Puesta en servicio'           , 'E'        , 2       , 25 ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'BAC']).set_index('activity')
datos_enunciado

# %% [markdown]
# En la **semana 6** (A terminada; B y C en curso, según plan) el cliente solicita formalmente un cambio: añadir el **telecontrol de dos bombeos remotos**. El análisis técnico concluye:
#
# - Nueva actividad **G — Telecontrol de bombeos**: 4 semanas y 36 k€ de coste directo, puede empezar al acabar C.
# - La integración (E) pasa a necesitar también G, y su duración crece **1 semana** (+8 k€ de coste directo) por las pruebas adicionales.
#
# El comercial propone facturar «lo que cuesta: 36 + 8 = 44, más el margen». El director de proyecto sospecha que falta algo.

# %%
pregunta_1 = "1. Calcule el plan original: duración, camino crítico y coste total (directos + indirectos). ¿Cuál era el precio del contrato (coste + 10 %)?  "
pregunta_2 = "2. Inserte el cambio en la red y recalcule: nueva duración, nuevo camino crítico, y qué actividades que no cambian su contenido quedan sin embargo desplazadas.  "
pregunta_3 = "3. Ponga **precio justo** al cambio: directos nuevos + indirectos de las semanas añadidas + margen. Compare con la propuesta del comercial y cuantifique lo que se dejaba por el camino.  "
pregunta_4 = "4. Decida contra qué línea base se mide el proyecto a partir de la aprobación: ¿la original o la revisada? Calcule el SPI de la semana 14 en ambos casos (suponga ejecución perfecta del plan revisado desde la aprobación) y explique qué política de re-anclaje es la correcta y qué registro hay que conservar.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
indirectos_sem, margen = 4.0, 0.10
datos_0 = datos_enunciado.copy()
p0 = PredecessorTable.from_dataframe_of_strings(datos_0, activity='activity', predecessor='predecessor').create_project()
dur_0 = int(p0.duration(datos_0['duration']))
cal_0 = p0.calendar(datos_0['duration'])

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Gantt del plan original"
#| label: fig-gantt0
_g, _dibujo = p0.gantt(datos_0, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
directos_0 = float(datos_0['BAC'].sum())
coste_0 = directos_0 + indirectos_sem * dur_0
precio_0 = coste_0 * (1 + margen)
Markdown(f'''**Respuesta:** {dur_0} semanas por **{criticas_txt(p0, datos_0['duration'])}**; coste = {directos_0:.0f} directos + {indirectos_sem:.0f}·{dur_0} indirectos = **{coste_0:.0f} k€**; precio contractual = {coste_0:.0f} × 1,10 = **{precio_0:.0f} k€**.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
datos_1 = datos_enunciado.copy()
datos_1.loc['G'] = ['Telecontrol de bombeos', 'C', 4, 36]
datos_1.loc['E', ['predecessor', 'duration', 'BAC']] = ['C,D,G', 4, 43]
datos_1 = datos_1.loc[['A', 'B', 'C', 'G', 'D', 'E', 'F']]
p1 = PredecessorTable.from_dataframe_of_strings(datos_1, activity='activity', predecessor='predecessor').create_project()
dur_1 = int(p1.duration(datos_1['duration']))
cal_1 = p1.calendar(datos_1['duration'])

#| fig-cap: "Gantt del plan revisado con el telecontrol"
#| label: fig-gantt1
_g, _dibujo = p1.gantt(datos_1, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
desplazadas = [a for a in ['E', 'F'] if int(cal_1.loc[a, 'inicio_mas_temprano']) > int(cal_0.loc[a, 'inicio_mas_temprano'])]
Markdown(f'''**Respuesta:** el proyecto pasa de {dur_0} a **{dur_1} semanas** y el camino crítico cambia a **{criticas_txt(p1, datos_1['duration'])}**. {lista_y(desplazadas)} no cambian de contenido (F ni siquiera se toca) pero se desplazan {dur_1 - dur_0} semanas: el cambio tiene un **efecto de red** que desborda a las actividades que nombra — los equipos de F estarán {dur_1 - dur_0} semanas más en el proyecto aunque «su» trabajo sea el mismo.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
directos_cambio = 36 + 8
indirectos_cambio = indirectos_sem * (dur_1 - dur_0)
coste_cambio = directos_cambio + indirectos_cambio
precio_cambio = coste_cambio * (1 + margen)
propuesta_comercial = directos_cambio * (1 + margen)

#| tbl-cap: "El precio del cambio, partida a partida"
#| label: tbl-precio
display(pd.DataFrame([
    ('directos nuevos (G y ampliación de E)', directos_cambio),
    (f'indirectos de las {dur_1 - dur_0} semanas añadidas', indirectos_cambio),
    ('coste del cambio', coste_cambio),
    ('precio justo (coste × 1,10)', round(precio_cambio, 1)),
    ('propuesta del comercial (44 × 1,10)', round(propuesta_comercial, 1)),
    ('se dejaba por el camino', round(precio_cambio - propuesta_comercial, 1)),
], columns=['partida', 'k€']).set_index('partida'))

# %%
Markdown(f'''**Respuesta:** el precio justo es **{precio_cambio:.1f} k€**; el comercial dejaba **{precio_cambio - propuesta_comercial:.1f} k€** sin facturar: los indirectos de las {dur_1 - dur_0} semanas que el cambio añade al proyecto entero (oficina, jefe de obra, seguros, los equipos de F esperando). La regla práctica: un cambio **nunca** se valora mirando solo las actividades que toca — se valora recalculando la red y preguntando «¿cuánto cuesta ahora el proyecto entero menos cuánto costaba antes?». La diferencia es el precio del cambio; cualquier otro número es un regalo (en una dirección o en la otra).''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
semana = 14
def pv_acumulado(proyecto, datos, s):
    cal = proyecto.calendar(datos['duration'])
    total = 0.0
    for a, fila in datos.iterrows():
        es, dur = int(cal.loc[a, 'inicio_mas_temprano']), int(fila['duration'])
        total += fila['BAC'] * min(max(s - es, 0), dur) / dur
    return total

# Fracción ejecutada de cada actividad según el plan revisado (ejecución perfecta)
cal_rev = p1.calendar(datos_1['duration'])
fraccion = {a: min(max(semana - int(cal_rev.loc[a, 'inicio_mas_temprano']), 0), int(datos_1.loc[a, 'duration'])) / int(datos_1.loc[a, 'duration'])
            for a in datos_1.index}
# Contra la base ORIGINAL solo cuenta el alcance original (G no está en esa PMB; E vale sus 35 originales)
EV_contra_original = float(sum(datos_0.loc[a, 'BAC'] * fraccion[a] for a in datos_0.index))
PV_14_original = pv_acumulado(p0, datos_0, semana)
# Contra la base REVISADA cuenta todo el alcance vigente
EV_contra_revisada = float(sum(datos_1.loc[a, 'BAC'] * fraccion[a] for a in datos_1.index))
PV_14_revisada = pv_acumulado(p1, datos_1, semana)
spi_contra_original = EV_contra_original / PV_14_original
spi_contra_revisada = EV_contra_revisada / PV_14_revisada

#| tbl-cap: "El SPI de la semana 14 según la línea base elegida"
#| label: tbl-spi
display(pd.DataFrame([
    ('contra la línea base original (solo alcance original)', round(PV_14_original, 1), round(EV_contra_original, 1), round(spi_contra_original, 3)),
    ('contra la línea base revisada (alcance vigente)', round(PV_14_revisada, 1), round(EV_contra_revisada, 1), round(spi_contra_revisada, 3)),
], columns=['medición', 'PV en la semana 14 (k€)', 'EV (k€)', 'SPI']).set_index('medición'))

# %%
Markdown(f'''**Respuesta:** medido contra la base **original**, un proyecto que ejecuta el plan revisado a la perfección luce SPI = {spi_contra_original:.2f} — «retrasado» — y lo lucirá hasta el final, castigando al equipo por un cambio que el cliente pidió y pagó. Contra la base **revisada**, SPI = {spi_contra_revisada:.2f}: mide lo que debe medir (la ejecución contra el compromiso vigente). La política correcta: **los cambios aprobados re-anclan la línea base** (alcance, plazo y BAC, que pasa de {directos_0:.0f} a {float(datos_1['BAC'].sum()):.0f} k€ de directos) — y se conservan tres registros: la base original, cada cambio aprobado con su precio y fecha, y la base vigente. Sin ese rastro, dentro de un año nadie podrá distinguir «el proyecto se desvió» de «el proyecto cambió», que es exactamente la diferencia entre un equipo malo y un cliente activo.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El precio justo de un cambio de alcance se calcula…', ['recalculando el proyecto entero con y sin el cambio: la diferencia (directos, indirectos y efecto de red) es el precio', 'sumando los costes directos de las actividades nuevas más el margen', 'como porcentaje del contrato original', 'por horas empleadas en el cambio'],
     'El efecto de red (semanas añadidas, actividades desplazadas) también cuesta dinero.'),
    ('Tras aprobar un cambio de alcance, el rendimiento del proyecto se mide contra…', ['la línea base revisada, conservando el registro de la original y de cada cambio', 'la línea base original, para no perder trazabilidad', 'ninguna: se suspende el valor ganado', 'la media de ambas'],
     'Medir contra la original convierte cada cambio del cliente en «retraso» del equipo.'),
    ('Que una actividad no modificada por el cambio se desplace en el calendario…', ['es efecto de red del cambio y forma parte de su coste', 'indica un error en la inserción del cambio', 'no tiene coste si su contenido no cambia', 'obliga a comprimirla'],
     'Equipos y medios están más tiempo en el proyecto: eso son indirectos del cambio.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_42.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 42 — el cambio de alcance'))
muestra_test(preguntas_test)
