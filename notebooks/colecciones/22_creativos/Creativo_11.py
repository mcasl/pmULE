# ---
# title: Creativo 11
# subtitle: "milestone en peligro: el proyecto va bien, el hito va mal; holguras locales y un trasvase de recursos"
# coleccion: 22_creativos
# variante: holguras-hito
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


def ancestros_de(prelaciones, objetivo):
    """Conjunto de actividades de las que depende (directa o indirectamente) una actividad."""
    pred = prelaciones.immediate_predecessor
    pendientes, vistos = list(pred[objetivo]), set()
    while pendientes:
        x = pendientes.pop()
        if x in vistos:
            continue
        vistos.add(x)
        pendientes.extend(pred[x])
    return vistos


def holguras_hito(proyecto, prelaciones, duraciones, hito, fecha_hito):
    """Holgura de cada antecesora del hito respecto a la fecha del hito: LS_hito − ES."""
    cal = proyecto.calendar(duraciones)
    subred = sorted(ancestros_de(prelaciones, hito) | {hito})
    pred = prelaciones.immediate_predecessor
    LF = {hito: float(fecha_hito)}
    LS = {hito: float(fecha_hito) - float(duraciones[hito])}
    pendientes = sorted(subred, key=lambda a: -float(cal.loc[a, 'fin_mas_temprano']))
    for a in pendientes:
        if a == hito:
            continue
        sucesores_en_subred = [s for s in subred if a in pred[s]]
        LF[a] = min(LS[s] for s in sucesores_en_subred)
        LS[a] = LF[a] - float(duraciones[a])
    filas = {a: {'ES': int(cal.loc[a, 'inicio_mas_temprano']),
                 'holgura respecto al proyecto': int(cal.loc[a, 'H_total']),
                 'LS respecto al hito': int(LS[a]),
                 'holgura respecto al hito': int(LS[a] - cal.loc[a, 'inicio_mas_temprano'])} for a in subred}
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
# En un proyecto de **desarrollo de una máquina especial**, el contrato incluye un **hito de pago intermedio**: al terminar la actividad **E (prototipo validado)**, que debe producirse **no más tarde del final de la semana 9**, el cliente abona el 40 % del precio. La tesorería de la empresa cuenta con ese cobro.

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                       , predecessor, duration
    ('A'     , 'Especificación y diseño'        , '---'      , 2       ),
    ('B'     , 'Compras de componentes estándar', 'A'        , 3       ),
    ('C'     , 'Fabricación del cabezal'        , 'A'        , 6       ),
    ('D'     , 'Montaje del bastidor'           , 'B'        , 2       ),
    ('E'     , 'Prototipo validado (HITO de pago)', 'C,D'    , 1       ),
    ('F'     , 'Industrialización'              , 'D'        , 5       ),
    ('G'     , 'Documentación y certificación'  , 'E'        , 2       ),
    ('K'     , 'Desarrollo del software de control', 'A'     , 11      ),
    ('H'     , 'Entrega de la serie inicial'    , 'F,G,K'   , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %%
pregunta_1 = "1. Calcule el calendario, el camino crítico y las holguras totales. ¿En qué semana termina E como pronto? ¿Se cumple el hito de la semana 9? ¿Es E crítica para el proyecto?  "
pregunta_2 = "2. Defina y calcule la holgura **respecto al hito** de todas las actividades de las que depende E (propague hacia atrás desde la semana 9, no desde el final del proyecto). Compárela en una tabla con la holgura respecto al proyecto. ¿Qué actividades tienen mucha holgura de proyecto y ninguna de hito?  "
pregunta_3 = "3. El taller avisa de que la fabricación del cabezal (C) necesitará una semana más (7 en vez de 6). ¿Qué le pasa a la fecha final del proyecto? ¿Y al hito? ¿Por qué el cuadro de mando clásico (camino crítico y holguras totales) no habría dado ninguna alarma?  "
pregunta_4 = "4. Propuesta de rescate: trasladar un técnico de la industrialización (F) al cabezal (C), lo que acorta C en 1 semana y alarga F en 1. Compruebe con la red modificada si se recupera el hito y si la fecha final resiste. Enuncie la condición general para que un trasvase así funcione.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
fecha_hito, hito = 9, 'E'
datos_proyecto = datos_enunciado.copy()
prelaciones = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor')
proyecto = prelaciones.create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion = int(proyecto.duration(datos_proyecto['duration']))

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
EF_E = int(calendario.loc['E', 'fin_mas_temprano'])
H_E = int(calendario.loc['E', 'H_total'])
Markdown(f'''**Respuesta:** el proyecto dura **{duracion} semanas** con camino crítico **{criticas_txt(proyecto, datos_proyecto['duration'])}**. E termina como pronto en la semana **{EF_E}**, justo a tiempo para el hito de la semana {fecha_hito}, y tiene una holgura total de **{plural(H_E, 'semana')}** respecto al proyecto: **no es crítica** para la fecha final. Esa combinación —hito al límite, actividad "no crítica"— es exactamente la trampa de este proyecto.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %% [markdown]
# La holgura **respecto al hito** se calcula igual que la holgura total, pero propagando los tiempos tardíos hacia atrás **desde la fecha del hito** y solo por la subred de la que el hito depende (sus ancestros). Mide cuánto puede retrasarse cada actividad sin incumplir el hito, igual que la holgura total mide cuánto sin retrasar el proyecto:

# %%
#| tbl-cap: "Holgura respecto al proyecto frente a holgura respecto al hito (subred de E)"
#| label: tbl-holgurasHito
tabla_hito = holguras_hito(proyecto, prelaciones, datos_proyecto['duration'], hito, fecha_hito)
display(tabla_hito)

# %%
dobles = tabla_hito[(tabla_hito['holgura respecto al proyecto'] > 0) & (tabla_hito['holgura respecto al hito'] <= 0)]
Markdown(f'''**Respuesta:** {lista_y(list(dobles.index)) if len(dobles) else 'ninguna actividad'} {'tienen' if len(dobles) > 1 else 'tiene'} holgura de proyecto pero **ninguna de hito**: para la fecha final pueden retrasarse, para el cobro de la semana {fecha_hito} no pueden perder ni un día. Un cronograma con hitos de pago necesita **dos juegos de holguras**: uno por cada fecha comprometida. La holgura total clásica responde a una sola pregunta (¿retraso el final?) y los contratos suelen hacer varias.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
d_retraso = datos_proyecto['duration'].copy()
d_retraso['C'] += 1
duracion_retraso = int(proyecto.duration(d_retraso))
cal_retraso = proyecto.calendar(d_retraso)
EF_E_retraso = int(cal_retraso.loc['E', 'fin_mas_temprano'])

# %%
#| fig-cap: "Gantt con C retrasada una semana"
#| label: fig-ganttRetraso
_d = datos_proyecto.copy(); _d['duration'] = d_retraso
_g, _dibujo = proyecto.gantt(_d, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''**Respuesta:** con C en 7 semanas la fecha final {'no se mueve: sigue en la semana ' + str(duracion_retraso) if duracion_retraso == duracion else f'pasa a {duracion_retraso}'} (la holgura de la cadena de E la absorbe), pero E termina ahora en la semana **{EF_E_retraso} &gt; {fecha_hito}**: el hito se incumple y el cobro del 40 % se retrasa. El cuadro de mando clásico no da ninguna alarma porque todas sus luces miran a la fecha final: C {'sigue sin ser' if duracion_retraso == duracion else 'es'} crítica y su holgura total sigue siendo {'positiva' if int(cal_retraso.loc['C', 'H_total']) > 0 else 'nula'}. El proyecto está «verde» mientras la tesorería pierde el cobro: dos fechas comprometidas, un solo juego de holguras.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
d_rescate = d_retraso.copy()
d_rescate['C'] -= 1      # el técnico trasladado recupera la semana de C
d_rescate['F'] += 1      # a costa de alargar la industrialización
duracion_rescate = int(proyecto.duration(d_rescate))
cal_rescate = proyecto.calendar(d_rescate)
EF_E_rescate = int(cal_rescate.loc['E', 'fin_mas_temprano'])
H_F = int(calendario.loc['F', 'H_total'])

# %%
#| tbl-cap: "Los tres escenarios"
#| label: tbl-escenarios
escenarios = pd.DataFrame([
    ('plan original', duracion, EF_E, '✓'),
    ('C se retrasa a 7', duracion_retraso, EF_E_retraso, '✓' if EF_E_retraso <= fecha_hito else '✗'),
    ('rescate: C→6 a costa de F→6', duracion_rescate, EF_E_rescate, '✓' if EF_E_rescate <= fecha_hito else '✗'),
], columns=['escenario', 'fin del proyecto', 'fin de E', f'hito (semana {fecha_hito})']).set_index('escenario')
display(escenarios)

# %%
Markdown(f'''**Respuesta:** con el trasvase, E vuelve a terminar en la semana **{EF_E_rescate}** ({'hito recuperado' if EF_E_rescate <= fecha_hito else 'el hito sigue perdido'}) y el proyecto termina en la semana **{duracion_rescate}** ({'la fecha final resiste' if duracion_rescate <= duracion else 'la fecha final se rompe'}): F tenía {plural(H_F, 'semana')} de holgura total y la semana añadida {'cabe en ella' if duracion_rescate <= duracion else 'no cabe en ella'}.

La condición general de un trasvase de recursos al servicio de un hito: la actividad **donante** debe (1) estar **fuera de la subred del hito** (que empeorarla no retrase al propio hito) y (2) tener **holgura total suficiente** para absorber su alargamiento sin tocar la fecha final. F cumple las dos: no es ancestra de E y le sobra holgura. Trasvasar desde B o D —dentro de la subred— habría sido pan para hoy y hambre para el hito.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La holgura de una actividad respecto a un hito intermedio se calcula…', ['propagando los tiempos tardíos hacia atrás desde la fecha del hito, por la subred de sus ancestros', 'restando la holgura total al camino crítico', 'como la holgura total de la actividad menos la del hito', 'solo para las actividades críticas'],
     'Cada fecha comprometida genera su propio juego de tiempos tardíos y holguras.'),
    ('Un proyecto puede estar «verde» en el cuadro de mando clásico y aun así…', ['incumplir un hito intermedio, porque las holguras totales solo vigilan la fecha final', 'tener el camino crítico mal calculado', 'tener CPI menor que 1', 'nada: verde significa que todo va bien'],
     'Las holguras clásicas responden una sola pregunta; los contratos hacen varias.'),
    ('Para rescatar un hito trasladando recursos, la actividad donante debe…', ['estar fuera de la subred del hito y tener holgura que absorba su alargamiento', 'ser crítica, para que el esfuerzo cuente', 'ser predecesora del hito', 'tener la mayor duración del proyecto'],
     'Donar desde dentro de la subred retrasa al propio hito; sin holgura, rompe la fecha final.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_11.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 11 — milestone en peligro'))
muestra_test(preguntas_test)
