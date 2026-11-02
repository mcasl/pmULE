# ---
# title: Creativo 09
# subtitle: "rescatar el proyecto a mitad de camino: CPI 0.88, red restante, crashing contra fast-tracking con riesgo"
# coleccion: 22_creativos
# variante: rescate-integrador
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
                   pinta_tikz, plot_curvas_valor_ganado, tanto_por_uno, muestra_test, display_normal_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla, gantt_tramos_tikz)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
def detalle_valor_ganado(datos_vg, calendario, semana):
    """PV, EV y AC actividad a actividad en el punto de control."""
    filas = {}
    for a, fila in datos_vg.iterrows():
        es, dur = int(calendario.loc[a, 'inicio_mas_temprano']), int(calendario.loc[a, 'duracion'])
        frac = min(max(semana - es, 0), dur) / dur
        filas[a] = {'BAC': float(fila['BAC']), 'planificado hasta la semana': f'{min(max(semana - es, 0), dur)} de {dur}',
                    'PV = BAC·fracción': f'{fila["BAC"]:.0f}·{frac:.2f} = {fila["BAC"] * frac:.1f}',
                    'realizado (%)': int(fila['performed']),
                    'EV = BAC·%': f'{fila["BAC"]:.0f}·{fila["performed"] / 100:.2f} = {fila["BAC"] * fila["performed"] / 100:.1f}',
                    'AC': float(fila['AC']), 'PV_i': fila['BAC'] * frac, 'EV_i': fila['BAC'] * fila['performed'] / 100}
    return pd.DataFrame(filas).T


def criticas_txt(proyecto, duraciones):
    cal = proyecto.calendar(duraciones)
    return ' / '.join('–'.join(ordena_ruta(list(r), cal)) for r in proyecto.critical_path(duraciones).values())


def retraso_esperado(media, sigma, plazo):
    '''E[máx(0, T − plazo)] con T ~ N(media, σ).'''
    z = (plazo - media) / sigma
    return float((media - plazo) * norm.cdf(-z) + sigma * norm.pdf(z))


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
# Al director de proyecto anterior lo han apartado y usted hereda, en la **semana 12**, la implantación de una **línea de inspección automática**. El plazo contractual es la **semana 22**, con penalización de **8 k€ por semana** de retraso. Esto es lo que encuentra sobre la mesa.
#
# **El plan original** (duraciones en semanas, presupuesto por actividad en k€):

# %%
#| tbl-cap: "Plan original"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                      , predecessor, duration, BAC
    ('A'     , 'Ingeniería de detalle'         , '---'      , 4       , 40 ),
    ('B'     , 'Obra civil y bancadas'         , 'A'        , 4       , 60 ),
    ('C'     , 'Compra de equipos'             , 'A'        , 6       , 120),
    ('D'     , 'Montaje mecánico'              , 'B,C'      , 5       , 80 ),
    ('E'     , 'Automatización y software'     , 'C'        , 4       , 60 ),
    ('F'     , 'Integración y pruebas'         , 'D,E'      , 4       , 50 ),
    ('G'     , 'Formación de operadores'       , 'E'        , 2       , 20 ),
    ('H'     , 'Aceptación y entrega'          , 'F,G'      , 2       , 30 ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'BAC']).set_index('activity')
datos_enunciado

# %% [markdown]
# **El punto de control de la semana 12** (semanas trabajadas, coste real, porcentaje realizado):

# %%
#| tbl-cap: "Punto de control (final de la semana 12)"
#| label: tbl-seguimiento
seguimiento = pd.DataFrame([
#  activity, actual_duration, AC , performed
    ('A'     , 4              , 45 , 100      ),
    ('B'     , 5              , 70 , 100      ),
    ('C'     , 7              , 135, 100      ),
    ('D'     , 1              , 14 , 15       ),
    ('E'     , 1              , 13 , 20       ),
    ('F'     , 0              , 0  , 0        ),
    ('G'     , 0              , 0  , 0        ),
    ('H'     , 0              , 0  , 0        ),
], columns=['activity', 'actual_duration', 'AC', 'performed']).set_index('activity')
seguimiento

# %% [markdown]
# **Las re-estimaciones del equipo** para el trabajo que queda desde la semana 12 (duraciones restantes, con su desviación típica):

# %%
#| tbl-cap: "Trabajo restante desde la semana 12"
#| label: tbl-restante
restante = pd.DataFrame([
#  activity, predecessor, duration, sd
    ('D'     , '---'      , 6       , 1.0),
    ('E'     , '---'      , 3       , 0.5),
    ('F'     , 'D,E'      , 4       , 0.8),
    ('G'     , 'E'        , 2       , 0.3),
    ('H'     , 'F,G'      , 2       , 0.4),
], columns=['activity', 'predecessor', 'duration', 'sd']).set_index('activity')
restante

# %% [markdown]
# **El registro de riesgos**, tal como lo dejó su predecesor:
#
# | riesgo | probabilidad | impacto |
# |---|---|---|
# | R1: retrabajo en la integración **si F se solapa con el montaje** | 35 % | +2 semanas en F |
# | R2: retención de los equipos en aduana | — | ya materializado (explica el retraso de C) |
# | R3: indisponibilidad del cliente en la aceptación | 20 % | +1 semana en H (afecta igual a cualquier plan) |
#
# **Las dos palancas disponibles:** el contratista puede **acortar D hasta en 2 semanas a 4 k€/semana** (*crashing*); o bien puede **solaparse F con D** empezando la integración cuando a D le queden 2 semanas (*fast-tracking*), sin coste directo pero activando el riesgo R1.

# %%
pregunta_1 = "1. Diagnóstico: calcule EV, PV, AC, CPI y SPI en la semana 12 y resuma el estado en dos frases.  "
pregunta_2 = "2. Pronóstico de plazo: con la red del trabajo restante, ¿en qué semana termina el proyecto si no se hace nada y qué penalización supone? ¿Y el pronóstico de coste final (EAC manteniendo el CPI)?  "
pregunta_3 = "3. Compare las dos palancas por coste total esperado (coste directo + penalización esperada, usando el riesgo R1 para el fast-tracking): plan 0 (no hacer nada), plan A (crashing de D, 2 semanas) y plan B (fast-tracking F‖D). Criterio: mínimo coste total esperado.  "
pregunta_4 = "4. Añada la incertidumbre de las duraciones (desviaciones típicas de la tabla): recalcule el coste total esperado de cada plan con la distribución normal del camino crítico (para el plan B, como mezcla de los escenarios con y sin retrabajo). ¿Se mantiene la recomendación? ¿Qué plan es más robusto (menor dispersión de resultados)?  "
pregunta_5 = "5. Redacte la recomendación al comité en tres frases: plan elegido, coste y plazo esperados, y el riesgo que el comité debe aceptar a cambio.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
plazo, pen = 22, 8
semana_control = 12
p_retrabajo, impacto_retrabajo = 0.35, 2
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario_plan = proyecto.calendar(datos_proyecto['duration'])

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "PV, EV y AC actividad a actividad en la semana 12"
#| label: tbl-detalleVG
datos_vg = pd.concat([datos_proyecto, seguimiento], axis=1)
detalle_vg = detalle_valor_ganado(datos_vg, calendario_plan, semana_control)
display(detalle_vg[['BAC', 'planificado hasta la semana', 'PV = BAC·fracción', 'realizado (%)', 'EV = BAC·%', 'AC']])

PV = float(detalle_vg['PV_i'].sum()); EV = float(detalle_vg['EV_i'].sum())
AC = float(datos_vg['AC'].sum()); BAC = float(datos_vg['BAC'].sum())
CPI, SPI = EV / AC, EV / PV

# %%
Markdown(f'''**Respuesta:** PV = **{PV:.0f}**, EV = **{EV:.0f}**, AC = **{AC:.0f} k€** → CPI = {EV:.0f}/{AC:.0f} = **{CPI:.3f}** y SPI = {EV:.0f}/{PV:.0f} = **{SPI:.3f}**. El proyecto llega a la semana 12 **retrasado** (ha producido el {pct(EV / BAC)} del valor frente al {pct(PV / BAC)} previsto, sobre todo por la aduana de C) y **caro** (cada euro gastado ha producido {CPI:.2f} € de valor). El rescate tiene dos frentes: el plazo, que se gestiona con la red restante, y el coste, que ya solo puede contenerse.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
p_rest = PredecessorTable.from_dataframe_of_strings(restante, activity='activity', predecessor='predecessor').create_project()
dur_rest = int(p_rest.duration(restante['duration']))
fin_0 = semana_control + dur_rest
EAC = BAC / CPI

# %%
#| fig-cap: "Red del trabajo restante desde la semana 12"
#| label: fig-pertRestante
p_rest.display_pert_pasos(restante['duration'])

# %%
#| fig-cap: "Gantt del trabajo restante (semanas contadas desde la 12)"
#| label: fig-ganttRestante
_g, _dibujo = p_rest.gantt(restante, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''**Respuesta:** la red restante dura **{dur_rest} semanas** (camino crítico {criticas_txt(p_rest, restante['duration'])}), de modo que sin actuar el proyecto termina en la semana 12 + {dur_rest} = **{fin_0}**: {plural(fin_0 - plazo, 'semana')} tarde y {pen * (fin_0 - plazo)} k€ de penalización. El pronóstico de coste manteniendo el CPI es EAC = BAC/CPI = {BAC:.0f}/{CPI:.3f} = **{EAC:.0f} k€** ({EAC - BAC:.0f} k€ de sobrecoste), al que habría que sumar la penalización. Nótese que el pronóstico de plazo sale de la **red**, no del SPI: con la mitad del proyecto ejecutada, el SPI mezcla el pasado con lo irrelevante; la red restante es la verdad.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
# Plan A: crashing de D en 2 semanas (4 k€/semana)
d_A = restante['duration'].copy(); d_A['D'] -= 2
fin_A = semana_control + int(p_rest.duration(d_A))
coste_A = 2 * 4
# Plan B: fast-tracking, F solapa con las 2 últimas semanas de D (equivale a adelantar F 2 semanas)
d_B = restante['duration'].copy(); d_B['D'] -= 2        # a efectos de red, D deja paso a F 2 semanas antes
fin_B_bien = semana_control + int(p_rest.duration(d_B))
d_B_mal = d_B.copy(); d_B_mal['F'] += impacto_retrabajo
fin_B_mal = semana_control + int(p_rest.duration(d_B_mal))

#| tbl-cap: "Los tres planes, en determinista con el riesgo R1"
#| label: tbl-planes
planes = pd.DataFrame([
    ('plan 0: no hacer nada', fin_0, 0, pen * max(0, fin_0 - plazo), pen * max(0, fin_0 - plazo)),
    ('plan A: crashing de D (−2 sem, 8 k€)', fin_A, coste_A, pen * max(0, fin_A - plazo), coste_A + pen * max(0, fin_A - plazo)),
    (f'plan B: fast-tracking F‖D (riesgo {p_retrabajo:.0%})',
     fin_B_bien, 0,
     round((1 - p_retrabajo) * pen * max(0, fin_B_bien - plazo) + p_retrabajo * pen * max(0, fin_B_mal - plazo), 2),
     round((1 - p_retrabajo) * pen * max(0, fin_B_bien - plazo) + p_retrabajo * pen * max(0, fin_B_mal - plazo), 2)),
], columns=['plan', 'fin (escenario base)', 'coste directo (k€)', 'penalización esperada (k€)', 'coste total esperado (k€)']).set_index('plan')
display(planes)

# %%
mejor_plan = planes['coste total esperado (k€)'].idxmin()
Markdown(f'''El plan B sale bien con probabilidad {1 - p_retrabajo:.2f} (fin en la semana {fin_B_bien}, sin penalización) y mal con {p_retrabajo:.2f} (retrabajo: fin en la {fin_B_mal}, penalización {pen * max(0, fin_B_mal - plazo)} k€): penalización esperada = {1 - p_retrabajo:.2f}·{pen * max(0, fin_B_bien - plazo)} + {p_retrabajo:.2f}·{pen * max(0, fin_B_mal - plazo)} = **{float(planes.iloc[2]['penalización esperada (k€)']):.2f} k€**.

**Respuesta:** por coste total esperado gana **{mejor_plan}** ({planes['coste total esperado (k€)'].min():.2f} k€, frente a {'; '.join(f"{v:.2f}" for v in planes['coste total esperado (k€)'].drop(mejor_plan))}). El riesgo R3 (cliente en la aceptación) afecta por igual a los tres planes y no cambia la comparación.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
def mu_sigma(d):
    R = p_rest.path_matrix(dummies=False)
    L = R @ d.reindex(R.columns)
    V = R @ (restante['sd'].reindex(R.columns) ** 2)
    return semana_control + float(L.max()), float(np.sqrt(V[L == L.max()].max()))

mu0, s0 = mu_sigma(restante['duration'])
muA, sA = mu_sigma(d_A)
muB1, sB1 = mu_sigma(d_B)
muB2, sB2 = mu_sigma(d_B_mal)

pen_0 = pen * retraso_esperado(mu0, s0, plazo)
pen_A = pen * retraso_esperado(muA, sA, plazo)
pen_B = pen * ((1 - p_retrabajo) * retraso_esperado(muB1, sB1, plazo) + p_retrabajo * retraso_esperado(muB2, sB2, plazo))
var_B = (1 - p_retrabajo) * (sB1 ** 2 + muB1 ** 2) + p_retrabajo * (sB2 ** 2 + muB2 ** 2) - ((1 - p_retrabajo) * muB1 + p_retrabajo * muB2) ** 2

#| tbl-cap: "Coste total esperado con incertidumbre"
#| label: tbl-planesProb
planes_prob = pd.DataFrame([
    ('plan 0', mu0, s0, round(pen_0, 2), 0, round(pen_0, 2)),
    ('plan A', muA, sA, round(pen_A, 2), coste_A, round(coste_A + pen_A, 2)),
    ('plan B', round((1 - p_retrabajo) * muB1 + p_retrabajo * muB2, 2), round(np.sqrt(var_B), 2), round(pen_B, 2), 0, round(pen_B, 2)),
], columns=['plan', 'fin medio', 'σ del fin', 'penalización esperada (k€)', 'coste directo (k€)', 'coste total esperado (k€)']).set_index('plan')
display(planes_prob)

# %%
mejor_prob = planes_prob['coste total esperado (k€)'].idxmin()
robusto = planes_prob['σ del fin'].astype(float).idxmin()
Markdown(f'''La incertidumbre encarece a todos (también se puede llegar tarde con media {muA:.0f}), pero no por igual: el plan B suma a la varianza de las duraciones la varianza **del riesgo discreto** (dos escenarios separados {impacto_retrabajo} semanas), y por eso su σ ({planes_prob.loc['plan B', 'σ del fin']}) es la mayor.

**Respuesta:** por coste total esperado {'se mantiene la recomendación: ' + mejor_prob if mejor_prob == 'plan B' else 'la recomendación cambia a ' + mejor_prob} ({planes_prob['coste total esperado (k€)'].min():.2f} k€). El plan más **robusto** es **{robusto}** (menor dispersión del resultado): si el comité tiene poca tolerancia al riesgo —por ejemplo, si una entrega más allá de la semana {plazo + 2} tuviera consecuencias contractuales graves— pagaría con gusto la diferencia entre ambos como prima de seguro.''')

# %% [markdown]
# ## Apartado 5

# %%
display(Markdown(pregunta_5))

# %%
Markdown(f'''**Respuesta (recomendación al comité):** propongo el **{mejor_prob}** — {'solapar la integración con el final del montaje' if mejor_prob == 'plan B' else 'acelerar el montaje pagando el crashing'} —, con fin esperado en la semana {planes_prob.loc[mejor_prob, 'fin medio']:.1f} y coste total esperado de {planes_prob.loc[mejor_prob, 'coste total esperado (k€)']:.1f} k€ en plazos, dentro de un coste final del proyecto del orden de {EAC:.0f} k€. A cambio, el comité debe aceptar explícitamente el riesgo de retrabajo en la integración ({p_retrabajo:.0%}, +{impacto_retrabajo} semanas si ocurre): si prefiere no correrlo, el plan A cuesta {abs(planes_prob['coste total esperado (k€)']['plan A'] - planes_prob['coste total esperado (k€)'][mejor_prob]):.1f} k€ más en esperanza pero acota el resultado. La decisión sobre el apetito de riesgo es del comité; la cuantificación, nuestra.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('A mitad de proyecto, el mejor pronóstico del plazo sale de…', ['la red del trabajo restante, re-estimada', 'el SPI acumulado', 'la duración original más el retraso actual', 'el CPI'],
     'El SPI mezcla pasado e irrelevante; la red restante es el estado real del trabajo pendiente.'),
    ('El fast-tracking se diferencia del crashing en que…', ['no cuesta dinero directo pero introduce riesgo de retrabajo', 'siempre es más caro', 'no afecta al camino crítico', 'requiere más recursos externos'],
     'Solapar es gratis pero arriesgado; acelerar es seguro pero se paga.'),
    ('Entre dos planes con parecido coste esperado, el más robusto es…', ['el de menor dispersión del resultado', 'el de menor coste directo', 'el de media más baja', 'el que evita penalizaciones en el escenario base'],
     'La robustez se mide en la varianza del resultado, y se paga como una prima de seguro.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_09.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 09 — rescatar el proyecto a mitad de camino'))
muestra_test(preguntas_test)
