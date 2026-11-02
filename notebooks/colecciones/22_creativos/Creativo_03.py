# ---
# title: Creativo 03
# subtitle: "dos proveedores, un dilema: VAN casi empatado, 6 semanas de red y el carbono a 300 €/t deciden"
# coleccion: 22_creativos
# variante: van-red-sostenibilidad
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
import networkx as nx
from scipy.stats import norm
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)

_aqui = os.path.abspath('.')
while _aqui != os.path.dirname(_aqui) and not os.path.isfile(os.path.join(_aqui, 'src', 'pmule.py')):
    _aqui = os.path.dirname(_aqui)
sys.path.append(os.path.join(_aqui, 'src'))
from pmule import (PredecessorTable, ProjectGraph, EarnedValue,
                   pinta_tikz, plot_cargas, plot_curvas_valor_ganado,
                   tanto_por_uno, ordena_rutas, muestra_test,
                   plural, lista_y, ordena_ruta, limpia_tabla, gantt_tramos_tikz)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
def van(flujos, tasa):
    '''Valor actual neto de una lista de flujos [F0, F1, …] a la tasa dada.'''
    return float(sum(f / (1 + tasa) ** t for t, f in enumerate(flujos)))


def tir(flujos):
    '''Tasa interna de rentabilidad: multiplicando el VAN por (1+r)^n, la TIR es x − 1
    para la raíz real x > 0 del polinomio de coeficientes [F0, F1, …, Fn].'''
    raices = np.roots(list(flujos))
    candidatas = [r.real - 1 for r in raices if abs(r.imag) < 1e-9 and 0 < r.real - 1 < 10]
    return min(candidatas)


def payback(flujos):
    '''Plazo de recuperación simple (años, con fracción lineal del último).'''
    acumulado = 0.0
    for t, f in enumerate(flujos[1:], start=1):
        if acumulado + f >= -flujos[0]:
            return t - 1 + (-flujos[0] - acumulado) / f
        acumulado += f
    return np.nan


def detalle_van(flujos, tasa):
    '''Cada término del VAN con los números sustituidos.'''
    terminos = [f'{f:g}' if t == 0 else f'{f:g}/1,{tasa * 100:02.0f}^{t} = {f / (1 + tasa) ** t:.1f}' for t, f in enumerate(flujos)]
    return ' + '.join(terminos).replace('+ -', '− ') + f' = {van(flujos, tasa):.1f}'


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
# Su empresa va a renovar una **línea de envasado** y tiene dos ofertas sobre la mesa. Las dos cumplen las especificaciones; difieren en precio, en rendimiento económico, en el plazo de montaje y en la huella de carbono de fabricación y transporte del equipo (declaración ambiental del proveedor):

# %%
#| tbl-cap: "Las dos ofertas"
#| label: tbl-ofertas
ofertas = pd.DataFrame({
    'inversión (k€)': [190, 150],
    'flujo año 1 (k€)': [70, 55],
    'flujo año 2 (k€)': [75, 62],
    'flujo año 3 (k€)': [80, 68],
    'flujo año 4 (k€)': [80, 72],
    'duración del montaje M (semanas)': [6, 12],
    'huella de carbono (t CO₂)': [90, 15],
}, index=['Alfa', 'Beta'])
ofertas

# %% [markdown]
# La instalación forma parte de un proyecto con más actividades (duraciones en semanas). La actividad **M** es el montaje de la línea, y su duración depende del proveedor elegido:

# %%
#| tbl-cap: "Actividades del proyecto de renovación"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                                   , predecessor, duration
    ('A'     , 'Ingeniería de detalle y permisos'           , '---'      , 2       ),
    ('B'     , 'Obra civil y acometidas'                    , 'A'        , 5       ),
    ('M'     , 'Montaje de la línea (según proveedor)'      , 'B'        , 6       ),
    ('C'     , 'Formación de los operadores'                , 'A'        , 3       ),
    ('D'     , 'Legalización y marcado'                     , 'M'        , 2       ),
    ('E'     , 'Validación del producto con clientes'       , 'M,C'      , 1       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# Mientras la línea nueva no está validada (es decir, hasta el final del proyecto), la empresa pierde un margen que se estima en **2,5 k€ por semana**. Para comparar ofertas, apruebe la simplificación de valorar ese efecto como un coste único a fecha de hoy: 2,5 k€ por cada semana de diferencia en la duración del proyecto respecto a la oferta más rápida.
#
# La tasa de descuento de la empresa es del **8 %**. La política de sostenibilidad corporativa fija un **precio sombra del carbono de 300 €/t CO₂** para las decisiones de inversión.

# %% [markdown]
# ## Criterio de referencia
#
# - **Decisión financiera:** entre proyectos alternativos del mismo riesgo se elige por **VAN** (la TIR y el payback informan, pero no deciden: la TIR ordena mal cuando las escalas difieren y el payback ignora lo que pasa después de recuperar).
# - **Externalidad internalizada:** cuando la organización ha fijado un precio para una externalidad (precio sombra del carbono), la decisión se toma por el **valor total**: VAN financiero menos la externalidad valorada a ese precio.

# %%
pregunta_1 = "1. Calcule VAN, TIR y payback de cada oferta con los flujos de la tabla. ¿Hay un ganador claro por criterios financieros puros? ¿Qué criterio manda si discrepan?  "
pregunta_2 = "2. Calcule la duración del proyecto con cada proveedor (red de actividades) y el coste de oportunidad del más lento. Corrija el VAN de cada oferta con ese coste. ¿Cambia el ganador?  "
pregunta_3 = "3. Incorpore la huella de carbono al precio sombra de la política. ¿Cuál es ahora la oferta de mayor valor total? Resuma en una tabla cómo ha cambiado el ganador con cada criterio añadido.  "
pregunta_4 = "4. El director comercial propone 'usar el precio de los créditos de compensación (8 €/t), que para eso existen'. ¿Cambia eso la decisión? Justifique con el criterio de referencia.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
tasa, margen_semana, precio_sombra, precio_creditos = 0.08, 2.5, 300, 8
datos_proyecto = datos_enunciado.copy()
prelaciones = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor')
proyecto = prelaciones.create_project()
flujos = {p: [-ofertas.loc[p, 'inversión (k€)']] + [ofertas.loc[p, f'flujo año {t} (k€)'] for t in range(1, 5)] for p in ofertas.index}

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "VAN, TIR y payback de cada oferta"
#| label: tbl-financiero
financiero = pd.DataFrame({p: {'VAN al 8 % (k€)': van(flujos[p], tasa),
                               'TIR (%)': tir(flujos[p]) * 100,
                               'payback (años)': payback(flujos[p])} for p in ofertas.index}).T
display(financiero.round(2))

# %%
lider_van = financiero['VAN al 8 % (k€)'].idxmax()
lider_tir = financiero['TIR (%)'].idxmax()
lider_pb = financiero['payback (años)'].idxmin()
Markdown(f'''Los VAN, término a término:

- Alfa: {detalle_van(flujos['Alfa'], tasa)} k€;
- Beta: {detalle_van(flujos['Beta'], tasa)} k€.

**Respuesta:** por VAN gana **{lider_van}** por solo {abs(financiero['VAN al 8 % (k€)']['Alfa'] - financiero['VAN al 8 % (k€)']['Beta']):.1f} k€ — un empate técnico; la TIR favorece a **{lider_tir}** (invierte menos para un VAN parecido) y el payback a **{lider_pb}**. No hay un ganador claro: cuando los criterios discrepan manda el **VAN**, pero con una diferencia tan pequeña la decisión real la darán los apartados siguientes.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
duraciones = {}
for p in ofertas.index:
    d = datos_proyecto['duration'].copy()
    d['M'] = int(ofertas.loc[p, 'duración del montaje M (semanas)'])
    duraciones[p] = d

# %%
#| fig-cap: "Gantt del proyecto con el proveedor Alfa (M = 6 semanas)"
#| label: fig-ganttAlfa
_d = datos_proyecto.copy(); _d['duration'] = duraciones['Alfa']
_g, _dibujo = proyecto.gantt(_d, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
#| fig-cap: "Gantt del proyecto con el proveedor Beta (M = 12 semanas)"
#| label: fig-ganttBeta
_d = datos_proyecto.copy(); _d['duration'] = duraciones['Beta']
_g, _dibujo = proyecto.gantt(_d, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
dur = {p: int(proyecto.duration(duraciones[p])) for p in ofertas.index}
mas_rapida = min(dur, key=dur.get)
retraso = {p: dur[p] - dur[mas_rapida] for p in ofertas.index}
coste_retraso = {p: retraso[p] * margen_semana for p in ofertas.index}
van_corr = {p: van(flujos[p], tasa) - coste_retraso[p] for p in ofertas.index}
lider_2 = max(van_corr, key=van_corr.get)

#| tbl-cap: "Duración, coste de oportunidad y VAN corregido"
#| label: tbl-vanCorregido
tabla_2 = pd.DataFrame({p: {'duración del proyecto (semanas)': dur[p],
                            'camino crítico': criticas_txt(proyecto, duraciones[p]),
                            'semanas de más': retraso[p],
                            'coste de oportunidad (k€)': coste_retraso[p],
                            'VAN corregido (k€)': van_corr[p]} for p in ofertas.index}).T
display(tabla_2)

# %%
Markdown(f'''Con Alfa el proyecto dura **{dur['Alfa']} semanas** y con Beta **{dur['Beta']}**: la oferta lenta añade {retraso[max(retraso, key=retraso.get)]} semanas de camino crítico, que al margen de {margen_semana} k€/semana valen {coste_retraso[max(retraso, key=retraso.get)]:.1f} k€.

**Respuesta:** el VAN corregido es {van_corr['Alfa']:.1f} k€ (Alfa) frente a {van_corr['Beta']:.1f} k€ (Beta): **el ganador {'cambia' if lider_2 != lider_van else 'se confirma'}: {lider_2}**. El plazo del montaje no estaba en los flujos de caja, pero la red lo convierte en dinero: elegir proveedor también es una decisión de cronograma.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
carbono = {p: float(ofertas.loc[p, 'huella de carbono (t CO₂)']) for p in ofertas.index}
coste_carbono = {p: carbono[p] * precio_sombra / 1000 for p in ofertas.index}
valor_total = {p: van_corr[p] - coste_carbono[p] for p in ofertas.index}
lider_3 = max(valor_total, key=valor_total.get)

#| tbl-cap: "El ganador con cada criterio acumulado"
#| label: tbl-resumen
resumen = pd.DataFrame({p: {'1. VAN financiero (k€)': van(flujos[p], tasa),
                            '2. − coste de oportunidad del plazo (k€)': van_corr[p],
                            '3. − carbono a 300 €/t (k€)': valor_total[p]} for p in ofertas.index}).T
resumen['carbono (k€)'] = pd.Series(coste_carbono)
display(resumen.round(1))

# %%
Markdown(f'''El carbono al precio sombra vale {carbono['Alfa']:.0f} × {precio_sombra}/1000 = **{coste_carbono['Alfa']:.1f} k€** para Alfa y {carbono['Beta']:.0f} × {precio_sombra}/1000 = **{coste_carbono['Beta']:.1f} k€** para Beta.

**Respuesta:** el valor total es {valor_total['Alfa']:.1f} k€ (Alfa) frente a {valor_total['Beta']:.1f} k€ (Beta): gana **{lider_3}**. La tabla resume el vaivén: el VAN puro daba un empate con ligera ventaja de {lider_van}; el plazo (red) inclinaba la balanza hacia {lider_2}; el carbono al precio de la política la inclina definitivamente hacia **{lider_3}**. Ninguna técnica por separado da la respuesta: la decisión correcta exige las tres cuentas.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
ahorro_creditos = (carbono['Alfa'] - carbono['Beta']) * precio_creditos / 1000
Markdown(f'''Con créditos a {precio_creditos} €/t, «neutralizar» la diferencia de huella ({carbono['Alfa'] - carbono['Beta']:.0f} t) costaría solo {ahorro_creditos:.2f} k€, y el ganador volvería a ser el del apartado 2. Pero el criterio de referencia es claro: **el precio de la externalidad lo fija la política de la organización ({precio_sombra} €/t), no el mercado de compensaciones**. Si cada decisor pudiera sustituir el precio sombra por el precio que le conviene, la política no restringiría ninguna decisión y no sería una política. Comprar créditos no reduce las emisiones de la alternativa elegida: las compensa, que es el escalón más bajo de la jerarquía de respuesta.

**Respuesta:** no cambia la decisión: el valor total se calcula al precio sombra ({precio_sombra} €/t) y gana **{lider_3}**. La propuesta del director comercial sustituye el precio de la política por el precio del mercado voluntario, y eso vacía la política de contenido.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Cuando VAN y TIR ordenan distinto dos proyectos alternativos, se decide por…', ['el VAN', 'la TIR', 'el payback', 'la media de ambos'],
     'La TIR ordena mal con escalas de inversión distintas; el VAN mide valor creado.'),
    ('El plazo de montaje de un equipo afecta a la decisión de compra…', ['a través de la red: las semanas de camino crítico añadidas tienen coste de oportunidad', 'solo si aparece en los flujos de caja del proveedor', 'no afecta: plazo y dinero son criterios independientes', 'solo si hay penalizaciones contractuales'],
     'La red convierte el plazo en dinero: semanas añadidas al camino crítico son margen perdido.'),
    ('Con un precio sombra del carbono fijado por la organización, comparar alternativas usando el precio de los créditos de compensación es…', ['sustituir el precio de la política por el que conviene, y vacía la política', 'correcto si los créditos son certificados', 'obligatorio por prudencia financiera', 'equivalente, porque ambos monetizan el carbono'],
     'La externalidad se valora al precio que fija la política, no al del mercado voluntario.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_03.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 03 — dos proveedores, un dilema'))
muestra_test(preguntas_test)
