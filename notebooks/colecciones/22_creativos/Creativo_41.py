# ---
# title: Creativo 41
# subtitle: "comprar antes de diseñar: el pedido de larga entrega, el riesgo de cambio y el último momento responsable"
# coleccion: 22_creativos
# variante: compras-lead-time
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
# Proyecto de **nueva línea de esterilización** para una planta alimentaria. El plan de actividades (semanas):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                        , predecessor, duration
    ('A'     , 'Diseño de detalle del proceso'   , '---'      , 10      ),
    ('B'     , 'Obra civil y acometidas'         , '---'      , 8       ),
    ('M'     , 'Montaje de la línea'             , 'A,B'      , 6       ),
    ('P'     , 'Validación sanitaria y arranque' , 'M'        , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# El **equipo principal** (autoclave y transportes) tiene un **plazo de entrega de 16 semanas** desde el pedido, y el montaje (M) no puede empezar sin él. El cliente interno quiere la línea validada en la **semana 25**; cada semana de retraso cuesta **3 k€** de producción externalizada.
#
# El dilema de compras: el pedido se define del todo en el diseño (A), que termina en la semana 10. Pero:
#
# - **Esperar al diseño** y pedir en la semana 10 → el equipo llega en la 26.
# - **Pedir ya** (semana 0), con el diseño preliminar → llega en la 16; pero hay una probabilidad del **30 %** de que el diseño final cambie algo del pedido, con un sobrecoste de **25 k€** (modificaciones y portes urgentes) que el proveedor se compromete a absorber **sin alterar la entrega**.
# - **Pedido en dos lotes:** el **60 %** del equipo es estándar y no depende del diseño (pedirlo ya es seguro); el 40 % restante se pide al cerrar el diseño y llega en la semana 26, pero el montaje puede reorganizarse para empezar con el lote estándar en la semana 16 y terminar 4 semanas después de llegar el segundo lote (fin de M en la semana 30 − 2… es decir, M acaba 4 semanas tras la llegada del segundo lote).

# %%
pregunta_1 = "1. Calcule, hacia atrás, la fecha límite de pedido para no retrasar el montaje. ¿Es compatible con esperar al diseño? Dibuje el conflicto.  "
pregunta_2 = "2. Opción «esperar al diseño»: ¿cuándo se valida la línea y cuánto cuesta el retraso?  "
pregunta_3 = "3. Opción «pedir ya»: fin y coste esperado con el riesgo de cambio. Opción «dos lotes»: fin y coste. Monte la tabla de decisión por coste esperado total.  "
pregunta_4 = "4. Formule la regla general del aprovisionamiento en proyectos: el «último momento responsable» de cada pedido y el criterio para partir pedidos. ¿Qué cambiaría si el sobrecoste de cambio fuera 60 k€ en vez de 25?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
lead, plazo_obj, coste_sem = 16, 25, 3.0
p_cambio, sobrecoste = 0.30, 25.0
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
ES_M = int(calendario.loc['M', 'inicio_mas_temprano'])
dur_red = int(proyecto.duration(datos_proyecto['duration']))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "El plan sin el equipo: la red sola permitiría empezar M en la semana 11"
#| label: fig-gantt
_g, _dibujo = proyecto.gantt(datos_proyecto, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
fecha_limite_pedido = ES_M - lead
Markdown(f'''**Respuesta:** la red permitiría empezar M en la semana {ES_M + 1} (tras A y B) y validar en la semana {dur_red} — dentro del objetivo de {plazo_obj}. Pero el equipo exige pedirse {lead} semanas antes de montar: fecha límite de pedido = {ES_M} − {lead} = **semana {fecha_limite_pedido}**… es decir, {abs(fecha_limite_pedido)} semanas **antes de que el proyecto empiece**, y desde luego antes de que el diseño (semana 10) diga qué pedir. El conflicto es estructural: el plazo de compras es más largo que todo lo que lo precede en la red, y la planificación hacia atrás lo delata en la primera pasada — no hay secuencia «diseñar, luego comprar» que cumpla la semana {plazo_obj}.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
llegada_a = 10 + lead
inicio_M_a = max(ES_M, llegada_a)
fin_a = inicio_M_a + int(datos_proyecto.loc['M', 'duration']) + int(datos_proyecto.loc['P', 'duration'])
coste_a = coste_sem * max(0, fin_a - plazo_obj)
Markdown(f'''**Respuesta:** pidiendo al cerrar A (semana 10), el equipo llega en la semana {llegada_a}; M empieza entonces (la obra lleva lista desde la 8) y la validación termina en la semana **{fin_a}**: {fin_a - plazo_obj} semanas tarde → **{coste_a:.0f} k€**. Es la opción «ordenada» — primero saber, luego comprar — y es la más cara: el proyecto entero se queda esperando a un camión.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
# (b) pedir ya
llegada_b = 0 + lead
inicio_M_b = max(ES_M, llegada_b)
fin_b = inicio_M_b + 6 + 2
coste_b = coste_sem * max(0, fin_b - plazo_obj) + p_cambio * sobrecoste
# (c) dos lotes: M empieza con el lote estándar en la 16; el 2º lote (pedido en la 10) llega en la 26; M acaba 4 semanas después
fin_M_c = max(16 + 6, (10 + lead) + 4)
fin_c = fin_M_c + 2
coste_c = coste_sem * max(0, fin_c - plazo_obj)

#| tbl-cap: "Tabla de decisión"
#| label: tbl-decision
decision = pd.DataFrame([
    ('(a) esperar al diseño', f'pedido en 10 → llega en {llegada_a}', fin_a, 0.0, coste_sem * max(0, fin_a - plazo_obj), coste_a),
    ('(b) pedir ya (riesgo 30 %)', f'pedido en 0 → llega en {llegada_b}', fin_b, round(p_cambio * sobrecoste, 1), coste_sem * max(0, fin_b - plazo_obj), round(coste_b, 1)),
    ('(c) dos lotes (60/40)', f'estándar en 16; resto en {10 + lead}', fin_c, 0.0, coste_sem * max(0, fin_c - plazo_obj), round(coste_c, 1)),
], columns=['opción', 'logística', 'validación (semana)', 'sobrecoste esperado (k€)', 'coste del retraso (k€)', 'coste total esperado (k€)']).set_index('opción')
display(decision)

# %%
mejor = decision['coste total esperado (k€)'].idxmin()
Markdown(f'''**Respuesta:** pedir ya valida en la semana **{fin_b}** (a tiempo{'' if fin_b <= plazo_obj else '…'}) a cambio de {p_cambio:.0%} × {sobrecoste:.0f} = {p_cambio * sobrecoste:.1f} k€ de sobrecoste esperado; los dos lotes validan en la **{fin_c}** sin riesgo de cambio (lo arriesgado se pide con el diseño cerrado) con {coste_sem * max(0, fin_c - plazo_obj):.0f} k€ de retraso. Gana **{mejor}** ({decision['coste total esperado (k€)'].min():.1f} k€). Las tres opciones ilustran el abanico completo: pagar con tiempo (a), pagar con riesgo (b) o partir el pedido para repartir el pago (c) — aquí el lote partido no basta, porque el 40 % sensible sigue llegando tardísimo: partir solo gana cuando lo tardío deja de ser crítico.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
coste_b_60 = coste_sem * max(0, fin_b - plazo_obj) + p_cambio * 60.0
Markdown(f'''**Respuesta — la regla general:** cada pedido tiene su **último momento responsable**: fecha de necesidad en la red − plazo de entrega (aquí, semana {fecha_limite_pedido} para el pedido completo: imposible, lo que ya es información). Cuando el último momento responsable cae **antes** de que la información esté madura, hay exactamente tres salidas, y las tres se calculan: adelantar el pedido asumiendo el riesgo de cambio (prob × sobrecoste), retrasar el proyecto (semanas × coste), o **partir el pedido por la línea que separa lo estable de lo sensible al diseño** — pedir pronto lo que no puede cambiar y tarde lo que sí. El criterio de corte no es el precio de cada componente sino su **plazo de entrega × sensibilidad al cambio**: largo y estable → ya; largo y sensible → es el que hay que atacar (prediseñar, congelar esa parte del diseño antes, o buscar proveedor más rápido).

Con sobrecoste de 60 k€, pedir ya costaría {p_cambio:.0%} × 60 = {p_cambio * 60:.0f} k€ esperados (total {coste_b_60:.0f}): la opción (b) {'dejaría de ganar frente a (c)' if coste_b_60 > coste_c else 'seguiría ganando'} — el equilibrio entre jugársela y partir depende del precio del arrepentimiento, y conviene conocer ese umbral **antes** de negociar con el proveedor: aquí, el sobrecoste de indiferencia entre (b) y (c) es {(coste_c - coste_sem * max(0, fin_b - plazo_obj)) / p_cambio:.0f} k€, un número excelente que llevar a la mesa.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El «último momento responsable» de un pedido es…', ['su fecha de necesidad en la red menos su plazo de entrega', 'el fin del diseño', 'la fecha de la última oferta válida del proveedor', 'el inicio del montaje'],
     'Se calcula hacia atrás; si cae antes de que la información madure, hay un dilema que cuantificar.'),
    ('El criterio para partir un pedido en lotes tempranos y tardíos es…', ['separar lo estable de lo sensible al cambio de diseño, ponderado por el plazo de cada parte', 'separar lo caro de lo barato', 'pedir primero lo más voluminoso', 'partir siempre al 50 %'],
     'Pronto lo que no puede cambiar; tarde lo que sí; y atacar lo largo y sensible.'),
    ('Adelantar un pedido con el diseño sin cerrar es racional cuando…', ['prob. de cambio × sobrecoste < coste del retraso que evita', 'el proveedor lo permite', 'el sobrecoste lo absorbe el proveedor', 'nunca: primero se diseña, luego se compra'],
     'Es una apuesta calculada, no una imprudencia: tiempo contra riesgo, en euros.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_41.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 41 — comprar antes de diseñar'))
muestra_test(preguntas_test)
