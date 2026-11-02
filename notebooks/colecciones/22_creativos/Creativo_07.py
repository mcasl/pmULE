# ---
# title: Creativo 07
# subtitle: "el comité de cartera: 4 candidatos, presupuesto para dos, métricas que se contradicen y un veto de sostenibilidad"
# coleccion: 22_creativos
# variante: seleccion-cartera
# nivel: 3
# grafo: none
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
from itertools import combinations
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


# %%
# Funciones auxiliares
def van(flujos, tasa):
    return float(sum(f / (1 + tasa) ** t for t, f in enumerate(flujos)))


def tir(flujos):
    raices = np.roots(list(flujos))
    return min(r.real - 1 for r in raices if abs(r.imag) < 1e-9 and 0 < r.real - 1 < 10)


def payback(flujos):
    acumulado = 0.0
    for t, f in enumerate(flujos[1:], start=1):
        if acumulado + f >= -flujos[0]:
            return t - 1 + (-flujos[0] - acumulado) / f
        acumulado += f
    return np.nan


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
# El comité de inversiones de su empresa tiene **400 k€** de presupuesto y cuatro proyectos candidatos. Los flujos de caja previstos (k€; año 0 = inversión) y la huella de carbono estimada de cada proyecto son:

# %%
#| tbl-cap: "Los cuatro candidatos"
#| label: tbl-datosEnunciado
candidatos = pd.DataFrame({
    'año 0': [-220, -180, -120, -200],
    'año 1': [75, 65, 50, 70],
    'año 2': [85, 75, 55, 78],
    'año 3': [90, 85, 55, 85],
    'año 4': [90, 90, 50, 88],
    'huella (t CO₂)': [80, 35, 20, 45],
}, index=['P1 — ampliación de la planta', 'P2 — nueva línea de producto', 'P3 — automatización del almacén', 'P4 — renovación energética'])
candidatos.index.name = 'proyecto'
candidatos

# %% [markdown]
# Restricciones conocidas:
#
# - **Presupuesto:** la suma de inversiones de los proyectos elegidos no puede superar los 400 k€.
# - **Recursos:** P2 y P4 necesitan a la misma oficina técnica durante el mismo semestre: **no pueden ejecutarse a la vez**.
# - **Sostenibilidad:** la política corporativa **veta cualquier proyecto con huella superior a 60 t CO₂** (es un umbral, no un precio: no se compensa ni se promedia).
#
# La tasa de descuento es del **8 %**.

# %% [markdown]
# > **De: Director de producción (promotor de P1)**
# > P1 es el proyecto de más flujos de toda la lista y el que más factura. El veto de sostenibilidad es para proyectos nuevos, no para ampliar lo que ya tenemos. Espero que el comité esté a la altura.

# %% [markdown]
# ## Criterio de referencia
#
# - Con **presupuesto limitado**, la cartera óptima es la combinación factible de **mayor VAN total** (no la que contiene los proyectos de mayor TIR). El índice VAN/inversión ayuda a ordenar candidatos, pero la decisión final es combinatoria: se comparan carteras completas.
# - Un **umbral** de política (huella máxima) es una restricción de factibilidad, no un criterio a ponderar: excluye, no resta puntos.

# %%
pregunta_1 = "1. Calcule VAN, TIR, payback e índice VAN/inversión de cada proyecto. ¿Qué proyecto gana según cada métrica? ¿Por qué no coinciden?  "
pregunta_2 = "2. Enumere todas las carteras de uno o dos proyectos, su inversión y su VAN total, y marque cuáles son factibles (presupuesto, recursos, sostenibilidad). ¿Cuál es la cartera óptima?  "
pregunta_3 = "3. ¿Cuánto VAN cuesta cada restricción? Calcule la cartera óptima sin el veto de sostenibilidad y sin la incompatibilidad de recursos, y exprese el coste de cada una en k€ de VAN.  "
pregunta_4 = "4. Responda al director de producción con el criterio de referencia. ¿Qué parte de su argumento es una cuestión de datos y qué parte es una cuestión de reglas?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
tasa, presupuesto, umbral_huella = 0.08, 400, 60
proyectos = list(candidatos.index)
cortos = {p: p.split(' ')[0] for p in proyectos}
flujos = {p: [candidatos.loc[p, f'año {t}'] for t in range(5)] for p in proyectos}
inversion = {p: -flujos[p][0] for p in proyectos}

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Métricas financieras de cada proyecto"
#| label: tbl-metricas
metricas = pd.DataFrame({cortos[p]: {'inversión (k€)': inversion[p],
                                     'VAN al 8 % (k€)': van(flujos[p], tasa),
                                     'TIR (%)': tir(flujos[p]) * 100,
                                     'payback (años)': payback(flujos[p]),
                                     'VAN/inversión': van(flujos[p], tasa) / inversion[p],
                                     'huella (t CO₂)': candidatos.loc[p, 'huella (t CO₂)']} for p in proyectos}).T
display(metricas.round(2))

# %%
g_van = metricas['VAN al 8 % (k€)'].idxmax(); g_tir = metricas['TIR (%)'].idxmax()
g_pb = metricas['payback (años)'].idxmin(); g_idx = metricas['VAN/inversión'].idxmax()
Markdown(f'''**Respuesta:** gana por VAN **{g_van}**, por TIR **{g_tir}**, por payback **{g_pb}** y por VAN/inversión **{g_idx}**. No coinciden porque miden cosas distintas: el VAN mide valor absoluto creado (favorece a los proyectos grandes), la TIR y el índice miden rendimiento por euro invertido (favorecen a los pequeños eficientes) y el payback mide solo velocidad de recuperación (ignora los flujos posteriores). Con presupuesto limitado ninguna métrica individual decide: deciden las carteras.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "Todas las carteras de 1 o 2 proyectos"
#| label: tbl-carteras
def evalua(cartera, con_veto=True, con_recursos=True):
    inv = sum(inversion[p] for p in cartera)
    v = sum(van(flujos[p], tasa) for p in cartera)
    motivos = []
    if inv > presupuesto:
        motivos.append(f'inversión {inv:.0f} > {presupuesto}')
    if con_recursos and any('P2' in p for p in cartera) and any('P4' in p for p in cartera):
        motivos.append('P2 y P4 comparten la oficina técnica')
    if con_veto:
        for p in cartera:
            if candidatos.loc[p, 'huella (t CO₂)'] > umbral_huella:
                motivos.append(f'{cortos[p]} supera el umbral de {umbral_huella} t')
    return inv, v, motivos

filas = []
carteras = [(p,) for p in proyectos] + list(combinations(proyectos, 2))
for cartera in carteras:
    inv, v, motivos = evalua(cartera)
    filas.append({'cartera': ' + '.join(cortos[p] for p in cartera), 'inversión (k€)': inv,
                  'VAN total (k€)': round(v, 1), 'factible': '✓' if not motivos else '✗',
                  'motivo': '; '.join(motivos) if motivos else '—'})
tabla_carteras = pd.DataFrame(filas).set_index('cartera').sort_values('VAN total (k€)', ascending=False)
display(tabla_carteras)

# %%
factibles = tabla_carteras[tabla_carteras['factible'] == '✓']
optima = factibles.index[0]
Markdown(f'''**Respuesta:** la cartera óptima es **{optima}**, con inversión de {factibles.iloc[0]['inversión (k€)']:.0f} k€ y VAN total de **{factibles.iloc[0]['VAN total (k€)']:.1f} k€**. Obsérvese que carteras de más VAN bruto quedan descartadas por las restricciones, y que la óptima no es simplemente «los dos mejores proyectos por VAN»: es la mejor **combinación factible**.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
def optimo(con_veto=True, con_recursos=True):
    mejor, mejor_v = None, -np.inf
    for cartera in carteras:
        inv, v, motivos = evalua(cartera, con_veto, con_recursos)
        if not motivos and v > mejor_v:
            mejor, mejor_v = cartera, v
    return ' + '.join(cortos[p] for p in mejor), mejor_v

opt_total = optimo()[1]
opt_sin_veto, van_sin_veto = optimo(con_veto=False)
opt_sin_rec, van_sin_rec = optimo(con_recursos=False)

#| tbl-cap: "Lo que cuesta cada restricción"
#| label: tbl-costeRestricciones
tabla_sombra = pd.DataFrame([
    ('con todas las restricciones', optima, opt_total, 0.0),
    ('sin el veto de sostenibilidad', opt_sin_veto, van_sin_veto, van_sin_veto - opt_total),
    ('sin la incompatibilidad de recursos', opt_sin_rec, van_sin_rec, van_sin_rec - opt_total),
], columns=['escenario', 'cartera óptima', 'VAN (k€)', 'coste de la restricción (k€)']).set_index('escenario')
display(tabla_sombra.round(1))

# %%
Markdown(f'''**Respuesta:** el veto de sostenibilidad cuesta **{van_sin_veto - opt_total:.1f} k€** de VAN (sin él la óptima sería {opt_sin_veto}) y la incompatibilidad de recursos cuesta **{van_sin_rec - opt_total:.1f} k€** (sin ella sería {opt_sin_rec}). Ponerle precio a cada restricción es información valiosa: dice cuánto valdría, como máximo, resolverla (por ejemplo, cuánto se podría pagar por reforzar la oficina técnica para que P2 y P4 convivieran).''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Cuestión de datos:** «P1 es el de más flujos» es cierto pero irrelevante: lo que se compara es el VAN (los flujos descontados menos la inversión), y aun así la decisión no es proyecto a proyecto sino entre carteras. Con los números de la tabla, P1 ni siquiera encabeza el VAN/inversión, y cualquier cartera con P1 consume tanto presupuesto que impide combinar los dos proyectos medianos, que juntos crean más valor.
#
# **Cuestión de reglas:** «el veto no es para ampliaciones» no es una lectura de los datos sino un intento de reescribir la política en el momento de aplicarla. El umbral es una restricción de factibilidad: si el comité la reinterpreta cuando molesta, deja de ser una política (el mismo argumento que invalida compensar con créditos baratos un precio sombra). Si el director cree que el umbral es erróneo, el camino es proponer su cambio al órgano que lo aprobó, no excepcionarlo caso a caso.
#
# **Respuesta:** la cartera recomendada se mantiene; el coste del veto calculado en el apartado 3 es, precisamente, el dato objetivo que el comité puede elevar a dirección si quiere reabrir el debate sobre la política.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Con presupuesto limitado, la cartera óptima es…', ['la combinación factible de mayor VAN total', 'los proyectos de mayor TIR hasta agotar presupuesto', 'los de menor payback', 'los de mayor VAN individual'],
     'La decisión es combinatoria: se comparan carteras completas, no proyectos sueltos.'),
    ('Un umbral de sostenibilidad (huella máxima) en una política de inversión…', ['excluye proyectos: es una restricción, no un criterio ponderable', 'resta puntos en una media ponderada', 'se compensa con créditos de carbono', 'solo aplica a proyectos nuevos'],
     'Los umbrales definen factibilidad; si se reinterpretan caso a caso dejan de ser política.'),
    ('El «coste» de una restricción en una cartera se mide como…', ['la diferencia de VAN entre la óptima sin y con la restricción', 'el VAN del proyecto excluido', 'la inversión no ejecutada', 'la TIR perdida'],
     'Comparar los óptimos con y sin la restricción le pone precio, y dice cuánto valdría relajarla.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_07.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 07 — el comité de cartera'))
muestra_test(preguntas_test)
