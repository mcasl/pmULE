# ---
# title: Creativo 49
# subtitle: "el orden de los proyectos sí altera el producto: secuenciación de cuatro pedidos con un solo equipo"
# coleccion: 22_creativos
# variante: secuenciacion-taller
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
from itertools import permutations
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
# El **taller de automatismos** de su empresa tiene un único equipo de montaje y **cuatro pedidos** que ejecutar uno detrás de otro (sin solapes ni particiones). Cada pedido tiene su duración, su fecha comprometida (semana) y su penalización por semana de retraso:

# %%
#| tbl-cap: "Los cuatro pedidos"
#| label: tbl-datosEnunciado
pedidos = pd.DataFrame([
#  pedido, duracion, compromiso, pena
    ('P1'  , 4       , 6         , 2   ),
    ('P2'  , 7       , 10        , 3   ),
    ('P3'  , 3       , 5         , 4   ),
    ('P4'  , 5       , 16        , 1   ),
], columns=['pedido', 'duracion', 'compromiso', 'pena']).set_index('pedido')
pedidos

# %% [markdown]
# Hoy el taller trabaja «por orden de llegada» (P1, P2, P3, P4), y las penalizaciones del trimestre han dolido. El responsable propone «el corto primero, que así salen más pedidos»; la comercial, «el que antes vence primero, que para eso son compromisos».

# %%
pregunta_1 = "1. Evalúe la secuencia actual (orden de llegada): fechas de fin, retrasos y coste total de penalizaciones. Dibuje su Gantt.  "
pregunta_2 = "2. Evalúe las dos reglas propuestas: SPT (el más corto primero) y EDD (el compromiso más próximo primero). ¿Qué optimiza bien cada una y dónde falla?  "
pregunta_3 = "3. Encuentre la secuencia óptima por búsqueda exhaustiva (4! = 24 permutaciones) y compárela con las tres anteriores en una tabla. ¿Qué hace la óptima que ninguna regla simple hace?  "
pregunta_4 = "4. Con 40 pedidos la búsqueda exhaustiva es imposible (40! permutaciones). ¿Qué haría? Enuncie el papel de las reglas simples y de las penalizaciones ponderadas, y la conexión de este problema con el tambor de la cadena crítica multiproyecto.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
def evalua(secuencia):
    '''Fechas de fin, retrasos y coste de penalizaciones de una secuencia.'''
    t, filas, coste = 0, [], 0.0
    for p in secuencia:
        t += int(pedidos.loc[p, 'duracion'])
        retraso = max(0, t - int(pedidos.loc[p, 'compromiso']))
        coste += retraso * float(pedidos.loc[p, 'pena'])
        filas.append({'pedido': p, 'fin': t, 'compromiso': int(pedidos.loc[p, 'compromiso']),
                      'retraso': retraso, 'penalización (k€)': retraso * float(pedidos.loc[p, 'pena'])})
    return pd.DataFrame(filas).set_index('pedido'), coste

def gantt_secuencia(secuencia):
    t, tramos = 0, {}
    for p in secuencia:
        d = int(pedidos.loc[p, 'duracion'])
        tramos[f"{p} (compromiso: {int(pedidos.loc[p, 'compromiso'])})"] = [(t, d)]
        t += d
    return tramos

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
fifo = ['P1', 'P2', 'P3', 'P4']
tabla_fifo, coste_fifo = evalua(fifo)

#| fig-cap: "Secuencia actual (orden de llegada)"
#| label: fig-fifo
pinta_tikz(gantt_tramos_tikz(gantt_secuencia(fifo)))

# %%
#| tbl-cap: "Orden de llegada: fines, retrasos y penalizaciones"
#| label: tbl-fifo
display(tabla_fifo)

# %%
Markdown(f'''**Respuesta:** por orden de llegada el coste es de **{coste_fifo:g} k€** de penalizaciones. El orden de llegada es una regla de justicia con los clientes, no de optimización: no mira ni duraciones ni compromisos ni penas, y aquí entierra a P3 (compromiso 5, pena 4) detrás de 11 semanas de trabajo ajeno.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
spt = list(pedidos.sort_values('duracion').index)
edd = list(pedidos.sort_values('compromiso').index)
tabla_spt, coste_spt = evalua(spt)
tabla_edd, coste_edd = evalua(edd)

#| tbl-cap: "SPT (el corto primero)"
#| label: tbl-spt
display(tabla_spt)

#| tbl-cap: "EDD (el compromiso más próximo primero)"
#| label: tbl-edd
display(tabla_edd)

# %%
Markdown(f'''**Respuesta:** SPT ({'-'.join(spt)}): **{coste_spt:g} k€**; EDD ({'-'.join(edd)}): **{coste_edd:g} k€**. Cada regla optimiza lo suyo: **SPT** minimiza el tiempo medio de permanencia en el taller (saca pedidos rápido, lo que gusta a la fábrica y al flujo de caja), pero es ciega a los compromisos; **EDD** minimiza el **retraso máximo** (ningún cliente espera mucho más que su fecha), pero es ciega a las penas y a las duraciones: puede poner primero un pedido largo de pena pequeña solo porque vence antes. Ninguna mira el dinero.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
resultados = [(perm, evalua(list(perm))[1]) for perm in permutations(pedidos.index)]
mejor_seq, mejor_coste = min(resultados, key=lambda x: x[1])
tabla_opt, _ = evalua(list(mejor_seq))

#| tbl-cap: "La secuencia óptima"
#| label: tbl-optima
display(tabla_opt)

#| tbl-cap: "Comparativa de las cuatro secuencias"
#| label: tbl-comparativa
comparativa = pd.DataFrame([
    ('orden de llegada', '-'.join(fifo), coste_fifo),
    ('SPT', '-'.join(spt), coste_spt),
    ('EDD', '-'.join(edd), coste_edd),
    ('óptima (exhaustiva)', '-'.join(mejor_seq), mejor_coste),
], columns=['regla', 'secuencia', 'penalizaciones (k€)']).set_index('regla')
display(comparativa)

# %%
#| fig-cap: "La secuencia óptima"
#| label: fig-optima
pinta_tikz(gantt_tramos_tikz(gantt_secuencia(list(mejor_seq))))

# %%
Markdown(f'''**Respuesta:** la óptima es **{'-'.join(mejor_seq)}** con **{mejor_coste:g} k€** — frente a {coste_fifo:g} del orden de llegada. Lo que hace y ninguna regla simple hace: **combinar** las tres informaciones (duración, compromiso y pena) y, sobre todo, aceptar **sacrificios selectivos**: decide a qué pedido le toca llegar tarde, eligiendo al que menos cobra por semana y menos bloquea a los demás. Las reglas simples tratan a todos los pedidos con el mismo criterio; el óptimo los trata a cada uno según lo que cuesta fallarle. Secuenciar es, en el fondo, repartir un retraso inevitable al precio mínimo.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta:** con 40 pedidos (40! ≈ 8·10⁴⁷ secuencias), se combinan tres niveles: (1) **reglas ponderadas** como punto de partida — ordenar por algo como pena/duración (la versión con compromisos del clásico «ratio valor/tamaño»), que recoge en un número lo que cada semana de taller cuesta en cada pedido; (2) **mejora local**: intercambiar pares adyacentes mientras baje el coste (con 40 pedidos, segundos de cálculo); (3) para exigencias mayores, los métodos del taller de secuenciación (programación entera, heurísticas tipo recocido) — pero en la práctica, la regla ponderada más la mejora local deja el coste a un paso del óptimo, y se recalcula cada vez que entra un pedido.
#
# La conexión con la **cadena crítica multiproyecto**: cuando varios proyectos comparten un recurso cuello de botella, la pregunta central no es cómo programar cada proyecto sino **en qué orden pasa cada proyecto por el tambor** — exactamente este problema. El tambor de la cadena crítica es una secuencia de pedidos sobre el recurso restrictivo, y este ejercicio enseña su aritmética: el orden por el que los proyectos cruzan el cuello de botella es una decisión económica con óptimo, no una cola administrativa por orden de llegada. La mayoría de las carteras lo gestionan como lo gestionaba este taller el trimestre pasado.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La regla SPT (el más corto primero) minimiza…', ['el tiempo medio de permanencia de los pedidos en el sistema', 'las penalizaciones totales', 'el retraso máximo', 'el número de pedidos tardíos'],
     'Saca trabajo rápido; no mira compromisos ni penas.'),
    ('La regla EDD (vencimiento más próximo primero) minimiza…', ['el retraso máximo', 'las penalizaciones totales', 'el tiempo medio de flujo', 'los cambios de secuencia'],
     'Ningún pedido se retrasa mucho; el dinero es otra cuestión.'),
    ('La secuencia de proyectos a través de un recurso cuello de botella compartido…', ['es una decisión económica con óptimo, no una cola por orden de llegada', 'debe ser siempre por orden de contrato', 'es indiferente si todos los proyectos acaban', 'solo importa en fabricación'],
     'El tambor multiproyecto es un problema de secuenciación con penalizaciones.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_49.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 49 — el orden de los proyectos'))
muestra_test(preguntas_test)
