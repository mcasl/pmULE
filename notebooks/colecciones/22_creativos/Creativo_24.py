# ---
# title: Creativo 24
# subtitle: "las diez plantas: línea de balance — cuando una cuadrilla rápida alcanza a una lenta"
# coleccion: 22_creativos
# variante: linea-de-balance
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
# Un edificio de **10 plantas iguales** se termina con **cuatro oficios en cadena** en cada planta; cada oficio tiene una sola cuadrilla, que sube planta a planta a su propio ritmo (semanas por planta):

# %%
#| tbl-cap: "Oficios, orden y ritmo"
#| label: tbl-datosEnunciado
oficios = pd.DataFrame([
#  oficio, descripcion               , semanas_por_planta
    ('E'   , 'Estructura'             , 1.0),
    ('I'   , 'Instalaciones'          , 1.5),
    ('T'   , 'Tabiquería y carpintería', 1.0),
    ('F'   , 'Acabados finales'       , 0.8),
], columns=['oficio', 'descripcion', 'semanas_por_planta']).set_index('oficio')
n_plantas = 10
oficios

# %% [markdown]
# Reglas del oficio: en una planta no puede entrar un oficio hasta que el anterior la termina; una cuadrilla no puede partirse ni trabajar en dos plantas a la vez, y **una vez empieza, no debe parar** (las esperas de cuadrilla se pagan: 2 k€ por semana de cuadrilla parada).

# %%
pregunta_1 = "1. Programe cada oficio por línea de balance: si una cuadrilla no puede parar, ¿cuándo debe *empezar* cada oficio? Deduzca la fórmula del inicio según el oficio anterior sea más lento o más rápido, y dibuje las cuatro líneas (tiempo frente a planta).  "
pregunta_2 = "2. Calcule la duración total y compárela con la suma ingenua de un diagrama de Gantt por plantas sin cuadrillas («cada planta, 4,3 semanas; 10 plantas en cadena»). ¿Dónde está la diferencia?  "
pregunta_3 = "3. ¿Qué pasaría si la tabiquería (T, más rápida que I) empezara en cuanto I termina la planta 1? Calcule las esperas planta a planta y su coste, y compare con la solución de retrasar su arranque.  "
pregunta_4 = "4. El cuello del edificio es I (1,5 sem/planta). Se ofrece una segunda cuadrilla de instalaciones que alterna plantas con la primera (ritmo conjunto: 0,75 sem/planta) por 18 k€. ¿Cuántas semanas ahorra y compensa frente al valor del tiempo (3 k€/semana)?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
coste_espera, valor_semana = 2, 3

def lob(ritmos, n=n_plantas):
    '''Inicios de cada oficio para que ninguna cuadrilla pare: si el anterior es más lento, se
    espera a su última planta; si es más rápido, basta con su primera. Devuelve inicios y fin.'''
    nombres = list(ritmos.index)
    inicio = {nombres[0]: 0.0}
    for prev, cur in zip(nombres, nombres[1:]):
        d_prev, d_cur = float(ritmos[prev]), float(ritmos[cur])
        if d_cur >= d_prev:
            inicio[cur] = inicio[prev] + d_prev                                   # lo controla la planta 1
        else:
            inicio[cur] = inicio[prev] + n * d_prev - (n - 1) * d_cur             # lo controla la planta n
    fin = inicio[nombres[-1]] + n * float(ritmos[nombres[-1]])
    return pd.Series(inicio), fin

ritmos = oficios['semanas_por_planta']
inicios, fin_total = lob(ritmos)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %% [markdown]
# Si el oficio anterior es **más lento o igual** (d₋ ≤ d), el conflicto está en la planta 1: basta empezar cuando la libera, inicio = inicio₋ + d₋. Si el anterior es **más rápido… no: si el actual es más rápido que el anterior** (d &lt; d₋), la cuadrilla nueva lo alcanzaría en las plantas altas; para no parar, el conflicto manda en la **última planta**: inicio = inicio₋ + n·d₋ − (n − 1)·d. (Equivale a alinear las dos líneas por arriba en vez de por abajo.)

# %%
#| tbl-cap: "Inicio de cada oficio (semanas) para trabajar sin paradas"
#| label: tbl-inicios
tabla_inicios = pd.DataFrame({'ritmo (sem/planta)': ritmos, 'inicio (sem)': inicios.round(2),
                              'fin (sem)': (inicios + n_plantas * ritmos).round(2)})
display(tabla_inicios)

# %%
#| fig-cap: "Línea de balance: cada recta es una cuadrilla subiendo el edificio"
#| label: fig-lob
fig, ax = plt.subplots(figsize=(7.5, 4))
for o in oficios.index:
    t0, d = float(inicios[o]), float(ritmos[o])
    ax.plot([t0, t0 + n_plantas * d], [0, n_plantas], label=f'{o} — {oficios.loc[o, "descripcion"]} ({d:g} sem/planta)')
ax.set_xlabel('semanas'); ax.set_ylabel('plantas terminadas')
ax.set_yticks(range(0, n_plantas + 1)); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.show()

# %%
Markdown(f'''**Respuesta:** los inicios son {'; '.join(f"{o}: semana {inicios[o]:.1f}" for o in oficios.index)}. En la gráfica, dos oficios consecutivos de la misma pendiente van en paralelo; cuando el de abajo es más empinado (más rápido), arranca tarde para no chocar por arriba — ese arranque retrasado **es** el buffer de la línea de balance.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
suma_planta = float(ritmos.sum())
gantt_ingenuo = n_plantas * suma_planta
Markdown(f'''**Respuesta:** la línea de balance termina el edificio en la **semana {fin_total:.1f}**. El Gantt ingenuo «por plantas» —cada planta como un mini-proyecto en cadena de {suma_planta:g} semanas— daría {n_plantas} × {suma_planta:g} = **{gantt_ingenuo:g} semanas**, porque no deja que los oficios trabajen en plantas distintas a la vez. La diferencia ({gantt_ingenuo - fin_total:.1f} semanas) es el solape entre plantas: en un proyecto repetitivo la pregunta no es «cuánto dura una planta» sino **a qué ritmo cruza el edificio el oficio más lento** — la duración está dominada por n·máx(d) más los arranques, no por n·Σd.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
# T arranca en cuanto I libera la planta 1
inicio_T_pronto = float(inicios['I']) + float(ritmos['I'])
esperas = []
fin_T_planta = inicio_T_pronto
for p in range(1, n_plantas + 1):
    libre_I = float(inicios['I']) + p * float(ritmos['I'])       # I termina la planta p
    inicio_planta = max(fin_T_planta, libre_I if p > 1 else inicio_T_pronto)
    espera = max(0.0, libre_I - fin_T_planta) if p > 1 else 0.0
    esperas.append({'planta': p, 'T podría seguir en': round(fin_T_planta, 2), 'I la libera en': round(libre_I, 2) if p > 1 else '—',
                    'espera de la cuadrilla (sem)': round(espera, 2)})
    fin_T_planta = (inicio_planta if p > 1 else inicio_T_pronto) + float(ritmos['T'])

#| tbl-cap: "T arrancando pronto: esperas planta a planta"
#| label: tbl-esperas
tabla_esperas = pd.DataFrame(esperas).set_index('planta')
display(tabla_esperas)

# %%
total_esperas = float(tabla_esperas['espera de la cuadrilla (sem)'].sum())
Markdown(f'''**Respuesta:** arrancando en la semana {inicio_T_pronto:.1f}, la cuadrilla de tabiquería alcanza a las instalaciones ya en la planta 2 y a partir de ahí trabaja al ritmo del oficio lento, acumulando **{total_esperas:.1f} semanas de espera** ({total_esperas * coste_espera:.1f} k€ a {coste_espera} k€/semana) — y el edificio no termina antes, porque el fin lo marca I. La solución de línea de balance (arrancar T en la semana {inicios['T']:.1f}) hace el mismo trabajo, termina las plantas **el mismo día** y no paga esperas: **retrasar un arranque puede ser gratis; parar una cuadrilla, nunca**. (Es la misma idea de los inicios más tardíos, con una moraleja de recursos.)''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
ritmos_2 = ritmos.copy(); ritmos_2['I'] = 0.75
coste_refuerzo = 18
inicios_2, fin_2 = lob(ritmos_2)
ahorro_semanas = fin_total - fin_2
valor_ahorro = ahorro_semanas * valor_semana
Markdown(f'''Con la segunda cuadrilla, I pasa de oficio más lento a uno de los rápidos y los arranques se reordenan ({'; '.join(f"{o}: {inicios_2[o]:.1f}" for o in oficios.index)}): el edificio termina en la **semana {fin_2:.2f}**, es decir, **{ahorro_semanas:.1f} semanas antes**.

**Respuesta:** el ahorro vale {ahorro_semanas:.1f} × {valor_semana} = **{valor_ahorro:.1f} k€** frente a {coste_refuerzo} k€ de la cuadrilla: {'compensa' if valor_ahorro > coste_refuerzo else '**no compensa**'}. La lección tiene dos mitades: el dinero solo rinde puesto en el **oficio más lento** (en cualquier otro solo fabrica esperas)… pero rinde **hasta que deja de ser el más lento**: al pasar I de 1,5 a 0,75, el ritmo del edificio pasa a marcarlo otro oficio y el ahorro se queda en {ahorro_semanas:.1f} semanas, no en las {n_plantas * (1.5 - 0.75):g} que prometía la cuenta ingenua. Acelerar la restricción desplaza la restricción — y la cuenta hay que rehacerla ahí.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('En línea de balance, un oficio más rápido que su predecesor debe…', ['retrasar su arranque: el conflicto manda en la última planta, no en la primera', 'empezar en cuanto el predecesor libere la planta 1', 'partir la cuadrilla en dos', 'trabajar al ritmo del predecesor desde el principio'],
     'Arrancar pronto solo fabrica esperas: la cuadrilla alcanza al oficio lento.'),
    ('La duración de un proyecto repetitivo de n unidades está dominada por…', ['el ritmo del oficio más lento (n·d_máx) más los arranques escalonados', 'la suma de duraciones de una unidad por n', 'el número de cuadrillas', 'la unidad más compleja'],
     'El edificio cruza al paso del más lento; lo demás se acopla a él.'),
    ('Invertir en acelerar un oficio que no es el más lento de la cadena repetitiva…', ['no adelanta la entrega: solo agranda esperas o buffers', 'adelanta proporcionalmente a su mejora', 'reduce el coste de las esperas del oficio lento', 'siempre compensa si es barato'],
     'Como en el camino crítico: el dinero solo rinde en la restricción.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_24.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 24 — las diez plantas'))
muestra_test(preguntas_test)
