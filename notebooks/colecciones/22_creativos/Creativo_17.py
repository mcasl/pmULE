# ---
# title: Creativo 17
# subtitle: "pagar por adelantar: prima decreciente contra coste marginal creciente — el óptimo del crashing"
# coleccion: 22_creativos
# variante: crashing-marginal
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
from itertools import combinations as _combinations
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
def detalle_ackoff(proyecto, duraciones, topes, cur, pasos):
    """En cada paso de Ackoff-Sasieni: rutas críticas, opciones (actividades comunes y parejas) y la elegida."""
    R = proyecto.path_matrix(dummies=False)
    d = duraciones.astype(float).copy()
    filas = []
    for paso, elegidas in sorted(pasos.items()):
        L = R @ d[R.columns]
        T = float(L.max())
        criticas = [r for r in L.index if np.isclose(L[r], T)]
        conjuntos = [set(R.columns[R.loc[r] == 1]) for r in criticas]
        con_margen = {x for x in R.columns if d[x] > topes[x] and np.isfinite(cur[x])}
        opciones = {x: float(cur[x]) for x in set.intersection(*conjuntos) & con_margen}
        if len(conjuntos) > 1:
            cand = sorted(set().union(*conjuntos) & con_margen)
            for p, q in _combinations(cand, 2):
                if all(p in s or q in s for s in conjuntos) and p not in opciones and q not in opciones:
                    opciones[f'{p}+{q}'] = float(cur[p] + cur[q])
        orden = sorted(opciones.items(), key=lambda kv: kv[1])
        filas.append({'paso': paso + 1, 'duración': int(T), 'rutas críticas': ', '.join(criticas),
                      'opciones (coste)': '; '.join(f'{k} ({round(v, 2):g})' for k, v in orden[:6]) + (' …' if len(orden) > 6 else ''),
                      'elegida': ', '.join(elegidas), 'coste del paso': float(sum(cur[x] for x in elegidas))})
        for x in elegidas:
            d[x] -= 1
    return pd.DataFrame(filas).set_index('paso')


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
# El cliente de un proyecto de **línea de embotellado** quiere la planta cuanto antes y ofrece una **prima decreciente por semana de adelanto** sobre el plan: **8 k€ por la primera semana**, 6 por la segunda, 5 por la tercera y 3 por la cuarta (máximo, cuatro). El plan y las condiciones de aceleración de cada actividad (duración mínima alcanzable y coste por semana acortada, CUR) son:

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                     , predecessor, duration, tope, CUR
    ('A'     , 'Ingeniería y permisos'        , '---'      , 3       , 3   , np.inf),
    ('B'     , 'Obra e instalaciones'         , 'A'        , 5       , 3   , 2     ),
    ('C'     , 'Fabricación de la línea'      , 'A'        , 4       , 3   , 3     ),
    ('D'     , 'Montaje y conexionado'        , 'B'        , 4       , 3   , 5     ),
    ('E'     , 'Programación y ajustes'       , 'C'        , 3      , 2   , 6     ),
    ('F'     , 'Pruebas y recepción'          , 'D,E'      , 2       , 2   , np.inf),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'tope', 'CUR']).set_index('activity')
datos_enunciado.replace(np.inf, '—')

# %%
primas = [8, 6, 5, 3]   # k€ por la 1ª, 2ª, 3ª y 4ª semana de adelanto

# %% [markdown]
# ## Criterio de referencia
#
# El *crashing* no es una receta («comprime lo pedido») sino una **optimización incremental**: se adelanta una semana más mientras su **coste marginal** (lo que cuesta ganar *esa* semana, según Ackoff-Sasieni) sea menor que su **ingreso marginal** (lo que el cliente paga por *esa* semana). El óptimo está en la última semana rentable; el beneficio total es la suma de los márgenes semana a semana.

# %%
pregunta_1 = "1. Calcule la red: duración, camino crítico y holguras. ¿Cuántas semanas se podrían llegar a adelantar, como máximo técnico?  "
pregunta_2 = "2. Obtenga con Ackoff-Sasieni el coste marginal de adelantar 1, 2, 3 y 4 semanas: qué se acorta en cada paso y cuánto cuesta ese paso. ¿Por qué el coste marginal crece?  "
pregunta_3 = "3. Enfrente coste marginal e ingreso marginal y encuentre el número óptimo de semanas. Calcule el beneficio total del trato y compárelo con el de «aceptar las cuatro semanas porque la prima total (22 k€) supera el coste total».  "
pregunta_4 = "4. El cliente sube la prima de la tercera semana de 5 a 7 k€. ¿Cambia el óptimo? ¿Y si además la cuarta subiera a 8? Extraiga la regla: ¿qué parte de la curva de primas puede cambiar el óptimo sin cambiar los costes?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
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
display(proyecto.calendar(datos_proyecto['duration']))

# %%
tabla_max, pasos_max, dur_max, margen_max = proyecto.ackoff(
    durations=datos_proyecto['duration'], min_durations=datos_proyecto['tope'],
    costs=datos_proyecto['CUR'], reduction=10, report=False)
max_tecnico = duracion - int(proyecto.duration(dur_max))
Markdown(f'''**Respuesta:** el plan dura **{duracion} semanas** (camino crítico {criticas_txt(proyecto, datos_proyecto['duration'])}). Llevando todas las actividades acortables a su tope, la red no baja de {int(proyecto.duration(dur_max))} semanas: el máximo técnico de adelanto es de **{max_tecnico} semanas**{', menos de las 4 que el cliente estaría dispuesto a pagar: ni siquiera toda la prima es alcanzable' if max_tecnico < 4 else ''}. La pregunta interesante no es hasta dónde se puede, sino hasta dónde conviene.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
semanas = 4
tabla_ack, pasos_ack, dur_ack, margen_ack = proyecto.ackoff(
    durations=datos_proyecto['duration'], min_durations=datos_proyecto['tope'],
    costs=datos_proyecto['CUR'], reduction=semanas, report=False)
proyecto.display_ackoff_pasos_tikz(
    durations=datos_proyecto['duration'], min_durations=datos_proyecto['tope'],
    costs=datos_proyecto['CUR'], reduction=semanas)

# %%
#| tbl-cap: "Opciones y elección en cada paso"
#| label: tbl-ackoffOpciones
detalle = detalle_ackoff(proyecto, datos_proyecto['duration'], datos_proyecto['tope'], datos_proyecto['CUR'], pasos_ack)
display(detalle)

# %%
coste_marginal = list(detalle['coste del paso'])
Markdown(f'''**Respuesta:** los costes marginales son {', '.join(f"{c:g}" for c in coste_marginal)} k€ para la 1ª, 2ª, 3ª y 4ª semana. El coste marginal crece por dos mecanismos que el algoritmo exhibe: primero se agotan las actividades baratas (o llegan a su tope), y después **los caminos se igualan**: en cuanto hay dos rutas críticas, ganar una semana exige pagar en las dos a la vez (las opciones pasan de actividades sueltas a parejas). Comprimir es ir subiendo una escalera de precios.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
#| tbl-cap: "Coste marginal contra prima marginal"
#| label: tbl-decision
n_alcanzables = len(coste_marginal)
decision = pd.DataFrame({'semana de adelanto': range(1, n_alcanzables + 1),
                         'coste marginal (k€)': coste_marginal,
                         'prima marginal (k€)': primas[:n_alcanzables]})
decision['margen de la semana (k€)'] = decision['prima marginal (k€)'] - decision['coste marginal (k€)']
decision['¿rentable?'] = np.where(decision['margen de la semana (k€)'] > 0, '✓', '✗')
decision['beneficio acumulado (k€)'] = decision['margen de la semana (k€)'].cumsum()
decision = decision.set_index('semana de adelanto')
display(decision)

# %%
optimo = int(decision['beneficio acumulado (k€)'].idxmax())
beneficio_opt = float(decision.loc[optimo, 'beneficio acumulado (k€)'])
beneficio_todo = float(decision['beneficio acumulado (k€)'].iloc[-1])
Markdown(f'''**Respuesta:** el óptimo es adelantar **{plural(optimo, 'semana')}**, con un beneficio de **{beneficio_opt:g} k€**; a partir de ahí cada semana cuesta más de lo que paga{f' (y la 4ª ni siquiera es técnicamente alcanzable)' if n_alcanzables < 4 else ''}. El razonamiento «prima total {sum(primas[:n_alcanzables])} &gt; coste total {sum(coste_marginal):g}, acepto todas las alcanzables» deja el beneficio en {beneficio_todo:g} k€: **los totales esconden el óptimo**, porque mezclan semanas buenas con semanas ruinosas. La comparación correcta es siempre marginal contra marginal — el mismo principio que decide cuánto producir en microeconomía, aplicado al cronograma.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
primas_b = [8, 6, 7, 3]
primas_c = [8, 6, 9, 3]
def optimo_de(primas_x):
    margenes = [p - c for p, c in zip(primas_x, coste_marginal)]
    rentables = [i + 1 for i, m in enumerate(margenes) if m > 0]
    # el adelanto es secuencial: solo cuentan las semanas rentables alcanzables de forma contigua
    k = 0
    beneficio, mejor_k, mejor_b = 0.0, 0, 0.0
    for i, m in enumerate(margenes, 1):
        beneficio += m
        if beneficio > mejor_b:
            mejor_b, mejor_k = beneficio, i
    return mejor_k, mejor_b

opt_b, ben_b = optimo_de(primas_b)
opt_c, ben_c = optimo_de(primas_c)
Markdown(f'''Con la tercera semana a 7 k€ (primas {primas_b}): el óptimo {'pasa a' if opt_b != optimo else 'sigue en'} **{plural(opt_b, 'semana')}** (beneficio {ben_b:g} k€) — la tercera semana cuesta {coste_marginal[2]:g} y ahora paga 7, {'así que entra' if opt_b >= 3 else 'y sigue sin entrar'}. Si la tercera llegara a 9 (primas {primas_c}): óptimo **{plural(opt_c, 'semana')}** (beneficio {ben_c:g} k€) — con 9 &gt; {coste_marginal[2]:g}, la tercera ya se paga sola.

**Respuesta:** la regla es que el óptimo solo se mueve cuando cambian las primas de las semanas **en la frontera** (las primeras no rentables): subir la prima de una semana ya rentable engorda el beneficio pero no mueve el óptimo, y subir la de una semana muy posterior no sirve si las intermedias siguen siendo ruinosas, porque **las semanas se compran en orden**: no se puede pagar la cuarta sin haber pasado por la tercera. (Con una salvedad fina: si la suma de una semana mala y la siguiente buena es positiva, el paquete de las dos puede compensar — por eso el cálculo del óptimo mira el beneficio acumulado, no solo el signo de cada semana.)''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El número óptimo de semanas a comprimir se encuentra…', ['comparando el coste marginal de cada semana con su ingreso marginal', 'comparando el coste total con el ingreso total', 'llevando las actividades baratas a su tope', 'comprimiendo hasta que el proyecto iguale el plazo del cliente'],
     'Los totales mezclan semanas buenas y ruinosas; la decisión es incremental.'),
    ('El coste marginal del crashing crece porque…', ['se agotan las actividades baratas y los caminos críticos se multiplican', 'las primas son decrecientes', 'las actividades largas se acortan primero', 'el CUR crece con el tiempo'],
     'Con varias rutas críticas, cada semana exige pagar en todas a la vez.'),
    ('Subir la prima de una semana de adelanto que ya era rentable…', ['aumenta el beneficio pero no mueve el óptimo', 'mueve el óptimo una semana más allá', 'hace rentables las semanas siguientes', 'no cambia nada'],
     'El óptimo vive en la frontera: lo mueven las primas de las primeras semanas no rentables.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_17.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 17 — pagar por adelantar'))
muestra_test(preguntas_test)
