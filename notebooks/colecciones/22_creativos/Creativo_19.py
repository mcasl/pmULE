# ---
# title: Creativo 19
# subtitle: "dos equipos, un camino crítico: fast-tracking contra crashing, con el retrabajo puesto en números"
# coleccion: 22_creativos
# variante: fasttrack-vs-crashing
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
# Un proyecto de **utillaje de estampación** llega tarde antes de empezar: el plan da 14 semanas y el cliente necesita la pieza en la **semana 12**, con penalización de **6 k€ por semana** de retraso. El plan (duraciones en semanas):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                     , predecessor, duration
    ('A'     , 'Especificación con el cliente', '---'      , 2       ),
    ('X'     , 'Diseño de detalle del útil'   , 'A'        , 4       ),
    ('Y'     , 'Fabricación y ajuste'         , 'X'        , 6       ),
    ('Z'     , 'Pruebas de estampación'       , 'Y'        , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# Hay dos maneras de ganar las dos semanas que faltan, y las dos tocan la pareja X–Y:
#
# - **Crashing:** el taller puede acortar la fabricación (Y) de 6 a 4 semanas metiendo un segundo turno, por **9 k€** en total.
# - **Fast-tracking:** fabricar las placas base con el diseño al 60 % — es decir, **solapar las 2 últimas semanas de X con el arranque de Y** (dos equipos trabajando a la vez). No cuesta dinero directo, pero si el diseño cambia en esas dos semanas hay retrabajo: probabilidad estimada del **25 %** de tener que rehacer parte de la fabricación, añadiendo **3 semanas** a Y.

# %%
pregunta_1 = "1. Calcule la red del plan: ¿cuántas semanas hay que ganar y dónde (qué actividades son candidatas)?  "
pregunta_2 = "2. Evalúe el crashing: duración resultante, coste directo y coste total frente al plazo.  "
pregunta_3 = "3. Evalúe el fast-tracking con un árbol de dos escenarios (sin y con retrabajo): duración y penalización en cada rama, y duración y coste total **esperados**.  "
pregunta_4 = "4. ¿Qué probabilidad de retrabajo dejaría indiferente entre las dos opciones? ¿Y conviene aplicar las dos a la vez? Formule la recomendación con el criterio del mínimo coste esperado y una línea sobre el riesgo.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
plazo, pen = 12, 6
coste_crash, semanas_crash = 9, 2
p_retrabajo, semanas_retrabajo, solape = 0.25, 3, 2
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
duracion = int(proyecto.duration(datos_proyecto['duration']))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Gantt del plan"
#| label: fig-gantt
_g, _dibujo = proyecto.gantt(datos_proyecto, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''**Respuesta:** la red es una sola cadena ({criticas_txt(proyecto, datos_proyecto['duration'])}): todo es crítico y hay que ganar **{duracion - plazo} semanas** en alguna de sus actividades. Las palancas ofrecidas actúan sobre X–Y, el tramo largo del medio; A y Z no tienen oferta de aceleración.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
d_crash = datos_proyecto['duration'].copy(); d_crash['Y'] -= semanas_crash
dur_crash = int(proyecto.duration(d_crash))
pen_crash = pen * max(0, dur_crash - plazo)
total_crash = coste_crash + pen_crash
Markdown(f'''**Respuesta:** con Y en {int(d_crash['Y'])} semanas el proyecto dura **{dur_crash}**: llega justo al plazo, sin penalización. Coste total: {coste_crash} + {pen_crash} = **{total_crash} k€**, cierto y sin incertidumbre. El crashing compra las dos semanas con dinero.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
dur_ft_bien = duracion - solape
d_mal = datos_proyecto['duration'].copy(); d_mal['Y'] += semanas_retrabajo
dur_ft_mal = int(proyecto.duration(d_mal)) - solape
pen_bien = pen * max(0, dur_ft_bien - plazo)
pen_mal = pen * max(0, dur_ft_mal - plazo)
dur_esp = (1 - p_retrabajo) * dur_ft_bien + p_retrabajo * dur_ft_mal
coste_esp_ft = (1 - p_retrabajo) * pen_bien + p_retrabajo * pen_mal

#| tbl-cap: "El árbol del fast-tracking"
#| label: tbl-arbol
arbol = pd.DataFrame([
    ('sin retrabajo', 1 - p_retrabajo, dur_ft_bien, pen_bien),
    (f'con retrabajo (+{semanas_retrabajo} sem en Y)', p_retrabajo, dur_ft_mal, pen_mal),
], columns=['escenario', 'probabilidad', 'duración (sem)', 'penalización (k€)']).set_index('escenario')
display(arbol)

# %%
Markdown(f'''El solape adelanta {solape} semanas en cualquier caso; el retrabajo, si llega, devuelve {semanas_retrabajo}. Esperados:

- duración esperada = {1 - p_retrabajo:.2f}·{dur_ft_bien} + {p_retrabajo:.2f}·{dur_ft_mal} = **{dur_esp:.2f} semanas**;
- coste esperado = {1 - p_retrabajo:.2f}·{pen_bien} + {p_retrabajo:.2f}·{pen_mal} = **{coste_esp_ft:.2f} k€** (todo penalización: el solape no tiene coste directo).

**Respuesta:** el fast-tracking entrega en la semana {dur_ft_bien} tres de cada cuatro veces, y en la {dur_ft_mal} la cuarta; en esperanza cuesta **{coste_esp_ft:.2f} k€** frente a los {total_crash} del crashing.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
# Indiferencia: p* · pen_mal = coste_crash (con pen_bien = 0)
p_indif = coste_crash / pen_mal if pen_mal > 0 else np.nan
# Las dos a la vez: crash (Y−2) + solape (−2) → 10; con retrabajo: Y−2+3 → 13 − solape 2 = 11
d_ambas = datos_proyecto['duration'].copy(); d_ambas['Y'] += semanas_retrabajo - semanas_crash
dur_ambas_bien = dur_crash - solape
dur_ambas_mal = int(proyecto.duration(d_ambas)) - solape
coste_ambas = coste_crash + (1 - p_retrabajo) * pen * max(0, dur_ambas_bien - plazo) + p_retrabajo * pen * max(0, dur_ambas_mal - plazo)

#| tbl-cap: "Las tres estrategias"
#| label: tbl-estrategias
estrategias = pd.DataFrame([
    ('no hacer nada', duracion, pen * (duracion - plazo)),
    ('crashing', dur_crash, total_crash),
    ('fast-tracking', round(dur_esp, 2), round(coste_esp_ft, 2)),
    ('las dos a la vez', round((1 - p_retrabajo) * dur_ambas_bien + p_retrabajo * dur_ambas_mal, 2), round(coste_ambas, 2)),
], columns=['estrategia', 'duración (esperada)', 'coste total esperado (k€)']).set_index('estrategia')
display(estrategias)

# %%
mejor = estrategias['coste total esperado (k€)'].idxmin()
Markdown(f'''**Indiferencia:** el fast-tracking cuesta p·{pen_mal} (solo paga en la rama mala) y el crashing {coste_crash}; empatan en p* = {coste_crash}/{pen_mal} = **{p_indif:.2f}**. Con la estimación actual (p = {p_retrabajo}), el fast-tracking va por delante; si el diseñador confesara que el diseño está más verde de lo dicho (p &gt; {p_indif:.0%}), la balanza se invierte — la decisión entera descansa en una probabilidad estimada, y conviene saber cuán sensible es.

**¿Las dos a la vez?** Ganarían 4 semanas cuando solo hacen falta {duracion - plazo}: se paga el crashing entero ({coste_crash} k€) para llegar {plazo - dur_ambas_bien} semanas antes de un plazo que no da prima, aunque de propina la rama mala queda cubierta (fin en {dur_ambas_mal}). Total esperado: {coste_ambas:.2f} k€ — {'mejor' if coste_ambas < min(total_crash, coste_esp_ft) else 'peor'} que la mejor opción simple.

**Respuesta:** por mínimo coste esperado, **{mejor}** ({estrategias.loc[mejor, 'coste total esperado (k€)']:.2f} k€). Línea de riesgo para el comité: el fast-tracking es más barato en esperanza pero concentra un 25 % de probabilidad de entregar en la semana {dur_ft_mal}; el crashing paga {total_crash} k€ por la certeza. Elegir entre ambos es fijar el precio que la empresa pone a dormir tranquila.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La diferencia estructural entre crashing y fast-tracking es…', ['el crashing paga un coste cierto; el fast-tracking, un riesgo de retrabajo', 'el crashing actúa sobre actividades no críticas', 'el fast-tracking requiere más presupuesto', 'el crashing cambia las prelaciones'],
     'Dinero cierto contra riesgo: por eso la comparación correcta es en valor esperado.'),
    ('La probabilidad de retrabajo que deja indiferente entre solapar y acelerar se obtiene…', ['igualando el coste cierto del crashing al coste esperado de la rama mala del solape', 'dividiendo las semanas ganadas entre las perdidas', 'con la desviación típica del camino crítico', 'no existe: son opciones incomparables'],
     'p* = coste del crashing / penalización de la rama mala.'),
    ('Aplicar crashing y fast-tracking a la vez cuando solo faltan 2 semanas…', ['compra semanas que el contrato no paga: solo se justifica como cobertura del riesgo', 'es siempre lo óptimo: más margen', 'es imposible: son incompatibles', 'duplica el riesgo de retrabajo'],
     'Ganar más plazo del necesario no da prima; puede valer como seguro, y eso se calcula.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_19.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 19 — dos equipos, un camino crítico'))
muestra_test(preguntas_test)
