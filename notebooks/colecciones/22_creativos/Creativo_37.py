# ---
# title: Creativo 37
# subtitle: "el estimador optimista: calibrar con el pasado, corregir el plan y ver cambiar el camino crítico"
# coleccion: 22_creativos
# variante: reference-class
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
                   pinta_tikz, tanto_por_uno, muestra_test, display_normal_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
def criticas_txt(proyecto, duraciones):
    cal = proyecto.calendar(duraciones)
    return ' / '.join('–'.join(ordena_ruta(list(r), cal)) for r in proyecto.critical_path(duraciones).values())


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
# Su empresa monta **plantas de tratamiento de aguas**. Las estimaciones de duración las dan dos departamentos: **Ingeniería** (ING) y **Obra** (OBR). De los archivos de los últimos proyectos se rescatan diez actividades de cada departamento, con su duración estimada y la real (semanas):

# %%
#| tbl-cap: "Histórico de estimaciones de Ingeniería"
#| label: tbl-historicoIng
hist_ing = pd.DataFrame({'estimado': [10, 8, 12, 20, 15, 6, 9, 14, 11, 16],
                         'real': [14, 9, 16, 23, 20, 6, 12, 19, 12, 22]})
hist_ing.index = [f'ing-{i}' for i in range(1, 11)]
display(hist_ing.T)

#| tbl-cap: "Histórico de estimaciones de Obra"
#| label: tbl-historicoObr
hist_obr = pd.DataFrame({'estimado': [8, 12, 6, 15, 10, 9, 18, 7, 11, 14],
                         'real': [8, 13, 6, 16, 10, 8, 19, 7, 12, 14]})
hist_obr.index = [f'obr-{i}' for i in range(1, 11)]
display(hist_obr.T)

# %% [markdown]
# El plan del nuevo proyecto, con el departamento que estimó cada actividad (duraciones estimadas, en semanas), y un plazo contractual de **25 semanas**:

# %%
#| tbl-cap: "Plan del nuevo proyecto (estimaciones crudas)"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                      , predecessor, duration, dpto
    ('A'     , 'Implantación y accesos'        , '---'      , 4       , 'OBR'),
    ('B'     , 'Ingeniería básica'             , '---'      , 6       , 'ING'),
    ('C'     , 'Obra civil de los depósitos'   , 'A'        , 10      , 'OBR'),
    ('D'     , 'Ingeniería de detalle y compras', 'B'       , 7       , 'ING'),
    ('E'     , 'Montaje electromecánico'       , 'C,D'      , 6       , 'OBR'),
    ('F'     , 'Puesta en marcha y protocolos' , 'E'        , 3       , 'ING'),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'dpto']).set_index('activity')
datos_enunciado

# %%
pregunta_1 = "1. Calibre cada departamento con su histórico: media y desviación típica del cociente real/estimado. ¿Quién estima bien y quién es sistemáticamente optimista?  "
pregunta_2 = "2. Corrija el plan con los factores calibrados (duración corregida = estimada × media del cociente; σ = estimada × desviación del cociente) y recalcule la red. ¿Qué pasa con la duración y con el camino crítico?  "
pregunta_3 = "3. Calcule la probabilidad de cumplir las 25 semanas con el plan crudo (tomándolo al pie de la letra, con las σ corregidas) y con el plan corregido. ¿Qué ilusión vendía el plan crudo?  "
pregunta_4 = "4. Discuta tres límites del método: la elección de la clase de referencia, el tamaño de la muestra y el efecto Goodhart (¿qué harán los estimadores cuando sepan que se les corrige?).  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
plazo = 25
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Calibración de los dos departamentos"
#| label: tbl-calibracion
ratios_ing = hist_ing['real'] / hist_ing['estimado']
ratios_obr = hist_obr['real'] / hist_obr['estimado']
calibracion = pd.DataFrame({
    'ING': {'media del cociente real/estimado': ratios_ing.mean(), 'desv. típica del cociente': ratios_ing.std(ddof=1)},
    'OBR': {'media del cociente real/estimado': ratios_obr.mean(), 'desv. típica del cociente': ratios_obr.std(ddof=1)},
}).T
display(calibracion.round(3))

f_ing, s_ing = float(ratios_ing.mean()), float(ratios_ing.std(ddof=1))
f_obr, s_obr = float(ratios_obr.mean()), float(ratios_obr.std(ddof=1))

# %%
Markdown(f'''**Respuesta:** Obra estima de forma honesta (cociente medio {f_obr:.2f}, dispersión {s_obr:.2f}); Ingeniería es **sistemáticamente optimista**: sus actividades duran de media un **{pct(f_ing - 1)} más** de lo que estima (cociente {f_ing:.2f}), con una dispersión del {pct(s_ing)}. No es un estimador malo, es un estimador **sesgado**, y los sesgos sistemáticos son los corregibles: para eso sirve la vista exterior (*reference class*): sustituir «esta vez será distinto» por «¿cómo acabaron los parecidos?».''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
factores = {'ING': (f_ing, s_ing), 'OBR': (f_obr, s_obr)}
datos_corr = datos_proyecto.copy()
datos_corr['duracion_corregida'] = [f['duration'] * factores[f['dpto']][0] for _, f in datos_proyecto.iterrows()]
datos_corr['sd'] = [f['duration'] * factores[f['dpto']][1] for _, f in datos_proyecto.iterrows()]
dur_cruda = float(proyecto.duration(datos_proyecto['duration']))
dur_corr = float(proyecto.duration(datos_corr['duracion_corregida']))

#| tbl-cap: "El plan, crudo y corregido"
#| label: tbl-corregido
display(datos_corr[['dpto', 'duration', 'duracion_corregida', 'sd']].round(2))

# %%
#| fig-cap: "Gantt del plan corregido"
#| label: fig-ganttCorregido
_d = datos_corr.copy(); _d['duration'] = _d['duracion_corregida'].round(1)
_g, _dibujo = proyecto.gantt(_d.assign(duration=_d['duration'].round().astype(int)), 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''**Respuesta:** la duración pasa de **{dur_cruda:g}** a **{dur_corr:.1f} semanas**, y —más importante— **el camino crítico cambia**: crudo, {criticas_txt(proyecto, datos_proyecto['duration'])}; corregido, **{criticas_txt(proyecto, datos_corr['duracion_corregida'])}**. El plan crudo ponía la vigilancia en la obra civil; el calibrado la pone en la cadena de ingeniería, que es donde el sesgo histórico dice que se perderán las semanas. Corregir estimaciones no es solo alargar el plan: es **recolocar la atención**.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
def prob_plazo(duraciones, sds):
    R = proyecto.path_matrix(dummies=False)
    L = R @ duraciones.reindex(R.columns)
    V = R @ (sds.reindex(R.columns) ** 2)
    T = float(L.max()); sigma = float(np.sqrt(V[L == T].max()))
    return T, sigma, float(norm.cdf((plazo - T) / sigma))

T_crudo, s_crudo, p_crudo = prob_plazo(datos_proyecto['duration'].astype(float), datos_corr['sd'])
T_corr, s_corr, p_corr = prob_plazo(datos_corr['duracion_corregida'], datos_corr['sd'])

# %%
#| fig-cap: "El plazo de 25 semanas sobre la distribución corregida"
#| label: fig-normal
display_normal_tikz(T_corr, s_corr, hasta=plazo)

# %%
Markdown(f'''**Respuesta:** tomado al pie de la letra, el plan crudo (media {T_crudo:g}, σ {s_crudo:.2f}) prometía P(T ≤ {plazo}) = **{pct(p_crudo)}**; el corregido (media {T_corr:.1f}, σ {s_corr:.2f}) da **{pct(p_corr)}**. La ilusión del plan crudo no era una σ mal puesta sino la **media mal puesta**: el optimismo sistemático no es ruido que se compense, es un desplazamiento entero de la distribución. Por eso ningún colchón «del 10 %» aplicado a ciegas arregla un sesgo del {pct(f_ing - 1)} concentrado en la mitad de las actividades: hay que saber **de quién** es el sesgo.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta:**
#
# - **La clase de referencia:** corregir ingeniería con el histórico de ingeniería supone que las actividades nuevas se parecen a las archivadas. Si el nuevo proyecto usa una tecnología distinta, o el histórico mezcla proyectos con cliente exigente y sin él, el factor 1,25 puede ser tan ficticio como la estimación cruda. Elegir la clase («¿parecidos en qué?») es la decisión difícil del método, y es cualitativa.
# - **La muestra:** diez observaciones dan un factor con error apreciable (el error típico de la media del cociente es σ/√10 ≈ {0.14/np.sqrt(10):.3f}): la corrección es mejor que nada, pero merece intervalo, no veneración. Con tres observaciones, el método es astrología con hoja de cálculo.
# - **Goodhart:** cuando Ingeniería sepa que sus números se multiplican por 1,25, le costará poco estimar 8 donde antes decía 10, y el factor del año siguiente ya medirá otra cosa. Toda corrección conocida se convierte en objetivo y deja de medir. Antídotos: calibrar sobre **datos cerrados** (proyectos ya terminados, no estimaciones vivas), premiar la *exactitud* de las estimaciones (no su holgura ni su agresividad) y publicar la calibración de cada departamento — el mejor corrector del optimismo es saberse medido.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La corrección por clase de referencia consiste en…', ['multiplicar las estimaciones por el cociente real/estimado observado en trabajos comparables ya cerrados', 'añadir un porcentaje fijo de seguridad', 'usar la estimación pesimista del PERT', 'promediar estimaciones de varios expertos'],
     'La vista exterior: cómo acabaron los parecidos, no cómo se siente este.'),
    ('Un sesgo optimista sistemático en las estimaciones…', ['desplaza la media entera: no se arregla con una σ mayor ni con un colchón uniforme', 'es ruido que se compensa entre actividades', 'solo afecta a la varianza del plan', 'se corrige comprimiendo el camino crítico'],
     'No es dispersión, es desplazamiento — y puede cambiar el camino crítico.'),
    ('El efecto Goodhart aplicado a la calibración de estimadores predice que…', ['los factores de corrección conocidos degeneran: los estimadores ajustan sus números al corrector', 'las estimaciones mejoran al publicar los factores', 'los factores convergen a 1 con la muestra', 'la clase de referencia se hace más homogénea'],
     'Toda medida convertida en objetivo deja de medir.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_37.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 37 — el estimador optimista'))
muestra_test(preguntas_test)
