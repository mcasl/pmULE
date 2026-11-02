# ---
# title: Creativo 25
# subtitle: "el SPI que siempre acaba en 1: earned schedule, o por qué el proyecto retrasado parecía curado"
# coleccion: 22_creativos
# variante: earned-schedule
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
# Un proyecto de **despliegue de una red de sensores** tiene una duración planificada de **12 meses** y un BAC de **600 k€**. Las curvas acumuladas de valor planificado (PV) y de valor ganado (EV), mes a mes hasta el mes 11, son:

# %%
#| tbl-cap: "PV y EV acumulados (k€)"
#| label: tbl-datosEnunciado
meses = list(range(1, 13))
PV_acum = [30, 80, 140, 210, 280, 350, 420, 480, 530, 570, 590, 600]
EV_acum = [22, 62, 112, 172, 232, 295, 358, 420, 478, 528, 572]   # hasta el mes 11
curvas = pd.DataFrame({'mes': meses, 'PV acumulado': PV_acum}).set_index('mes')
curvas['EV acumulado'] = pd.Series(dict(zip(range(1, 12), EV_acum)))
curvas.T

# %% [markdown]
# En el comité del mes 11, el director presenta el SPI = EV/PV = 572/590 = **0,97** y concluye: «el retraso de mitad de año está prácticamente recuperado; entregaremos en plazo». A usted, que recuerda el proyecto claramente retrasado en junio, el 0,97 le huele raro.

# %%
pregunta_1 = "1. Calcule la serie mensual del SPI clásico (EV/PV). ¿Qué forma tiene? Demuestre por qué el SPI de coste tiende a 1 al final de **todo** proyecto, llegue tarde o no.  "
pregunta_2 = "2. Calcule el *earned schedule* del mes 11: ES = instante en que el plan preveía haber producido el EV actual (interpole en la curva de PV). Obtenga el SPI en tiempo, SPI_t = ES/AT, y el retraso real en meses.  "
pregunta_3 = "3. Pronostique la duración final con ambos índices (12/SPI y 12/SPI_t). ¿Cuál es creíble y por qué? ¿Qué debería responder el comité al director?  "
pregunta_4 = "4. Trace la serie mensual de ambos índices. ¿Hasta qué tramo del proyecto son parecidos y desde cuándo el SPI de coste deja de ser un indicador de plazos? Formule la regla práctica.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
PD, BAC = 12, 600
AT = 11
pv = pd.Series(PV_acum, index=meses, dtype=float)
ev = pd.Series(EV_acum, index=range(1, AT + 1), dtype=float)

def earned_schedule(valor_ev, pv_serie):
    '''ES: mes (fraccionario) en que la curva PV alcanza el valor de EV dado (interpolación lineal).'''
    previos = pv_serie[pv_serie <= valor_ev]
    if len(previos) == 0:
        return valor_ev / float(pv_serie.iloc[0])
    m = int(previos.index[-1])
    if m == pv_serie.index[-1]:
        return float(m)
    return m + (valor_ev - float(pv_serie[m])) / (float(pv_serie[m + 1]) - float(pv_serie[m]))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "SPI clásico mes a mes"
#| label: tbl-spi
spi = (ev / pv.loc[ev.index]).round(3)
display(spi.to_frame('SPI = EV/PV').T)

# %%
Markdown(f'''**Respuesta:** el SPI ronda {spi[6]:.2f} a mitad del proyecto (el retraso «visible» de junio) y después **sube solo**, hasta el {spi.iloc[-1]:.2f} del mes 11, sin que el proyecto haya recuperado nada. No es que el proyecto corra más: es aritmética. Al final de cualquier proyecto EV → BAC (el trabajo acaba haciéndose todo) y PV → BAC (el plan también termina), de modo que SPI = EV/PV → BAC/BAC = **1 siempre**, aunque se entregue con años de retraso. En el último tercio, el denominador se va aplanando (el plan ya casi no añade valor por mes) mientras el EV sigue subiendo: el índice «mejora» por diseño. Un indicador que acaba en 1 pase lo que pase no puede medir el retraso final.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
EV_11 = float(ev[AT])
ES_11 = earned_schedule(EV_11, pv)
SPI_t = ES_11 / AT
m_es = int(ES_11)
Markdown(f'''El EV del mes 11 es {EV_11:.0f} k€. El plan alcanzaba ese valor entre los meses {m_es} (PV = {pv[m_es]:.0f}) y {m_es + 1} (PV = {pv[m_es + 1]:.0f}):

ES = {m_es} + ({EV_11:.0f} − {pv[m_es]:.0f}) / ({pv[m_es + 1]:.0f} − {pv[m_es]:.0f}) = **{ES_11:.2f} meses**

**Respuesta:** el proyecto ha producido, en 11 meses, lo que el plan preveía para el mes {ES_11:.2f}: SPI_t = ES/AT = {ES_11:.2f}/{AT} = **{SPI_t:.3f}**, es decir, un retraso real de AT − ES = **{AT - ES_11:.1f} meses** — no las «casi cero» que sugiere el 0,97. El *earned schedule* mide el adelanto o retraso **en el eje del tiempo** (horizontal en la curva S), donde el SPI clásico lo mide en el eje del dinero (vertical), que al final se queda sin escala.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
dur_spi = PD / float(spi.iloc[-1])
dur_spit = PD / SPI_t
Markdown(f'''- Con el SPI de coste: 12/{spi.iloc[-1]:.2f} = **{dur_spi:.1f} meses** («casi en plazo»).
- Con el SPI en tiempo: 12/{SPI_t:.3f} = **{dur_spit:.1f} meses**.

**Respuesta:** el creíble es el del *earned schedule* ({dur_spit:.1f} meses, un mes largo de retraso): es coherente con la historia del proyecto (el retraso de junio no se recuperó: el EV de cada mes sigue por debajo del PV de ese mes en el eje temporal) y con el sentido común de que faltan {BAC - EV_11:.0f} k€ de trabajo a un ritmo observado de ≈{float(ev.diff().dropna().tail(3).mean()):.0f} k€/mes. Al director: «el 0,97 no mide la recuperación, mide que el proyecto se acaba; la fecha realista es {dur_spit:.1f} meses y conviene avisar al cliente hoy, no en el mes 12».''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| fig-cap: "SPI de coste frente a SPI en tiempo, mes a mes"
#| label: fig-indices
spit_serie = pd.Series({m: earned_schedule(float(ev[m]), pv) / m for m in ev.index})
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(spi.index, spi.values, 'o-', label='SPI = EV/PV (coste)')
ax.plot(spit_serie.index, spit_serie.values, 's-', label='SPI_t = ES/AT (tiempo)')
ax.axhline(1, color='gray', linestyle='--', linewidth=0.8)
ax.set_xlabel('mes'); ax.set_ylabel('índice'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
#| tbl-cap: "Las dos series"
#| label: tbl-series
display(pd.DataFrame({'SPI (coste)': spi, 'SPI_t (tiempo)': spit_serie.round(3)}).T)

# %%
Markdown(f'''**Respuesta:** hasta aproximadamente los **dos primeros tercios** del plazo las dos series cuentan lo mismo (ambas rondan {spi.iloc[5]:.2f} en el mes 6): mientras la curva de PV sube con pendiente sana, medir en vertical o en horizontal da parecido. Desde el mes ≈8, el PV se aplana y el SPI de coste emprende su subida ritual hacia 1 mientras el SPI_t se queda contando el retraso verdadero ({spit_serie.iloc[-1]:.2f}). Regla práctica: **el SPI de coste sirve como indicador de plazos solo en el primer y segundo tercio del proyecto; en el tramo final, los plazos se miden con *earned schedule* (o directamente con la red)**. Y una corolario de auditoría: desconfíe de todo proyecto cuyo SPI «mejora» justo cuando se acerca el final.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El SPI clásico (EV/PV) de todo proyecto terminado vale…', ['1, haya acabado en plazo o con años de retraso', 'menos de 1 si acabó tarde', 'más de 1 si acabó pronto', 'el cociente duración real/planificada'],
     'EV → BAC y PV → BAC: el cociente acaba en 1 por construcción.'),
    ('El earned schedule (ES) de un instante AT es…', ['el instante en que el plan preveía haber producido el EV actual', 'el EV dividido por el PV', 'el retraso en k€', 'el PV pendiente'],
     'Se mide en horizontal sobre la curva S: tiempo contra tiempo.'),
    ('Como indicador de plazos, el SPI de coste es fiable…', ['en los dos primeros tercios del proyecto; al final hay que pasar a ES o a la red', 'durante todo el proyecto', 'solo si el CPI es estable', 'nunca'],
     'Mientras el PV tiene pendiente, vertical y horizontal se parecen; al aplanarse, no.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_25.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 25 — el SPI que siempre acaba en 1'))
muestra_test(preguntas_test)
