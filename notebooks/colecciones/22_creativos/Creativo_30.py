# ---
# title: Creativo 30
# subtitle: "la licitación: Montecarlo sobre la red, un modelo de competencia y el precio que maximiza el beneficio esperado"
# coleccion: 22_creativos
# variante: pricing-licitacion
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
                   pinta_tikz, tanto_por_uno, muestra_test, display_histograma_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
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
# Su constructora prepara la oferta para un **paso inferior bajo el ferrocarril**. El coste tiene dos partes: **costes directos de 160 k€** (bien conocidos) y **costes indirectos de 6 k€ por semana** de duración de la obra, que es incierta. La red y las estimaciones (medias y desviaciones típicas, en semanas):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                    , predecessor, duration, sd
    ('A'     , 'Desvíos y protecciones'      , '---'      , 3       , 1.2),
    ('B'     , 'Tablestacado y excavación'   , 'A'        , 6       , 3.0),
    ('C'     , 'Prefabricación del cajón'    , 'A'        , 7       , 2.0),
    ('D'     , 'Hinca y ejecución del paso'  , 'B,C'      , 4       , 2.5),
    ('E'     , 'Reposiciones y acabados'     , 'D'        , 3       , 1.5),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'sd']).set_index('activity')
datos_enunciado

# %% [markdown]
# Sobre la competencia, el departamento comercial ha calibrado con las últimas licitaciones un modelo sencillo: la **mejor oferta rival** se comporta como una normal de media **300 k€** y desviación típica **15 k€**; se gana la obra si nuestro precio queda por debajo de la mejor rival (empates, irrelevantes).

# %%
pregunta_1 = "1. Obtenga por Montecarlo la distribución del coste total de la obra (directos + indirectos × duración): media, desviación típica y percentiles 50 y 90. Dibuje el histograma.  "
pregunta_2 = "2. Modele la probabilidad de ganar en función del precio ofertado y dibújela. ¿Qué probabilidad hay de ganar ofertando al coste medio? ¿Y 30 k€ por encima?  "
pregunta_3 = "3. Encuentre el precio que maximiza el beneficio esperado E[π] = P(ganar) · (precio − coste esperado) sobre una malla de precios, y dibuje la curva. ¿Qué margen y qué probabilidad de ganar tiene el óptimo?  "
pregunta_4 = "4. Al precio óptimo: ¿qué probabilidad hay de perder dinero *si se gana* la obra? ¿Cambiaría su oferta esa cifra? Comente la tensión entre maximizar el beneficio esperado y controlar el riesgo de la obra ganada.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
directos, indirectos_sem = 160.0, 6.0
rival_mu, rival_sigma = 300.0, 15.0
N = 20000
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT con las duraciones medias"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
resultado = proyecto.monte_carlo({a: ('normal', f['duration'], f['sd']) for a, f in datos_proyecto.iterrows()},
                                 n_samples=N, seed=20261031)
costes = directos + indirectos_sem * resultado.tau_samples
coste_medio, coste_sd = float(costes.mean()), float(costes.std(ddof=1))

#| tbl-cap: "Distribución del coste total (Montecarlo)"
#| label: tbl-coste
tabla_coste = pd.Series({'media (k€)': coste_medio, 'desv. típica (k€)': coste_sd,
                         'P50 (k€)': float(np.quantile(costes, 0.5)), 'P90 (k€)': float(np.quantile(costes, 0.9))})
display(tabla_coste.round(2).to_frame('coste total').T)

# %%
#| fig-cap: "Histograma del coste total de la obra"
#| label: fig-histograma
display_histograma_tikz(costes, media=coste_medio)

# %%
Markdown(f'''**Respuesta:** el coste total es {directos:.0f} + {indirectos_sem:.0f}·τ, con τ la duración simulada de la red (media {resultado.tau_mean:.2f}, σ {resultado.tau_std:.2f} semanas — ligeramente más que las {int(proyecto.duration(datos_proyecto['duration']))} del cálculo con medias, por el sesgo de convergencia de las dos ramas B y C). Resultado: media **{coste_medio:.1f} k€**, σ {coste_sd:.1f}, P90 **{float(np.quantile(costes, 0.9)):.1f} k€**.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
def p_ganar(precio):
    return float(1 - norm.cdf((precio - rival_mu) / rival_sigma))

# %%
#| fig-cap: "Probabilidad de ganar según el precio ofertado"
#| label: fig-pganar
precios = np.arange(245, 346, 1.0)
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(precios, [p_ganar(p) for p in precios])
ax.set_xlabel('precio ofertado (k€)'); ax.set_ylabel('P(ganar)'); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
Markdown(f'''**Respuesta:** P(ganar | precio p) = P(mejor rival &gt; p) = 1 − Φ((p − {rival_mu:.0f})/{rival_sigma:.0f}). Ofertando al coste medio ({coste_medio:.0f} k€): P = **{pct(p_ganar(coste_medio))}** — casi segura, y sin margen: ganar mucho no es el objetivo; ganar *ganando dinero*, sí. A {coste_medio + 30:.0f} k€: P = **{pct(p_ganar(coste_medio + 30))}**.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
beneficio_esperado = np.array([p_ganar(p) * (p - coste_medio) for p in precios])
optimo = float(precios[int(beneficio_esperado.argmax())])

#| fig-cap: "Beneficio esperado de la oferta según el precio"
#| label: fig-beneficio
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(precios, beneficio_esperado)
ax.axvline(optimo, color='red', linestyle='--', label=f'óptimo: {optimo:.0f} k€')
ax.set_xlabel('precio ofertado (k€)'); ax.set_ylabel('E[beneficio] (k€)'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
Markdown(f'''**Respuesta:** el máximo de E[π] = P(ganar)·(p − {coste_medio:.1f}) está en **p* = {optimo:.0f} k€**, con margen esperado de {optimo - coste_medio:.1f} k€, P(ganar) = {pct(p_ganar(optimo))} y beneficio esperado de **{float(beneficio_esperado.max()):.2f} k€** por licitación. La curva muestra el equilibrio del oficio de ofertar: por debajo, se gana casi siempre obras que apenas dejan nada; por encima, se dejan de ganar obras magníficas. Este cálculo, repetido licitación tras licitación, es la política de precios de la empresa: el beneficio esperado por oferta, multiplicado por las ofertas del año, es la cuenta de resultados.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
p_perder_si_gana = float((costes > optimo).mean())
colchon_p90 = float(np.quantile(costes, 0.9))
Markdown(f'''**Respuesta:** si se gana a p* = {optimo:.0f} k€, se pierde dinero cuando el coste real supera el precio: P(coste &gt; {optimo:.0f}) = **{pct(p_perder_si_gana)}**. (En rigor habría que condicionar a ganar; con el coste propio independiente de la oferta rival, la cifra es la misma.) ¿Cambiaría la oferta? Depende de quién responda: el **maximizador de valor esperado**, no — ya está en su óptimo y esa probabilidad de pérdida está descontada en la media; la **empresa que no puede absorber una obra en pérdidas** (caja justa, aval comprometido), sí: preferirá ofertar más cerca del P90 del coste ({colchon_p90:.0f} k€), aceptando ganar menos veces a cambio de no ganar nunca una ruina. La tensión es la de siempre — valor esperado contra supervivencia — con un matiz propio de las licitaciones: cuanto más bajo se oferta, más veces se gana **precisamente en los escenarios en que los rivales, que algo saben, no quisieron bajar** (la maldición del ganador, versión obra civil). El percentil del coste al que se oferta es, en el fondo, la declaración del apetito de riesgo de la casa.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El precio óptimo de una oferta maximiza…', ['P(ganar) × margen: el equilibrio entre ganar obras y ganar dinero', 'la probabilidad de ganar', 'el margen unitario', 'el número de obras ganadas al año'],
     'Ni ganar siempre sin margen ni márgenes magníficos de obras que no se ganan.'),
    ('La distribución del coste de una obra con indirectos por semana se obtiene…', ['simulando la duración de la red y transformándola: coste = directos + indirectos·τ', 'sumando los costes medios de las actividades', 'del camino crítico determinista', 'de la oferta más baja de la competencia'],
     'La incertidumbre de plazo se convierte en incertidumbre de coste a través de los indirectos.'),
    ('Ofertar con el coste al percentil 90 en lugar de a la media refleja…', ['menor apetito de riesgo: se gana menos veces a cambio de no ganar obras en pérdidas', 'un error: siempre se oferta a la media', 'mayor agresividad comercial', 'la maldición del ganador'],
     'El percentil elegido declara cuánta pérdida puede absorber la casa.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_30.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 30 — la licitación'))
muestra_test(preguntas_test)
