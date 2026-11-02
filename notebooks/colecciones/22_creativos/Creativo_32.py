# ---
# title: Creativo 32
# subtitle: "¿precio fijo o coste reembolsable? El mismo proyecto bajo tres contratos, con el coste simulado sobre la red"
# coleccion: 22_creativos
# variante: tipos-contrato-montecarlo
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
# Como cliente, usted va a contratar la **modernización de una subestación eléctrica**. El coste del contratista tiene una parte fija de **150 k€** (materiales) y una parte variable de **5 k€ por semana** de duración de los trabajos, que es incierta. La red:

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                 , predecessor, duration, sd
    ('A'     , 'Ingeniería y descargos'   , '---'      , 3       , 0.5),
    ('B'     , 'Obra civil y bancadas'    , 'A'        , 5       , 1.0),
    ('C'     , 'Suministro de celdas'     , 'A'        , 6       , 1.2),
    ('D'     , 'Montaje y conexionado'    , 'B,C'      , 4       , 0.8),
    ('E'     , 'Pruebas y energización'   , 'D'        , 2       , 0.4),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'sd']).set_index('activity')
datos_enunciado

# %% [markdown]
# El contratista ofrece tres fórmulas:
#
# - **FP (precio fijo cerrado):** 245 k€, pase lo que pase.
# - **CPFF (coste reembolsable + beneficio fijo):** el cliente paga el coste real más 18 k€ de beneficio.
# - **CPIF (coste reembolsable con incentivo):** coste objetivo 225 k€, beneficio objetivo 20 k€, reparto 50/50 de desviaciones, con beneficio acotado entre 8 y 32 k€.

# %%
pregunta_1 = "1. Simule la distribución del coste real del contratista (150 + 5·duración, con la duración por Montecarlo sobre la red): media, desviación típica y percentiles 10/50/90.  "
pregunta_2 = "2. Escriba cuánto paga el cliente bajo cada contrato en función del coste real, y obtenga por simulación la media y la desviación típica del pago del cliente con cada fórmula. ¿Cuál es la más barata en media? ¿Y la de menor varianza?  "
pregunta_3 = "3. Haga la misma tabla desde el lado del contratista (beneficio medio y su desviación). ¿Dónde está el riesgo en cada contrato? ¿Por qué el FP «cuesta más» en media?  "
pregunta_4 = "4. ¿Qué contrato recomendaría a un cliente con presupuesto cerrado e inflexible? ¿Y a uno con caja holgada que contrata diez proyectos como este al año? Justifique con las cifras.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
fijo, var_sem = 150.0, 5.0
precio_FP = 245.0
fee_CPFF = 18.0
obj_CPIF, fee_CPIF, share, fee_min, fee_max = 225.0, 20.0, 0.5, 8.0, 32.0
N = 20000
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
resultado = proyecto.monte_carlo({a: ('normal', f['duration'], f['sd']) for a, f in datos_proyecto.iterrows()},
                                 n_samples=N, seed=20261101)
coste = fijo + var_sem * resultado.tau_samples

#| tbl-cap: "Distribución del coste real del contratista"
#| label: tbl-coste
display(pd.Series({'media (k€)': coste.mean(), 'desv. típica (k€)': coste.std(ddof=1),
                   'P10': np.quantile(coste, 0.1), 'P50': np.quantile(coste, 0.5),
                   'P90': np.quantile(coste, 0.9)}).round(2).to_frame('coste real').T)

# %%
#| fig-cap: "Histograma del coste real"
#| label: fig-histograma
display_histograma_tikz(coste, media=float(coste.mean()))

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
fee_cpif = np.clip(fee_CPIF + share * (obj_CPIF - coste), fee_min, fee_max)
pagos = {
    'FP (245)': np.full_like(coste, precio_FP),
    'CPFF (coste + 18)': coste + fee_CPFF,
    'CPIF (50/50, fee 8–32)': coste + fee_cpif,
}

#| tbl-cap: "Pago del cliente bajo cada contrato"
#| label: tbl-pagos
tabla_pagos = pd.DataFrame({k: {'media (k€)': v.mean(), 'desv. típica (k€)': v.std(ddof=1),
                                'P90 (k€)': np.quantile(v, 0.9)} for k, v in pagos.items()}).T.round(2)
display(tabla_pagos)

# %%
barata = tabla_pagos['media (k€)'].idxmin()
segura = tabla_pagos['desv. típica (k€)'].idxmin()
Markdown(f'''Fórmulas del pago: FP → 245; CPFF → coste + 18; CPIF → coste + fee, con fee = 20 + 0,5·(225 − coste) acotado en [8, 32].

**Respuesta:** la más barata **en media** es **{barata}** ({tabla_pagos.loc[barata, 'media (k€)']:.1f} k€) y la de **menor varianza** es **{segura}** (σ = {tabla_pagos.loc[segura, 'desv. típica (k€)']:.1f}). No coinciden, y esa no-coincidencia es todo el problema de elegir contrato: media y varianza son dos precios distintos y cada fórmula compra una cosa.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
beneficios = {
    'FP (245)': precio_FP - coste,
    'CPFF (coste + 18)': np.full_like(coste, fee_CPFF),
    'CPIF (50/50, fee 8–32)': fee_cpif,
}

#| tbl-cap: "Beneficio del contratista bajo cada contrato"
#| label: tbl-beneficios
tabla_ben = pd.DataFrame({k: {'media (k€)': v.mean(), 'desv. típica (k€)': v.std(ddof=1),
                              'P(pérdida)': float((v < 0).mean())} for k, v in beneficios.items()}).T.round(3)
display(tabla_ben)

# %%
prima = precio_FP - (float(coste.mean()) + fee_CPFF)
Markdown(f'''**Respuesta:** la desviación típica del pago del cliente y la del beneficio del contratista son **la misma incertidumbre repartida**: en el FP toda la varianza del coste la soporta el contratista (su beneficio tiene σ = {tabla_ben.iloc[0]['desv. típica (k€)']:.1f} y una probabilidad de pérdida del {pct(float(tabla_ben.iloc[0]['P(pérdida)']))}); en el CPFF, toda la soporta el cliente; el CPIF la reparte al 50 % mientras el fee no toca sus topes. El FP cuesta más en media **precisamente por eso**: los {prima:.1f} k€ de diferencia entre 245 y el CPFF esperado son la **prima de riesgo** que el contratista cobra por asumir la varianza. Nadie carga con σ gratis: el riesgo siempre está en el precio, visible u oculto.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
p_excede_FP = float((pagos['CPFF (coste + 18)'] > precio_FP).mean())
Markdown(f'''**Respuesta:**
- **Cliente con presupuesto cerrado** (una administración con crédito aprobado de, digamos, 245): el **FP**. Paga {prima:.1f} k€ de prima en media, pero compra certidumbre total: con CPFF tendría un {pct(p_excede_FP)} de probabilidad de superar los 245 y no poder pagarlo — y para quien no puede absorber el exceso, esa cola vale más que la prima.
- **Cliente con caja holgada y diez proyectos al año**: el **CPFF o el CPIF**. Con diez proyectos, la ley de los grandes números hace su trabajo: las desviaciones se compensan entre proyectos y lo que importa es la media — pagar diez primas de riesgo de {prima:.1f} k€ es regalar {10 * prima:.0f} k€ al año por un seguro que su propia cartera ya le da. (Con el matiz del CPFF puro: sin incentivo, conviene vigilar el coste de otra forma — informes, auditoría — o preferir el CPIF, que alinea algo al contratista por el camino.)

La regla: la transferencia de riesgo se compra, y conviene comprarla **solo cuando la varianza duele más que la prima** — exactamente el mismo criterio del seguro.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La prima que encarece un precio fijo frente a un coste reembolsable es…', ['el precio de la varianza que el contratista acepta soportar', 'el beneficio objetivo', 'un margen comercial arbitrario', 'el coste de los materiales'],
     'Nadie carga con σ gratis: el riesgo siempre está en el precio.'),
    ('Para un cliente que contrata muchos proyectos similares al año, lo racional suele ser…', ['no pagar primas de riesgo: su cartera ya diversifica la varianza', 'el precio fijo en todos', 'el contrato de menor varianza por proyecto', 'alternar fórmulas'],
     'Los grandes números compensan desviaciones: importa la media, no la varianza por proyecto.'),
    ('En un CPIF con el fee acotado, cuando el coste real excede el tope…', ['el contrato se comporta como un CPFF con el fee mínimo: el riesgo vuelve al cliente', 'el contratista absorbe todo el exceso', 'el contrato se rescinde', 'el reparto pasa a 70/30'],
     'Fuera de la banda del incentivo, el reparto muere y paga el cliente.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_32.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 32 — precio fijo o coste reembolsable'))
muestra_test(preguntas_test)
