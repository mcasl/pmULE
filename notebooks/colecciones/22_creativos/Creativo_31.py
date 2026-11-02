# ---
# title: Creativo 31
# subtitle: "el punto de asunción total: dónde cambia de dueño el riesgo en un contrato FPIF"
# coleccion: 22_creativos
# variante: contratos-pta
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
# Para el **desarrollo de un banco de ensayos**, cliente y contratista firman un contrato de **precio fijo con incentivos (FPIF)** con estos parámetros (k€):
#
# | parámetro | valor |
# |---|---|
# | coste objetivo (*target cost*) | 200 |
# | beneficio objetivo (*target fee*) | 24 |
# | precio objetivo (*target price*) | 224 |
# | **precio techo** (*ceiling price*) | **240** |
# | fórmula de reparto (*share ratio*, cliente/contratista) | **70/30** |
#
# Funcionamiento: por cada euro que el coste real quede **por debajo** del objetivo, el beneficio del contratista sube 0,30 €; por cada euro **por encima**, baja 0,30 € — hasta que el precio total (coste + beneficio) alcanza el techo, a partir del cual **el cliente no paga más de 240** y todo sobrecoste adicional lo absorbe el contratista entero.

# %%
pregunta_1 = "1. Defina y calcule el punto de asunción total (PTA): el coste real a partir del cual cada euro de sobrecoste lo paga íntegramente el contratista. Interprete la fórmula.  "
pregunta_2 = "2. Construya la tabla y la gráfica del contrato: para costes reales entre 160 y 260 k€, precio pagado por el cliente y beneficio del contratista. Verifique el cambio de pendiente en el PTA.  "
pregunta_3 = "3. Analice los incentivos: ¿qué le conviene hacer al contratista con los costes antes del PTA y después? ¿Qué comportamientos debe vigilar el cliente cuando el proyecto ronda el PTA?  "
pregunta_4 = "4. Compare el FPIF con un precio fijo cerrado de 224 y con un coste reembolsable con beneficio fijo de 24 (CPFF), en dos escenarios: coste real 180 y coste real 250. ¿Quién paga qué en cada caso y qué contrato protege a quién?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
coste_obj, fee_obj, techo = 200.0, 24.0, 240.0
precio_obj = coste_obj + fee_obj
share_cliente, share_contratista = 0.70, 0.30

def contrato_fpif(coste):
    fee = fee_obj + share_contratista * (coste_obj - coste)
    precio = coste + fee
    if precio > techo:
        precio = techo
        fee = techo - coste
    return precio, fee

PTA = (techo - precio_obj) / share_cliente + coste_obj

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
Markdown(f'''Mientras el techo no actúa, de cada euro de sobrecoste el cliente paga su parte (1 − 0,30 = {share_cliente}: el euro entero menos lo que recupera bajando el beneficio del contratista). El precio sube por tanto a razón de {share_cliente} €/€ de sobrecoste, partiendo del precio objetivo ({precio_obj:.0f}). El techo ({techo:.0f}) se alcanza cuando {share_cliente}·(coste − {coste_obj:.0f}) = {techo:.0f} − {precio_obj:.0f}, es decir:

$$PTA = \\frac{{techo − precio\\ objetivo}}{{parte\\ del\\ cliente}} + coste\\ objetivo = \\frac{{{techo:.0f} − {precio_obj:.0f}}}{{{share_cliente}}} + {coste_obj:.0f} = \\mathbf{{{PTA:.2f}\\ k€}}$$

**Respuesta:** el PTA es **{PTA:.2f} k€** de coste real. Hasta ahí, cliente y contratista comparten el sobrecoste 70/30; a partir de ahí, el precio está clavado en el techo y **cada euro adicional de coste es un euro menos de beneficio del contratista** (o un euro más de pérdida). El PTA es la frontera donde el contrato de incentivos se convierte, de hecho, en un precio fijo.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "El contrato, coste a coste"
#| label: tbl-contrato
costes = np.arange(160, 261, 10.0)
filas = []
for c in costes:
    precio, fee = contrato_fpif(c)
    filas.append({'coste real': c, 'beneficio del contratista': round(fee, 1), 'precio del cliente': round(precio, 1),
                  'zona': 'reparto 70/30' if c <= PTA else 'techo: todo al contratista'})
tabla = pd.DataFrame(filas).set_index('coste real')
display(tabla)

# %%
#| fig-cap: "Beneficio del contratista según el coste real: la pendiente se rompe en el PTA"
#| label: fig-pta
cc = np.arange(160, 261, 1.0)
fees = [contrato_fpif(c)[1] for c in cc]
precios = [contrato_fpif(c)[0] for c in cc]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
ax[0].plot(cc, fees); ax[0].axvline(PTA, color='red', linestyle='--', label=f'PTA = {PTA:.1f}')
ax[0].axhline(0, color='gray', linewidth=0.8)
ax[0].set_xlabel('coste real (k€)'); ax[0].set_ylabel('beneficio contratista (k€)'); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].plot(cc, precios, color='seagreen'); ax[1].axvline(PTA, color='red', linestyle='--')
ax[1].axhline(techo, color='gray', linewidth=0.8)
ax[1].set_xlabel('coste real (k€)'); ax[1].set_ylabel('precio del cliente (k€)'); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
pendiente_antes = (contrato_fpif(PTA - 10)[1] - contrato_fpif(PTA - 20)[1]) / 10
pendiente_despues = (contrato_fpif(PTA + 20)[1] - contrato_fpif(PTA + 10)[1]) / 10
coste_fee_cero = techo  # fee = techo − coste = 0 cuando coste = techo
Markdown(f'''**Respuesta:** antes del PTA, el beneficio cae a razón de **{-pendiente_antes:.2f}** por euro de sobrecoste (el share del contratista); después, a razón de **{-pendiente_despues:.2f}** (lo absorbe todo). El beneficio se anula cuando el coste alcanza el techo ({coste_fee_cero:.0f} k€) y a partir de ahí el contratista **pierde dinero ejecutando**. El precio del cliente, simétricamente, sube con pendiente {share_cliente} hasta el PTA y queda plano en {techo:.0f} después: eso es «techo».''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %% [markdown]
# **Respuesta:** antes del PTA el contrato funciona: cada euro ahorrado le deja 0,30 al contratista, así que le conviene **gestionar el coste** (y al cliente le conviene ese esfuerzo: recupera 0,70). Cruzado el PTA, los incentivos se deforman:
#
# - Al contratista en zona de techo ya no le rinde el ahorro fino: le rinde **cortar por lo sano** — calidad, alcance interpretable, reclamaciones. Es racional: cada euro es suyo.
# - Aparece el incentivo a **reclasificar costes** (imputar al contrato cambios y extras que lo saquen del techo) y a pedir modificaciones de alcance que «reseteen» los parámetros.
# - Si la pérdida se vuelve inevitable, el contratista puede preferir **ralentizar o abandonar** antes que ejecutar a pérdida creciente: el cliente debe vigilar la solvencia y el ritmo, no solo el coste.
#
# La vigilancia del cliente cerca del PTA, por tanto, cambia de objeto: de auditar facturas a **proteger el alcance y la calidad**, que es donde el contratista acorralado va a buscar el dinero. Un comité de seguimiento que no sabe dónde está el PTA de su contrato no sabe qué película está viendo.

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
def comparar(coste):
    precio_fpif, fee_fpif = contrato_fpif(coste)
    return {
        'FP cerrado (224)': {'paga el cliente': 224.0, 'beneficio contratista': 224.0 - coste},
        'FPIF': {'paga el cliente': precio_fpif, 'beneficio contratista': fee_fpif},
        'CPFF (fee 24)': {'paga el cliente': coste + 24.0, 'beneficio contratista': 24.0},
    }

#| tbl-cap: "Los tres contratos en dos escenarios de coste"
#| label: tbl-comparacion
filas = []
for escenario, coste in [('coste real 180', 180.0), ('coste real 250', 250.0)]:
    for contrato, v in comparar(coste).items():
        filas.append({'escenario': escenario, 'contrato': contrato,
                      'paga el cliente (k€)': round(v['paga el cliente'], 1),
                      'beneficio contratista (k€)': round(v['beneficio contratista'], 1)})
display(pd.DataFrame(filas).set_index(['escenario', 'contrato']))

# %%
Markdown(f'''**Respuesta:** con coste 180 (proyecto barato), el FP premia al contratista al máximo (+44), el CPFF no le premia nada (24 fijo, y el cliente se lleva todo el ahorro) y el FPIF reparte ({contrato_fpif(180)[1]:.0f}). Con coste 250 (proyecto caro), el CPFF deja indemne al contratista y le cuesta al cliente {250 + 24:.0f}; el FP y el FPIF en zona de techo protegen al cliente (paga 224/{techo:.0f}) y castigan al contratista ({224 - 250:.0f} y {contrato_fpif(250)[1]:.0f} respectivamente). La regla general: **el tipo de contrato es un reparto del riesgo de coste** — FP lo carga al contratista, CPFF al cliente, y el FPIF lo gradúa con el share… hasta el PTA, donde vuelve a ser un FP. Elegir contrato es elegir quién duerme mal, y el precio de cada opción debería reflejarlo: nadie acepta cargar con el riesgo gratis.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El PTA de un contrato FPIF es…', ['(techo − precio objetivo)/share del cliente + coste objetivo', '(techo − coste objetivo)/share del contratista', 'el coste al que el beneficio se anula', 'el precio techo'],
     'Es el coste donde el precio compartido alcanza el techo; el fee se anula más tarde, en coste = techo.'),
    ('Cruzado el PTA, el contrato FPIF se comporta como…', ['un precio fijo: todo sobrecoste lo absorbe el contratista', 'un coste reembolsable', 'un contrato sin incentivos para nadie', 'un time & materials'],
     'El cliente deja de pagar más; el riesgo cambia de dueño por completo.'),
    ('Cerca y más allá del PTA, el cliente debe vigilar sobre todo…', ['la calidad, el alcance y la solvencia del contratista, no solo las facturas', 'el CPI del contratista', 'el reparto 70/30', 'el precio techo'],
     'El contratista acorralado busca el dinero donde el contrato no mira.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_31.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 31 — el punto de asunción total'))
muestra_test(preguntas_test)
