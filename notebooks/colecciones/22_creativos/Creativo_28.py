# ---
# title: Creativo 28
# subtitle: "la curva de tesorería: el proyecto rentable que podía quebrar por caja — exposición máxima y pronto pago"
# coleccion: 22_creativos
# variante: tesoreria-proyecto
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
                   pinta_tikz, tanto_por_uno, muestra_test,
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
# Su empresa (una instaladora mediana) ha firmado un proyecto de **electrificación de un polígono** por un precio de **276 k€**. El plan de trabajos y el coste directo de cada actividad (k€, pagado al contado y uniformemente durante su ejecución) son:

# %%
#| tbl-cap: "Plan de trabajos y costes"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                  , predecessor, duration, coste
    ('A'     , 'Replanteo y proyecto'      , '---'      , 2       , 12 ),
    ('B'     , 'Obra civil y zanjas'       , 'A'        , 6       , 78 ),
    ('C'     , 'Suministro de celdas y CT' , 'A'        , 4       , 66 ),
    ('D'     , 'Tendido y conexionado'     , 'B,C'      , 5       , 60 ),
    ('E'     , 'Legalización y energización', 'D'       , 3       , 24 ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'coste']).set_index('activity')
datos_enunciado

# %% [markdown]
# Condiciones de cobro pactadas: se **certifica cada 4 semanas** la obra ejecutada (a precio proporcional: precio/coste = constante en todas las actividades) y el cliente paga cada certificación **8 semanas después** de emitida. La empresa financia los saldos negativos de caja con una póliza al **0,25 % semanal** sobre el saldo dispuesto.

# %%
pregunta_1 = "1. Construya la curva de pagos: desembolso semanal y acumulado, a partir del calendario del proyecto.  "
pregunta_2 = "2. Construya el calendario de cobros (certificaciones y sus fechas de pago) y la curva de caja neta semanal. ¿Cuál es la exposición máxima y en qué semana se produce?  "
pregunta_3 = "3. Calcule el coste financiero total de la póliza y el beneficio final del proyecto. ¿Qué fracción del margen se come la caja?  "
pregunta_4 = "4. El cliente ofrece pagar cada certificación a 1 semana a cambio de un **descuento del 2 %** sobre el precio. Recalcule exposición, coste financiero y beneficio, y decida. ¿Qué dato del problema decide la respuesta?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
precio_total, interes = 276.0, 0.0025
periodo_cert, plazo_cobro = 4, 8
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion = int(proyecto.duration(datos_proyecto['duration']))
coste_total = float(datos_proyecto['coste'].sum())
factor_precio = precio_total / coste_total

def caja(plazo_cobro_sem, descuento=0.0):
    '''Series semanales de pagos, certificaciones, cobros y saldo, y coste financiero.'''
    horizonte = duracion + plazo_cobro_sem + periodo_cert
    pagos = pd.Series(0.0, index=range(1, horizonte + 1))
    for a, fila in datos_proyecto.iterrows():
        es, dur = int(calendario.loc[a, 'inicio_mas_temprano']), int(fila['duration'])
        pagos[list(range(es + 1, es + dur + 1))] += fila['coste'] / dur
    produccion = pagos * factor_precio * (1 - descuento)         # obra ejecutada a precio
    cobros = pd.Series(0.0, index=pagos.index)
    for corte in range(periodo_cert, duracion + periodo_cert, periodo_cert):
        certificado = float(produccion[(produccion.index > corte - periodo_cert) & (produccion.index <= min(corte, duracion))].sum())
        if certificado > 0:
            cobros[min(corte, duracion) + plazo_cobro_sem] += certificado
    saldo, saldos, financiero = 0.0, [], 0.0
    for s in pagos.index:
        saldo += cobros[s] - pagos[s]
        if saldo < 0:
            financiero += -saldo * interes
        saldos.append(saldo)
    return pagos, cobros, pd.Series(saldos, index=pagos.index), financiero

pagos, cobros, saldo, financiero = caja(plazo_cobro)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Gantt valorado: desembolso semanal por actividad"
#| label: fig-gantt
datos_gantt = datos_proyecto.copy()
datos_gantt['coste_semanal'] = (datos_gantt['coste'] / datos_gantt['duration']).round(1)
_g, _dibujo = proyecto.gantt(datos_gantt, 'duration', 'coste_semanal', total='ambas', acumulado=True, tikz=True, params=dict(period_width=1.1, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''**Respuesta:** el proyecto dura {duracion} semanas y desembolsa {coste_total:.0f} k€; el desembolso pico es de {float(pagos.max()):.1f} k€/semana (cuando coinciden las actividades caras). El precio ({precio_total:.0f}) da un margen bruto de **{precio_total - coste_total:.0f} k€** ({pct((precio_total - coste_total) / precio_total)} sobre el precio) — *si la caja no se lo come*.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| fig-cap: "Caja del proyecto: pagos, cobros y saldo acumulado"
#| label: fig-caja
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(pagos.index, -pagos.values, color='indianred', label='pagos')
ax.bar(cobros.index, cobros.values, color='seagreen', label='cobros')
ax.plot(saldo.index, saldo.values, 'k.-', label='saldo acumulado')
ax.axhline(0, color='gray', linewidth=0.8)
ax.set_xlabel('semana'); ax.set_ylabel('k€'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
#| tbl-cap: "Caja semanal"
#| label: tbl-caja
tabla_caja = pd.DataFrame({'pagos': pagos.round(1), 'cobros': cobros.round(1), 'saldo': saldo.round(1)})
display(tabla_caja.T)

# %%
exposicion = float(-saldo.min())
semana_exp = int(saldo.idxmin())
Markdown(f'''**Respuesta:** la exposición máxima es de **{exposicion:.1f} k€ en la semana {semana_exp}**: para entonces la empresa ha pagado nóminas, zanjas y celdas y todavía {'no ha cobrado nada' if float(cobros[cobros.index <= semana_exp].sum()) == 0 else f'solo ha cobrado {float(cobros[cobros.index <= semana_exp].sum()):.0f} k€'}. Obsérvese la forma: la caja de un proyecto que cobra por certificación a 8 semanas es un valle profundo que solo se cierra semanas después de entregar. Esa cifra —no el presupuesto— es lo que la empresa tiene que **poder financiar** para poder firmar.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
margen_bruto = precio_total - coste_total
beneficio = margen_bruto - financiero
Markdown(f'''**Respuesta:** la póliza devenga intereses todas las semanas de saldo negativo: en total **{financiero:.2f} k€**. El beneficio del proyecto baja de {margen_bruto:.0f} a **{beneficio:.1f} k€**: la caja se come un **{pct(financiero / margen_bruto)}** del margen. Y esta es la versión amable: si la póliza no llegara a los {exposicion:.0f} k€ de exposición, el problema no sería el interés sino la **supervivencia** — un proyecto con VAN positivo quiebra igual si la caja toca fondo antes de los cobros. Rentabilidad y liquidez son preguntas distintas y se calculan por separado.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
descuento = 0.02
pagos_b, cobros_b, saldo_b, financiero_b = caja(1, descuento)
exposicion_b = float(-saldo_b.min())
coste_descuento = precio_total * descuento
beneficio_b = precio_total * (1 - descuento) - coste_total - financiero_b

#| tbl-cap: "Las dos condiciones de cobro"
#| label: tbl-comparativa
comparativa = pd.DataFrame({
    'cobro a 8 semanas': {'exposición máxima (k€)': round(exposicion, 1), 'coste financiero (k€)': round(financiero, 2),
                          'descuento (k€)': 0.0, 'beneficio (k€)': round(beneficio, 1)},
    'pronto pago (1 semana, −2 %)': {'exposición máxima (k€)': round(exposicion_b, 1), 'coste financiero (k€)': round(financiero_b, 2),
                                     'descuento (k€)': round(coste_descuento, 1), 'beneficio (k€)': round(beneficio_b, 1)},
}).T
display(comparativa)

# %%
Markdown(f'''**Respuesta:** con pronto pago, la exposición baja de {exposicion:.0f} a **{exposicion_b:.0f} k€** y el coste financiero de {financiero:.2f} a {financiero_b:.2f} k€, pero el descuento cuesta {coste_descuento:.1f} k€: beneficio {beneficio_b:.1f} frente a {beneficio:.1f} k€ → **{'conviene aceptar' if beneficio_b > beneficio else 'no conviene: se rechaza'}** (por beneficio puro). El dato que decide es la relación entre el **tipo de la póliza** y el **precio del descuento**: 2 % del precio por adelantar ~{plazo_cobro - 1} semanas de cobro equivale a financiarse al ~{descuento / (plazo_cobro - 1) * 100:.2f} % semanal, frente al {interes * 100:.2f} % de la póliza — el pronto pago del cliente es, aquí, un banco {'más caro' if beneficio_b < beneficio else 'más barato'} que el banco. **Pero** si la empresa no dispusiera de póliza suficiente para {exposicion:.0f} k€, la respuesta cambia: entonces el descuento no compra interés, compra **viabilidad**, y eso vale lo que cueste. La decisión financiera correcta depende de una restricción (el límite de crédito) que no está en la cuenta de resultados.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La cifra que determina si una empresa puede permitirse firmar un proyecto es…', ['la exposición máxima de caja, no el presupuesto ni el margen', 'el VAN del proyecto', 'el margen sobre el precio', 'el coste total'],
     'Un proyecto rentable quiebra igual si la caja toca fondo antes de los cobros.'),
    ('Cobrar por certificaciones con pago a 60 días produce una curva de caja…', ['en valle: el saldo es negativo casi todo el proyecto y se cierra tras la entrega', 'equilibrada si el margen es positivo', 'positiva desde la primera certificación', 'igual a la curva S de costes'],
     'Se paga al contado y se cobra con dos meses de retardo: el valle es estructural.'),
    ('Un descuento por pronto pago conviene cuando…', ['su coste implícito por semana adelantada es menor que el tipo de la financiación propia — o cuando compra viabilidad que la póliza no da', 'siempre: cobrar antes es mejor', 'nunca: es margen regalado', 'el proyecto tiene VAN positivo'],
     'Es comparar dos bancos; salvo que haya restricción de crédito, y entonces es otra pregunta.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_28.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 28 — la curva de tesorería'))
muestra_test(preguntas_test)
