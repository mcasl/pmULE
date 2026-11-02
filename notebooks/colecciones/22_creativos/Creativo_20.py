# ---
# title: Creativo 20
# subtitle: "el cuadro de mando del director: seis indicadores, una sola historia coherente y una decisión"
# coleccion: 22_creativos
# variante: sintesis-indicadores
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
# Usted es la nueva **directora de la oficina de proyectos** y recibe, sin más contexto, el cuadro de mando del mes 7 (de 14) de un proyecto de **desarrollo de un equipo de medida** (BAC = 500 k€; penalización por retraso: 10 k€/semana; el contrato no admite recortes de alcance):

# %%
#| tbl-cap: "Cuadro de mando del mes 7"
#| label: tbl-cuadroMando
BAC, EV, PV, AC = 500.0, 240.0, 273.0, 226.0
cuadro = pd.DataFrame([
    ('SPI', round(EV / PV, 2)),
    ('CPI', round(EV / AC, 2)),
    ('avance físico (EV/BAC)', f'{EV / BAC * 100:.0f} %'),
    ('holgura restante del camino crítico frente al plazo', '−1 semana'),
    ('EMV de los riesgos abiertos', '22 k€'),
    ('VAN del proyecto, actualizado con los datos de hoy', '+180 k€'),
], columns=['indicador', 'valor']).set_index('indicador')
cuadro

# %% [markdown]
# Además: EV = 240, PV = 273 y AC = 226 k€. El contratista principal ofrece horas extra para recuperar ritmo: recuperar una semana de camino crítico cuesta **8 k€**.
#
# Este ejercicio apenas pide cálculo nuevo: pide **leer** los números juntos, como hace un director.
#
# ## Criterio de referencia (rúbrica de corrección)
#
# Una lectura correcta del cuadro debe: (1) interpretar cada indicador por separado sin errores; (2) proponer una **historia coherente** que explique a la vez los seis valores, no seis comentarios sueltos; (3) identificar el indicador más urgente justificando por qué manda sobre los demás; (4) terminar en una **decisión concreta, cuantificada y financiada** (qué se hace, cuánto cuesta, de dónde sale el dinero), no en «vigilar de cerca».

# %%
pregunta_1 = "1. Interprete cada indicador por separado: ¿qué dice cada uno, en una frase?  "
pregunta_2 = "2. ¿Qué historia coherente cuentan los seis juntos? (Pista: ¿qué tipo de proyecto va barato y lento a la vez?)  "
pregunta_3 = "3. ¿Cuál es el indicador más preocupante y por qué manda sobre los demás en este contrato?  "
pregunta_4 = "4. Tome la decisión del mes: qué hacer, cuánto cuesta, de dónde sale el dinero y qué número del cuadro debe mejorar el mes que viene. Compruebe que la decisión es rentable con los datos del enunciado.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
SPI, CPI = EV / PV, EV / AC
CV, SV = EV - AC, EV - PV
coste_semana_recuperada, pen_semana = 8, 10
EAC_cpi = BAC / CPI

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Cada indicador, en una frase"
#| label: tbl-lectura
lectura = pd.DataFrame([
    ('SPI = 0,88', f'el proyecto produce valor más despacio de lo planificado: lleva hechos {EV:.0f} de los {PV:.0f} k€ previstos (SV = {SV:.0f} k€)'),
    ('CPI = 1,06', f'lo que se hace, se hace barato: cada euro gastado produce {CPI:.2f} € de valor (CV = {CV:+.0f} k€)'),
    ('avance 48 %', 'en el ecuador del plazo (mes 7 de 14) va por debajo de la mitad del trabajo'),
    ('holgura −1', 'el camino crítico ya apunta una semana más allá del plazo: el retraso no es un riesgo, es el pronóstico'),
    ('EMV 22 k€', 'los riesgos abiertos valen 22 k€ de reserva; ninguno es, por sí solo, el problema principal'),
    ('VAN +180 k€', 'el proyecto sigue creando valor: no es candidato a cancelación, es candidato a corrección'),
], columns=['indicador', 'lectura']).set_index('indicador')
display(lectura)

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %% [markdown]
# **Respuesta:** los seis números cuentan **una** historia: el proyecto está **infradotado de recursos**. Un equipo más pequeño de lo planificado gasta menos de lo previsto (CPI &gt; 1: no hay despilfarro, hay gente que falta) y produce más despacio (SPI &lt; 1, avance 48 % en el mes 7). La consecuencia ya asoma en la red (holgura −1). No encaja, en cambio, la historia del «proyecto en problemas técnicos» (gastaría más, no menos, por los retrabajos: CPI &lt; 1) ni la del «proyecto inviable» (el VAN sigue en +180). La pareja CPI alto / SPI bajo es la firma clásica del proyecto al que se le retiró gente para apagar otro fuego.

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %% [markdown]
# **Respuesta:** la **holgura de −1 semana**. Es el único indicador que ya se ha convertido en dinero comprometido (10 k€/semana de penalización, y creciendo si no se actúa), mientras el CPI favorable es un colchón, no un problema, y el EMV y el VAN son contexto. Manda además porque en este contrato el plazo es la restricción dura (sin recortes de alcance posibles) y porque es el indicador **con palanca**: hay una oferta concreta a 8 k€/semana para corregirlo. Un director prioriza el indicador que mezcla tres cosas: urgente, caro y accionable.

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
semanas_a_recuperar = 2     # la que falta (−1) y una de colchón
coste_recuperacion = semanas_a_recuperar * coste_semana_recuperada
ahorro_penalizacion = 1 * pen_semana   # la semana que ya se perdía
Markdown(f'''**Respuesta (la decisión del mes):** contratar las horas extra para recuperar **{plural(semanas_a_recuperar, 'semana')}** de camino crítico — la que ya se pierde y una de colchón frente a los riesgos abiertos —, coste {semanas_a_recuperar} × {coste_semana_recuperada} = **{coste_recuperacion} k€**.

- *¿Es rentable?* Solo la primera semana ya evita {pen_semana} k€ de penalización pagando {coste_semana_recuperada} (neto +{pen_semana - coste_semana_recuperada}); la segunda es un seguro barato con 22 k€ de EMV aún vivos sobre el cronograma.
- *¿De dónde sale el dinero?* Del propio cuadro: la variación de coste acumulada es CV = **+{CV:.0f} k€** y el pronóstico EAC = BAC/CPI = {EAC_cpi:.0f} k€ deja {BAC - EAC_cpi:.0f} k€ de margen esperado sobre presupuesto: el proyecto barato puede **comprarse su propio plazo** sin pedir un euro.
- *¿Qué debe mejorar el mes que viene?* El SPI (hacia 0,95+) y la holgura (a ≥ 0); el CPI puede empeorar hacia 1 — y estará bien que lo haga, porque significará que por fin hay gente trabajando.

La lección del ejercicio: ningún indicador era «el proyecto»; la dirección está en el cruce — y en negarse a leer el CPI alto como una buena noticia aislada.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('CPI claramente mayor que 1 junto a SPI claramente menor que 1 sugiere…', ['un proyecto infradotado: falta gente, no sobra eficiencia', 'un proyecto con problemas técnicos', 'un error de medición del EV', 'un proyecto a punto de cancelarse'],
     'Gastar menos y avanzar menos es la firma del equipo menguado.'),
    ('De un cuadro de mando, el indicador que manda es…', ['el que es a la vez urgente, caro y accionable en este contrato', 'siempre el CPI, que mide eficiencia', 'el VAN, que resume el valor', 'el que esté peor respecto a 1'],
     'Depende de la restricción dura del contrato y de que exista palanca para actuar.'),
    ('Con CV positivo y EAC por debajo del BAC, recuperar plazo pagando horas extra…', ['puede financiarse con el propio margen de coste del proyecto', 'exige siempre presupuesto adicional del patrocinador', 'empeora necesariamente el VAN', 'solo procede si el SPI es mayor que 1'],
     'El proyecto barato puede comprarse su propio plazo.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_20.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 20 — el cuadro de mando del director'))
muestra_test(preguntas_test)
