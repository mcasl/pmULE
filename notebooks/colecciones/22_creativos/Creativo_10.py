# ---
# title: Creativo 10
# subtitle: "el presupuesto que vino del Excel: tres valores, contingencia al percentil 85 y la curva S que se compromete"
# coleccion: 22_creativos
# variante: presupuesto-contingencia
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
# Funciones auxiliares
def detalle_estimaciones_coste(datos, a='a', m='m', b='b'):
    """Media y varianza PERT del coste de cada paquete con los números sustituidos."""
    filas = {}
    for act, fila in datos.iterrows():
        A, M, B = float(fila[a]), float(fila[m]), float(fila[b])
        filas[act] = {'C = (a + 4m + b)/6': f'({A:g} + 4·{M:g} + {B:g})/6 = {(A + 4 * M + B) / 6:.2f}',
                      'σ² = ((b − a)/6)²': f'(({B:g} − {A:g})/6)² = {((B - A) / 6) ** 2:.3f}'}
    return pd.DataFrame(filas).T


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
# El departamento comercial le pasa «el Excel» de una **nave de procesado agroalimentario** para que lo convierta en un presupuesto comprometible. La EDT tiene cinco paquetes; para cada uno hay tres estimaciones de coste (optimista, más probable y pesimista, en k€) y una duración planificada (semanas). Los paquetes se ejecutan en cadena, cada uno tras el anterior, salvo las instalaciones, que empiezan a la vez que los acabados:

# %%
#| tbl-cap: "EDT con estimaciones de coste por tres valores"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                      , predecessor, duration, a  , m  , b
    ('P1'    , 'Movimiento de tierras y cimentación', '---' , 3       , 40 , 50 , 75 ),
    ('P2'    , 'Estructura y cubierta'         , 'P1'      , 4       , 80 , 95 , 130),
    ('P3'    , 'Instalaciones de proceso'      , 'P2'      , 4       , 60 , 70 , 95 ),
    ('P4'    , 'Acabados y urbanización'       , 'P2'      , 3       , 30 , 35 , 50 ),
    ('P5'    , 'Legalización y puesta en marcha', 'P3,P4'  , 1       , 15 , 18 , 27 ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'a', 'm', 'b']).set_index('activity')
datos_enunciado

# %% [markdown]
# > **De: Director comercial**
# > Para la oferta he sumado la columna de costes «más probables», que para eso es la más probable: 268 k€. Ponle un 3 % de margen de cortesía y lo mandamos.
#
# La política de la empresa establece que los presupuestos se comprometen **al percentil 85** del coste total (suponga independencia entre paquetes y normalidad de la suma), que la **reserva de contingencia** (la diferencia entre ese percentil y el coste esperado) la administra el director de proyecto, y que la **reserva de gestión** queda fuera de la línea base.

# %%
pregunta_1 = "1. Calcule el coste esperado y la varianza de cada paquete por el método de los tres valores. ¿Por qué la suma de los «más probables» (lo que propone el comercial) no es el coste esperado? Cuantifique la diferencia y explique su signo.  "
pregunta_2 = "2. Calcule el presupuesto comprometible al percentil 85: coste esperado total, desviación típica y reserva de contingencia.  "
pregunta_3 = "3. Construya el cronograma valorado: calendario de los paquetes, coste planificado por semana y curva S acumulada (use el coste esperado de cada paquete, repartido uniformemente).  "
pregunta_4 = "4. Resuma qué cifra se compromete ante el cliente, qué parte es línea base y quién administra cada reserva. ¿Qué error cometía exactamente la propuesta del comercial?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
percentil_politica = 0.85
datos_proyecto = datos_enunciado.copy()
datos_proyecto['coste'] = (datos_proyecto['a'] + 4 * datos_proyecto['m'] + datos_proyecto['b']) / 6
datos_proyecto['varianza'] = ((datos_proyecto['b'] - datos_proyecto['a']) / 6) ** 2
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion = int(proyecto.duration(datos_proyecto['duration']))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Coste esperado y varianza de cada paquete"
#| label: tbl-estimaciones
detalle_estimaciones_coste(datos_enunciado)

# %%
suma_modas = float(datos_proyecto['m'].sum())
coste_esperado = float(datos_proyecto['coste'].sum())
Markdown(f'''La suma de los «más probables» es {' + '.join(f"{v:g}" for v in datos_proyecto['m'])} = **{suma_modas:g} k€**; la suma de los costes esperados es {' + '.join(f"{v:.2f}" for v in datos_proyecto['coste'])} = **{coste_esperado:.2f} k€**.

**Respuesta:** el más probable (la moda) no es el coste esperado (la media). En estas estimaciones el lado pesimista está sistemáticamente más lejos de la moda que el optimista (b − m > m − a: las cosas pueden salir un poco mejor, pero pueden salir mucho peor), así que las distribuciones están **sesgadas a la derecha** y la media queda por encima de la moda. El Excel del comercial infravalora el coste esperado en {coste_esperado - suma_modas:.2f} k€ **antes de hablar siquiera de contingencia**: no es prudencia lo que le falta, es la media.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
varianza_total = float(datos_proyecto['varianza'].sum())
sigma_total = float(np.sqrt(varianza_total))
z85 = float(norm.ppf(percentil_politica))
presupuesto_85 = coste_esperado + z85 * sigma_total
contingencia = presupuesto_85 - coste_esperado

# %%
#| fig-cap: "Distribución del coste total y percentil 85"
#| label: fig-normalCoste
display_normal_tikz(coste_esperado, sigma_total, percentil=percentil_politica)

# %%
Markdown(f'''- Varianza total = {' + '.join(f"{v:.2f}" for v in datos_proyecto['varianza'])} = **{varianza_total:.2f}** → σ = **{sigma_total:.2f} k€** (las varianzas se suman; las desviaciones típicas, no).
- z del percentil {percentil_politica:.0%}: z = Φ⁻¹({percentil_politica}) = **{z85:.4f}** (con calculadora, sin tablas).
- Presupuesto comprometible = {coste_esperado:.2f} + {z85:.4f} × {sigma_total:.2f} = **{presupuesto_85:.2f} k€**.

**Respuesta:** el presupuesto al percentil 85 es **{presupuesto_85:.1f} k€**: {coste_esperado:.1f} de coste esperado (línea base de coste sin reservas) más **{contingencia:.1f} k€ de reserva de contingencia**.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
#| fig-cap: "Gantt valorado: coste esperado semanal de cada paquete"
#| label: fig-ganttValorado
datos_gantt = datos_proyecto.copy()
datos_gantt['coste_semanal'] = (datos_gantt['coste'] / datos_gantt['duration']).round(1)
_g, _dibujo = proyecto.gantt(datos_gantt, 'duration', 'coste_semanal', total='ambas', acumulado=True, tikz=True,
                             params=dict(period_width=1.2, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
#| tbl-cap: "Coste planificado por semana y acumulado (curva S)"
#| label: tbl-curvaS
pv_semana = pd.Series(0.0, index=range(1, duracion + 1))
for a, fila in datos_proyecto.iterrows():
    es, dur = int(calendario.loc[a, 'inicio_mas_temprano']), int(fila['duration'])
    pv_semana[list(range(es + 1, es + dur + 1))] += fila['coste'] / dur
curva = pd.DataFrame({'PV semanal (k€)': pv_semana.round(2), 'PV acumulado (k€)': pv_semana.cumsum().round(2)})
curva.index.name = 'semana'
display(curva.T)

# %%
Markdown(f'''**Respuesta:** el proyecto dura {duracion} semanas y su curva S termina en {float(pv_semana.sum()):.1f} k€ (el coste esperado). Esta curva —la línea base de medición del rendimiento— es la referencia contra la que se calculará el valor ganado durante la ejecución; la reserva de contingencia **no** está dentro de la curva: se libera contra riesgos concretos, no se reparte por semanas.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| tbl-cap: "Quién compromete qué"
#| label: tbl-resumen
resumen = pd.DataFrame([
    ('suma de modas («el Excel»)', f'{suma_modas:.1f}', 'nadie debería', 'no es ni siquiera el coste esperado'),
    ('coste esperado (línea base de coste)', f'{coste_esperado:.1f}', 'director de proyecto', 'referencia del valor ganado'),
    ('reserva de contingencia (hasta P85)', f'{contingencia:.1f}', 'director de proyecto', 'para riesgos identificados; dentro del presupuesto'),
    ('presupuesto comprometido (P85)', f'{presupuesto_85:.1f}', 'se compromete al cliente', 'política de la empresa'),
    ('reserva de gestión', 'aparte', 'dirección/patrocinador', 'fuera de la línea base; para lo desconocido'),
], columns=['concepto', 'k€', 'quién lo administra', 'observación']).set_index('concepto')
display(resumen)

# %%
margen_comercial = suma_modas * 1.03
Markdown(f'''**Respuesta:** al cliente se compromete el **percentil 85: {presupuesto_85:.1f} k€**. La propuesta del comercial ({suma_modas:.0f} × 1,03 = {margen_comercial:.1f} k€) comete dos errores encadenados: confunde moda con media (le faltan ya {coste_esperado - suma_modas:.1f} k€ de coste esperado) y sustituye la contingencia calculada desde las varianzas ({contingencia:.1f} k€) por un «3 % de cortesía» ({suma_modas * 0.03:.1f} k€) que no sale de ningún análisis. El resultado, {margen_comercial:.1f} k€, está incluso por debajo del coste esperado: esa oferta pierde dinero **en media**, antes de que nada salga mal.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Con estimaciones por tres valores sesgadas a la derecha (b − m > m − a), la suma de los «más probables»…', ['queda por debajo del coste esperado', 'coincide con el coste esperado', 'queda por encima del coste esperado', 'coincide con el percentil 50'],
     'La media de una distribución sesgada a la derecha está por encima de la moda.'),
    ('Para agregar la incertidumbre de varios paquetes independientes se suman…', ['las varianzas', 'las desviaciones típicas', 'los recorridos (b − a)', 'los percentiles 85'],
     'σ² se suma bajo independencia; sumar σ o percentiles sobreestima.'),
    ('La reserva de contingencia…', ['está dentro del presupuesto y la administra el director de proyecto contra riesgos identificados', 'está fuera de la línea base y la administra el patrocinador', 'se reparte uniformemente en la curva S', 'es un porcentaje de cortesía comercial'],
     'La de gestión es la que queda fuera y es del patrocinador; la contingencia es del proyecto.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_10.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 10 — el presupuesto que vino del Excel'))
muestra_test(preguntas_test)
