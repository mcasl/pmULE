# ---
# title: Creativo 21
# subtitle: "el juicio: análisis forense de retrasos por ventanas — quién debe qué, y las dos semanas de nadie"
# coleccion: 22_creativos
# variante: peritaje-retrasos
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
                   pinta_tikz, tanto_por_uno, muestra_test, gantt_tramos_tikz,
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
# La **reforma de una estación de autobuses** terminó **6 semanas tarde** y ha acabado en arbitraje. El contrato fija: penalización por retraso imputable al contratista (*liquidated damages*, LD) de **5 k€/semana** a favor del cliente, y derecho del contratista a cobrar **costes de prolongación de 3 k€/semana** por los retrasos imputables al cliente. Usted actúa como **perito**.
#
# **El plan (as-planned)** era una cadena simple (duraciones en semanas):

# %%
#| tbl-cap: "Cronograma as-planned"
#| label: tbl-asplanned
as_planned = pd.DataFrame([
#  activity, descripcion                    , predecessor, duration
    ('A'     , 'Demoliciones interiores'     , '---'      , 2       ),
    ('B'     , 'Estructura y albañilería'    , 'A'        , 4       ),
    ('C'     , 'Instalaciones'               , 'B'        , 6       ),
    ('D'     , 'Acabados y recepción'        , 'C'        , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
as_planned

# %% [markdown]
# **Lo que ocurrió (as-built y diario de obra):**
#
# - A se ejecutó en plazo (semanas 1–2).
# - **Suceso 1 (semanas 3–4):** el cliente no entregó libre la zona de taquillas; B no pudo empezar hasta la semana 5. B se ejecutó en sus 4 semanas (5–8).
# - C empezó en la semana 9. **Suceso 2 (semanas 11–12):** la grúa del contratista estuvo averiada y C quedó parada 2 semanas. **Suceso 3 (semanas 11–12, las mismas):** el cliente ordenó un cambio en el cuadro eléctrico que también habría impedido avanzar C esas 2 semanas exactas. C terminó en la semana 16 (6 semanas de trabajo + 2 de parada).
# - D empezó en la semana 17. **Suceso 4 (semanas 18–19):** hubo que rehacer el pavimento por un defecto de ejecución del contratista: D duró 4 semanas en lugar de 2 (17–20).
#
# El proyecto se entregó al final de la **semana 20** (plan: semana 14).

# %% [markdown]
# ## Criterio de referencia (análisis de ventanas)
#
# El retraso se reparte **ventana a ventana, en orden cronológico**: en cada suceso se mide cuánto movió la fecha final *dada la situación de la red en ese momento*, y se imputa a quien lo causó. Cuando dos causas —una de cada parte— detienen **a la vez** el camino crítico (retraso **concurrente**), la doctrina habitual es *«tiempo sí, dinero no»*: el contratista recibe extensión de plazo (no paga LD por esas semanas) pero no cobra prolongación, y el cliente no cobra LD. Cada semana de retraso pertenece a exactamente una categoría: contratista, cliente o concurrente.

# %%
pregunta_1 = "1. Dibuje el as-planned y el as-built y compruebe que el retraso total es de 6 semanas.  "
pregunta_2 = "2. Analice las ventanas en orden: para cada suceso, ¿cuántas semanas movió la fecha final y a quién se imputan?  "
pregunta_3 = "3. Liquide el arbitraje: ¿cuántas semanas de LD paga el contratista, cuántas semanas de prolongación cobra, y cuál es el saldo neto?  "
pregunta_4 = "4. El abogado del contratista alega: «el cambio del cuadro eléctrico (suceso 3) fue del cliente, luego esas 2 semanas nos dan derecho a prolongación». El del cliente replica: «la grúa (suceso 2) era del contratista, luego esas 2 semanas son LD». ¿Quién tiene razón y por qué? ¿Qué habría cambiado si la avería hubiera sido en las semanas 13–14 (después del cambio, no durante)?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
LD, prolongacion = 5, 3
proyecto = PredecessorTable.from_dataframe_of_strings(as_planned, activity='activity', predecessor='predecessor').create_project()
dur_plan = int(proyecto.duration(as_planned['duration']))
fin_real = 20

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "As-planned"
#| label: fig-asplanned
_g, _dibujo = proyecto.gantt(as_planned, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
#| fig-cap: "As-built: en gris, las esperas y paradas; cada barra lleva su causa"
#| label: fig-asbuilt
tramos = {
    'A': [(0, 2)],
    'espera de B (cliente: taquillas)': [(2, 2, 'S1', 'gray!30')],
    'B': [(4, 4)],
    'C': [(8, 2), (10, 2, 'S2∥S3', 'gray!30'), (12, 4)],
    'D (con repaso del pavimento)': [(16, 2), (18, 2, 'S4', 'gray!30')],
}
pinta_tikz(gantt_tramos_tikz(tramos, horizonte=20))

# %%
Markdown(f'''**Respuesta:** el plan terminaba en la semana **{dur_plan}** y la obra terminó en la **{fin_real}**: retraso total **{fin_real - dur_plan} semanas** (la cadena era crítica de principio a fin, así que cada parada del trabajo movió la entrega una a una).''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "Análisis de ventanas, en orden cronológico"
#| label: tbl-ventanas
ventanas = pd.DataFrame([
    ('S1: zona no entregada', 'semanas 3–4', 'el inicio de B pasa de la 3 a la 5: la fecha final se mueve de la 14 a la 16', 2, 'cliente'),
    ('S2 ∥ S3: grúa averiada y cambio del cuadro', 'semanas 11–12', 'C queda parada 2 semanas por dos causas simultáneas, una de cada parte: la final pasa de la 16 a la 18', 2, 'concurrente'),
    ('S4: pavimento rehecho', 'semanas 18–19', 'D dura 4 en vez de 2 por defecto de ejecución: la final pasa de la 18 a la 20', 2, 'contratista'),
], columns=['suceso', 'ventana', 'efecto sobre la fecha final', 'semanas', 'imputación']).set_index('suceso')
display(ventanas)

# %%
reparto = ventanas.groupby('imputación')['semanas'].sum()
Markdown(f'''**Respuesta:** el retraso de {int(ventanas['semanas'].sum())} semanas se reparte: **{int(reparto.get('cliente', 0))} del cliente** (S1), **{int(reparto.get('concurrente', 0))} concurrentes** (S2∥S3) y **{int(reparto.get('contratista', 0))} del contratista** (S4). Obsérvese el método: cada ventana se evalúa **sobre la red tal como estaba en ese momento** (por eso S1 mueve la final aunque ocurra al principio) y las semanas se cuentan una sola vez aunque tengan dos causas.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
sem_cliente = int(reparto.get('cliente', 0))
sem_conc = int(reparto.get('concurrente', 0))
sem_contratista = int(reparto.get('contratista', 0))
importe_LD = sem_contratista * LD
importe_prol = sem_cliente * prolongacion

#| tbl-cap: "Liquidación"
#| label: tbl-liquidacion
liquidacion = pd.DataFrame([
    ('LD del contratista al cliente', f'{sem_contratista} semanas × {LD} k€', importe_LD),
    ('prolongación del cliente al contratista', f'{sem_cliente} semanas × {prolongacion} k€', importe_prol),
    ('semanas concurrentes', f'{sem_conc} semanas: extensión de plazo sin dinero', 0),
], columns=['concepto', 'cálculo', 'k€']).set_index('concepto')
display(liquidacion)

# %%
saldo = importe_LD - importe_prol
Markdown(f'''**Respuesta:** el contratista paga {importe_LD} k€ de LD (por S4), cobra {importe_prol} k€ de prolongación (por S1) y las {sem_conc} semanas concurrentes dan **extensión de plazo sin dinero** para nadie: la fecha contractual se corre a la semana {dur_plan + sem_cliente + sem_conc} y solo las {sem_contratista} semanas más allá de ella devengan LD. Saldo neto: **{abs(saldo)} k€ a favor {'del cliente' if saldo > 0 else 'del contratista'}**.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta:** no tiene razón ninguno de los dos, y por el mismo motivo: cada abogado cuenta **solo la causa de la otra parte** y calla la propia. En las semanas 11–12 el camino crítico estaba detenido por **dos causas simultáneas e independientes, una de cada parte**: aunque el cliente no hubiera cambiado el cuadro, la grúa habría parado la obra; y aunque la grúa hubiera funcionado, el cambio la habría parado igual. Ninguna de las dos partes puede demostrar que *su* contraparte causó un daño que **de todos modos** se habría producido — eso es la concurrencia, y de ahí la solución salomónica *tiempo sí, dinero no*: el contratista no paga LD por esas semanas (el cliente también paró la obra) pero tampoco cobra prolongación (su grúa también la paraba).
#
# Si la avería hubiera ocurrido en las **semanas 13–14**, los sucesos habrían sido **secuenciales, no concurrentes**: la ventana 11–12 sería íntegra del cliente (cambio del cuadro: 2 semanas de prolongación, {'6'} k€) y la 13–14 íntegra del contratista (grúa: 2 semanas de LD, {'10'} k€). Mismas causas, mismas semanas totales, liquidación distinta: en el análisis forense de retrasos **el calendario de las causas importa tanto como las causas** — por eso el diario de obra, con fechas, acaba valiendo más que el propio contrato.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Un retraso concurrente (causas simultáneas de ambas partes sobre el camino crítico) se resuelve habitualmente con…', ['extensión de plazo sin dinero: ni LD ni costes de prolongación por esas semanas', 'reparto al 50 % del LD', 'imputación a la causa que empezó antes', 'imputación a la causa más grave'],
     '«Tiempo sí, dinero no»: ninguna parte puede probar un daño que igualmente se habría producido.'),
    ('El análisis de ventanas evalúa cada suceso…', ['en orden cronológico, sobre la red tal como estaba en ese momento', 'sobre el plan original, para todos los sucesos', 'de mayor a menor impacto', 'solo si afecta a actividades críticas del plan original'],
     'La criticidad cambia con la historia: cada ventana hereda la red que dejaron las anteriores.'),
    ('Dos causas idénticas producen liquidaciones distintas si…', ['coinciden en el tiempo o se suceden: la concurrencia depende del calendario', 'las penalizaciones son asimétricas', 'una afecta a costes y otra a plazos', 'el contrato no define LD'],
     'Mismas causas, distinto solape, distinto dinero: las fechas del diario de obra deciden.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_21.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 21 — el juicio'))
muestra_test(preguntas_test)
