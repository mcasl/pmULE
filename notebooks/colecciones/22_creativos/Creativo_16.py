# ---
# title: Creativo 16
# subtitle: "el riesgo que valía dinero: EMV con la red delante — la holgura decide qué riesgos cuestan plazo"
# coleccion: 22_creativos
# variante: riesgos-emv-red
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
# Proyecto de **urbanización de un polígono logístico**. Red y duraciones (semanas):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                     , predecessor, duration
    ('A'     , 'Replanteo y desbroce'         , '---'      , 3       ),
    ('B'     , 'Redes de saneamiento'         , 'A'        , 3       ),
    ('C'     , 'Movimiento de tierras y firmes', 'A'       , 5       ),
    ('D'     , 'Redes eléctricas y alumbrado' , 'B'        , 3       ),
    ('E'     , 'Pavimentación'                , 'C'        , 2       ),
    ('F'     , 'Señalización y recepción'     , 'D,E'      , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# Cada semana de retraso sobre la duración de la red cuesta **10 k€** (penalización contractual). El registro de riesgos del proyecto, con las probabilidades e impactos estimados:

# %%
#| tbl-cap: "Registro de riesgos"
#| label: tbl-riesgos
riesgos = pd.DataFrame([
#  riesgo, descripcion                                   , prob, coste, semanas, actividad
    ('R1'  , 'Terreno peor de lo esperado (geotecnia)'    , 0.40, 15   , 2      , 'C'),
    ('R2'  , 'Retraso del suministro de luminarias'       , 0.30, 8    , 2      , 'D'),
    ('R3'  , 'Lluvias por encima de la media'             , 0.50, 6    , 1      , 'B'),
    ('R4'  , 'Requisitos adicionales en la recepción'     , 0.20, 20   , 0      , '—'),
    ('R5'  , 'Subida del precio del aglomerado'           , 0.50, 10   , 0      , '—'),
], columns=['riesgo', 'descripcion', 'prob', 'coste', 'semanas', 'actividad']).set_index('riesgo')
riesgos

# %% [markdown]
# (`coste`: impacto directo en k€ si ocurre; `semanas`: retraso que añade a la actividad indicada, si ocurre.)
#
# Se ofrecen tres **mitigaciones**, a contratar antes de empezar:
#
# | mitigación | coste (k€) | efecto |
# |---|---|---|
# | M1: campaña geotécnica ampliada | 6 | la probabilidad de R1 baja de 0,40 a 0,10 |
# | M2: acopio anticipado de luminarias | 4 | R2 deja de añadir semanas (su coste directo se mantiene) |
# | M3: cláusula de precio fijo del aglomerado | 2 | la probabilidad de R5 baja de 0,50 a 0,20 |

# %%
pregunta_1 = "1. Calcule la red: duración, camino crítico y holguras totales.  "
pregunta_2 = "2. Calcule el EMV de cada riesgo **contando la red**: el impacto en plazo de cada riesgo es el retraso del proyecto (lo que la holgura de su actividad no absorba) valorado a 10 k€/semana, más su coste directo. ¿Qué reserva de contingencia resulta? ¿Qué riesgo con «impacto en semanas» resulta gratis y por qué?  "
pregunta_3 = "3. Evalúe cada mitigación por su rentabilidad: reducción del EMV menos coste. ¿Cuáles conviene contratar? Recalcule la reserva con las mitigaciones elegidas.  "
pregunta_4 = "4. Un riesgo de plazo sobre una actividad con holgura ¿es siempre gratis? Analice qué pasa si ocurren R2 y R3 **a la vez** y extraiga la conclusión sobre holguras compartidas.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
coste_semana = 10
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion = int(proyecto.duration(datos_proyecto['duration']))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT con el camino crítico"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras"
#| label: tbl-calendario
display(calendario)

# %%
Markdown(f'''**Respuesta:** el proyecto dura **{duracion} semanas**, con camino crítico **{criticas_txt(proyecto, datos_proyecto['duration'])}**; B y D tienen {int(calendario.loc['B', 'H_total'])} semana{'s' if int(calendario.loc['B', 'H_total']) != 1 else ''} de holgura total cada una.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
def retraso_proyecto(actividad, semanas):
    '''Retraso del proyecto si la actividad se alarga las semanas dadas (recalculando la red).'''
    if semanas == 0 or actividad == '—':
        return 0
    d = datos_proyecto['duration'].copy()
    d[actividad] += semanas
    return int(proyecto.duration(d)) - duracion

#| tbl-cap: "EMV de cada riesgo con la red delante"
#| label: tbl-emv
tabla = riesgos.copy()
tabla['retraso del proyecto (sem)'] = [retraso_proyecto(f['actividad'], f['semanas']) for _, f in riesgos.iterrows()]
tabla['impacto total si ocurre (k€)'] = tabla['coste'] + tabla['retraso del proyecto (sem)'] * coste_semana
tabla['EMV (k€)'] = (tabla['prob'] * tabla['impacto total si ocurre (k€)']).round(2)
display(tabla[['prob', 'coste', 'semanas', 'actividad', 'retraso del proyecto (sem)', 'impacto total si ocurre (k€)', 'EMV (k€)']])

reserva = float(tabla['EMV (k€)'].sum())

# %%
gratis = tabla[(tabla['semanas'] > 0) & (tabla['retraso del proyecto (sem)'] == 0)]
Markdown(f'''**Respuesta:** la reserva de contingencia es la suma de los EMV: {' + '.join(f"{v:.1f}" for v in tabla['EMV (k€)'])} = **{reserva:.1f} k€**. El riesgo {lista_y(list(gratis.index)) if len(gratis) else '—'} añade {int(gratis['semanas'].iloc[0]) if len(gratis) else 0} semana{'s' if len(gratis) and int(gratis['semanas'].iloc[0]) != 1 else ''} a una actividad **con holgura suficiente** ({gratis['actividad'].iloc[0] if len(gratis) else ''}), de modo que su «impacto en plazo» no llega al final del proyecto: en plazo **vale cero**. Sin la red delante, un registro de riesgos valora las semanas de todos los riesgos por igual; la red dice cuáles de esas semanas cuestan dinero.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
def emv_total(prob_R1=0.40, plazo_R2=2, prob_R5=0.50):
    total = 0.0
    for r, f in riesgos.iterrows():
        prob = {'R1': prob_R1, 'R5': prob_R5}.get(r, f['prob'])
        semanas = plazo_R2 if r == 'R2' else f['semanas']
        total += prob * (f['coste'] + retraso_proyecto(f['actividad'], semanas) * coste_semana)
    return total

base = emv_total()
mitigaciones = pd.DataFrame([
    ('M1: geotecnia ampliada', 6, base - emv_total(prob_R1=0.10)),
    ('M2: acopio de luminarias', 4, base - emv_total(plazo_R2=0)),
    ('M3: precio fijo del aglomerado', 2, base - emv_total(prob_R5=0.20)),
], columns=['mitigación', 'coste (k€)', 'reducción del EMV (k€)']).set_index('mitigación')
mitigaciones['neto (k€)'] = mitigaciones['reducción del EMV (k€)'] - mitigaciones['coste (k€)']

#| tbl-cap: "Rentabilidad de cada mitigación"
#| label: tbl-mitigaciones
display(mitigaciones.round(2))

# %%
elegidas = mitigaciones[mitigaciones['neto (k€)'] > 0]
reserva_final = emv_total(prob_R1=0.10 if 'M1: geotecnia ampliada' in elegidas.index else 0.40,
                          plazo_R2=0 if 'M2: acopio de luminarias' in elegidas.index else 2,
                          prob_R5=0.20 if 'M3: precio fijo del aglomerado' in elegidas.index else 0.50)
Markdown(f'''**Respuesta:** conviene contratar {lista_y([m.split(':')[0] for m in elegidas.index])} (neto positivo); {lista_y([m.split(':')[0] for m in mitigaciones.index.difference(elegidas.index)]) if len(elegidas) < len(mitigaciones) else 'ninguna se descarta'} no se paga{'' if len(mitigaciones) - len(elegidas) == 1 else 'n'} sola{'' if len(mitigaciones) - len(elegidas) == 1 else 's'}: su reducción de EMV no cubre su coste (obsérvese que el acopio de M2 compra semanas que la holgura de D ya regalaba en parte). La reserva de contingencia con las mitigaciones elegidas baja de {reserva:.1f} a **{reserva_final:.1f} k€**; el coste de las mitigaciones ({float(elegidas['coste (k€)'].sum()):.0f} k€) pasa al presupuesto base, porque ya no es incierto.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
d_ambos = datos_proyecto['duration'].copy()
d_ambos['D'] += 2       # R2
d_ambos['B'] += 1       # R3
retraso_ambos = int(proyecto.duration(d_ambos)) - duracion
retraso_sep = retraso_proyecto('D', 2) + retraso_proyecto('B', 1)
p_ambos = float(riesgos.loc['R2', 'prob'] * riesgos.loc['R3', 'prob'])
Markdown(f'''Por separado, R2 (2 semanas en D) retrasa el proyecto {retraso_proyecto('D', 2)} semana{'s' if retraso_proyecto('D', 2) != 1 else ''} y R3 (1 en B), {retraso_proyecto('B', 1)}: suman {retraso_sep}. **Juntos** (B +1 y D +2 en la misma red), el proyecto se retrasa **{plural(retraso_ambos, 'semana')}**, porque los dos consumen la **misma holgura**: la de la cadena B–D, que solo da para absorber {int(calendario.loc['B', 'H_total'])}. La probabilidad de que coincidan (independientes) es 0,30 × 0,50 = {p_ambos:.2f}, y ese escenario cuesta {retraso_ambos * coste_semana} k€ de penalización que la suma de EMVs individuales no recoge (le faltan {p_ambos * (retraso_ambos - retraso_sep) * coste_semana:.1f} k€ de EMV).

**Respuesta:** no: un riesgo de plazo sobre una actividad con holgura es gratis **mientras la holgura siga ahí**. La holgura es un recurso **compartido por toda la cadena**: cada riesgo que la consume deja a los demás sin colchón. Por eso los EMV de plazo no son aditivos y por eso los registros de riesgos serios acaban en una simulación (o, como aquí, en revisar a mano las combinaciones que comparten holgura).''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El impacto en plazo de un riesgo que alarga una actividad se valora…', ['recalculando la red: solo cuesta lo que la holgura no absorbe', 'multiplicando sus semanas por el coste semanal', 'como cero si la actividad no es crítica hoy, sea cual sea el tamaño del retraso', 'sumándolo al impacto en coste sin más'],
     'La red convierte semanas de actividad en semanas de proyecto; la holgura amortigua, hasta donde llega.'),
    ('Una mitigación conviene cuando…', ['la reducción del EMV que consigue supera su coste', 'reduce la probabilidad de un riesgo a la mitad o más', 'elimina el impacto en plazo', 'el riesgo mitigado es el de mayor EMV'],
     'Es una inversión: se compara lo que cuesta con lo que ahorra en valor esperado.'),
    ('Los EMV de plazo de varios riesgos sobre la misma cadena…', ['no son aditivos: comparten la holgura y sus coincidencias cuestan más que la suma', 'se suman, como los de coste', 'se toman por el máximo', 'son independientes si los riesgos lo son'],
     'La holgura es un colchón común: el primero que la gasta deja al resto a la intemperie.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_16.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 16 — el riesgo que valía dinero'))
muestra_test(preguntas_test)
