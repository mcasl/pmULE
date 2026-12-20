# ---
# title: aero_2026 — enunciado
# subtitle: "Estabilización de un recurso (Burgess–Killebrew) y Montecarlo de 10 iteraciones: error generado y heredado en cada nudo de convergencia"
# coleccion: examen
# variante: a-medida
# nivel: 0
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
from itertools import product
from IPython.display import display, Markdown
import numpy as np
import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)

# Versión local de la librería: se busca src/pmule.py subiendo desde el directorio actual
_aqui = os.path.abspath('.')
while _aqui != os.path.dirname(_aqui) and not os.path.isfile(os.path.join(_aqui, 'src', 'pmule.py')):
    _aqui = os.path.dirname(_aqui)
sys.path.append(os.path.join(_aqui, 'src'))
from pmule import PredecessorTable, pinta_tikz, plot_cargas, lista_y

GANTT_PARAMS = dict(arrows=True)   # flechas de prelación en los diagramas de Gantt (rojas las críticas)


# %%
# Funciones auxiliares
def coma(x, dec=1):
    """Número con coma decimal y `dec` decimales."""
    return f'{x:.{dec}f}'.replace('.', ',')


def con_coma(df, dec=1):
    """Cuadro con coma decimal."""
    return df.style.format(precision=dec, decimal=',', na_rep='')


def a_texto(df, dec=1):
    """Copia del cuadro con los números reales como texto con coma decimal (se ve igual en el HTML y en la hoja de examen)."""
    return df.apply(lambda col: col.map(lambda v: coma(v, dec) if isinstance(v, (float, np.floating)) else v))


def predecesoras(datos):
    return {a: ([] if p == '---' else p.split(',')) for a, p in datos['predecessor'].items()}


def inicios_con_esperas(datos, esperas):
    """Inicio de cada actividad cuando, además de esperar a sus predecesoras, se retrasa esperas[a] semanas."""
    pred, d, S = predecesoras(datos), datos['duration'], {}
    pendientes = list(datos.index)
    while pendientes:
        for a in list(pendientes):
            if all(p in S for p in pred[a]):
                S[a] = max([S[p] + d[p] for p in pred[a]], default=0) + int(esperas.get(a, 0))
                pendientes.remove(a)
    return pd.Series(S).loc[datos.index]


def perfil(datos, inicios, recurso='resources'):
    """Carga semanal del recurso con las actividades en los inicios dados."""
    T = int(max(inicios[a] + datos.loc[a, 'duration'] for a in datos.index))
    carga = np.zeros(T, dtype=int)
    for a in datos.index:
        carga[int(inicios[a]):int(inicios[a]) + int(datos.loc[a, 'duration'])] += int(datos.loc[a, recurso])
    return pd.Series(carga, index=range(1, T + 1))


def cuadrados_txt(carga):
    """«9² + 9² + … = 551»"""
    return ' + '.join(f'{c}²' for c in carga) + f' = {int((carga ** 2).sum())}'


def cargas_de(gantt_df):
    """Serie de cargas semanales (fila Total) de un Gantt de cargas de pmule."""
    cargas = gantt_df.data.loc['Total'].drop('H_total', errors='ignore')
    cargas = cargas[[c for c in cargas.index if not isinstance(c, str)]]
    return cargas.astype(float)


PROB = (0.2, 0.6, 0.2)   # probabilidades de los valores optimista, más probable y pesimista


def duracion_simulada(fila, decima):
    """Duración que corresponde al número aleatorio u = decima/10."""
    if decima < 2:
        return fila['optimista']
    return fila['mas_probable'] if decima < 8 else fila['pesimista']


def tiempos_nodos(proyecto, d):
    """Recorrido hacia delante en el grafo PERT con duraciones de un decimal.
    Devuelve el tiempo de cada nudo y, para cada uno, sus llegadas (nudo de origen, actividad, valor)."""
    G = proyecto.pert_graph
    t, llegadas = {}, {}
    for j in proyecto.nodes:
        entrantes = [(i, data['activity']) for i, _, data in G.in_edges(j, data=True)]
        if not entrantes:
            t[j], llegadas[j] = 0.0, []
            continue
        llegadas[j] = [(i, a, round(t[i] + (0.0 if a.startswith('@') else d[a]), 1)) for i, a in entrantes]
        t[j] = max(v for _, _, v in llegadas[j])
    return t, llegadas


def nombre_arco(a):
    return 'ficticia' if a.startswith('@') else a

# %%
# %%capture
# %mkdir -p ~/temp
# %cd ~/temp

# %% [markdown]
# # Enunciado
#
# Proyecto en dos fases, con duraciones en semanas. Las actividades A a G (**fase 1**) usan un recurso, técnicos, y sus duraciones son ciertas. Las actividades H a L (**fase 2**) no usan el recurso y sus duraciones son aleatorias: se indica su media.
#
# Tiempo: 90 minutos. Calculadora permitida.

# %%
#| tbl-cap: "Actividades: precedentes, duración (media, en semanas) y técnicos"
#| label: tbl-datos
datos_obra = pd.DataFrame([
#  activity, predecessor, duration, resources
    ('A'     , '---'      , 3       , 5        ),
    ('B'     , '---'      , 3       , 4        ),
    ('C'     , 'A'        , 3       , 2        ),
    ('D'     , 'A,B'      , 2       , 5        ),
    ('E'     , 'B'        , 2       , 5        ),
    ('F'     , 'C,D'      , 2       , 2        ),
    ('G'     , 'E,F'      , 2       , 2        ),
], columns=['activity', 'predecessor', 'duration', 'resources']).set_index('activity')
datos_servicio = pd.DataFrame([
#  activity, predecessor, optimista, mas_probable, pesimista
    ('H'     , '---'      , 3.0      , 4.0         , 6.0      ),
    ('I'     , '---'      , 2.5      , 4.0         , 6.5      ),
    ('J'     , 'H,I'      , 2.0      , 3.0         , 4.5      ),
    ('K'     , '---'      , 5.0      , 6.5         , 9.0      ),
    ('L'     , 'J,K'      , 1.5      , 2.0         , 3.0      ),
], columns=['activity', 'predecessor', 'optimista', 'mas_probable', 'pesimista']).set_index('activity')
PROB_T = (0.2, 0.6, 0.2)
medias_t = {a: round(sum(p * datos_servicio.loc[a, c] for p, c in zip(PROB_T, ('optimista', 'mas_probable', 'pesimista'))), 1)
            for a in datos_servicio.index}
filas_t = [(a, '—' if datos_obra.loc[a, 'predecessor'] == '---' else datos_obra.loc[a, 'predecessor'],
            str(int(datos_obra.loc[a, 'duration'])), str(int(datos_obra.loc[a, 'resources']))) for a in datos_obra.index]
filas_t += [(a, 'G' if datos_servicio.loc[a, 'predecessor'] == '---' else datos_servicio.loc[a, 'predecessor'],
             coma(medias_t[a]), '0') for a in datos_servicio.index]
tabla_datos = pd.DataFrame(filas_t, columns=['actividad', 'precedentes', 'duración', 'técnicos']).set_index('actividad')
tabla_obra = datos_obra.replace({'predecessor': {'---': '—'}}).rename(columns={
    'predecessor': 'precedentes', 'duration': 'duración', 'resources': 'técnicos'})
tabla_obra.index.name = 'actividad'
tabla_datos

# %% [markdown]
# ## Parte 1: fase 1

# %%
pregunta_1 = "1. Dibuje el grafo Roy (PDM) de la fase 1 y calcule las fechas de comienzo y final más temprano y tardío, así como la holgura total.  "
pregunta_2 = "2. Dibuje el diagrama de Gantt con inicios más tempranos, y determine el consumo de recursos para cada semana así como su suma de cuadrados.  "
pregunta_3 = "3. Suavice el consumo de recursos utilizando el algoritmo de Burgess–Killebrew recorrido de principio a fin. Indique la suma de cuadrados de cada retraso ensayado, el retraso elegido y dibuje el Gantt del proyecto suavizado. Indique finalmente qué actividades ha retrasado y cuántas semanas.  "

for _p in (pregunta_1, pregunta_2, pregunta_3):
    display(Markdown(_p))

# %% [markdown]
# ## Parte 2: Montecarlo, fase 2
#
# Las duraciones de H a L muestreadas en 10 iteraciones (semanas) se dan en la última tabla.

# %%
pregunta_4 = "4. Dibuje el grafo PERT de la fase 2 (nudo 1 = fin de G) y calcule los tiempos tempranos y tardíos utilizando el método de Zaderenko con tiempos medios. Determine el camino crítico con valores medios.  "
pregunta_5 = "5. Con las duraciones obtenidas en el muestreo aleatorio, calcule los tiempos tempranos de cada nodo en cada iteración, así como su valor medio.  "
pregunta_6 = "6. Calcule el sesgo de convergencia para cada nodo, e identifique sus componentes de error heredado y error generado en el propio nodo.  "

for _p in (pregunta_4, pregunta_5, pregunta_6):
    display(Markdown(_p))

# %%
proyecto_servicio = PredecessorTable.from_dataframe_of_strings(
    datos_servicio, activity='activity', predecessor='predecessor').create_project()
decimas = pd.DataFrame({
    'H': [4, 2, 1, 3, 6, 5, 8, 0, 9, 7],
    'I': [8, 6, 0, 3, 9, 5, 4, 2, 1, 7],
    'J': [4, 1, 9, 2, 7, 8, 5, 0, 3, 6],
    'K': [9, 7, 5, 3, 6, 2, 1, 4, 0, 8],
    'L': [2, 1, 4, 5, 0, 8, 7, 3, 6, 9],
}, index=pd.RangeIndex(1, 11, name='iteración'))
aleatorios = decimas / 10
muestreo = pd.DataFrame({a: [datos_servicio.loc[a, 'optimista' if d < 2 else ('mas_probable' if d < 8 else 'pesimista')]
                             for d in decimas[a]] for a in datos_servicio.index}, index=decimas.index)
assert all(abs(muestreo[a].mean() - medias_t[a]) < 1e-9 for a in muestreo.columns)

# %%
#| tbl-cap: "Duraciones muestreadas (semanas)"
#| label: tbl-muestreo
tabla_muestreo = a_texto(muestreo)
tabla_muestreo.index = tabla_muestreo.index.astype(str)
tabla_muestreo
