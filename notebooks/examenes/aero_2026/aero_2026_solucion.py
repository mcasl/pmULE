# ---
# title: aero_2026 — solución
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

# %% [markdown]
# # Resolución
#
# ## Parte 1: fase 1

# %%
proyecto_obra = PredecessorTable.from_dataframe_of_strings(
    datos_obra, activity='activity', predecessor='predecessor').create_project()
calendario_obra = proyecto_obra.calendar(datos_obra['duration'])
T_obra = int(proyecto_obra.duration(datos_obra['duration']))
holgura_0 = calendario_obra['H_total'].astype(int)
criticas_0 = [a for a in datos_obra.index if holgura_0[a] == 0]
no_criticas_0 = [a for a in datos_obra.index if holgura_0[a] > 0]

# %% [markdown]
# ### Apartado 1

# %%
display(Markdown(pregunta_1))

# %% [markdown]
# Tiempos de los nudos del grafo Roy paso a paso. El primer paso muestra el grafo resuelto; a partir del siguiente se calcula desde el principio (avance con los botones):

# %%
#| fig-cap: "Grafo Roy de la fase 1 con tiempos y camino crítico"
#| label: fig-royObra
proyecto_obra.display_roy_pasos(datos_obra['duration'])

# %%
#| tbl-cap: "Calendario de la fase 1"
#| label: tbl-calendarioObra
proyecto_obra.display_calendario(datos_obra['duration'])

# %%
Markdown(f'''La fase 1 dura **{T_obra} semanas**; son críticas {lista_y(criticas_0)}, y tienen holgura {lista_y([f"{a} ({holgura_0[a]})" for a in no_criticas_0])}.''')

# %% [markdown]
# ### Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| fig-cap: "Gantt con las cargas de técnicos (inicios más tempranos)"
#| label: fig-ganttObra0
gantt_0, dibujo_0 = proyecto_obra.copy().gantt_cargas(datos_obra.copy(), 'duration', 'resources',
                                                      report=False, tikz=True, params=GANTT_PARAMS)
pinta_tikz(dibujo_0)

# %%
#| fig-cap: "Carga semanal de técnicos con inicios más tempranos"
#| label: fig-cargasObra0
plot_cargas(gantt_df=gantt_0, limite_maximo_recursos=None)

# %%
inicios_0 = calendario_obra['inicio_mas_temprano'].astype(int)
carga_0 = perfil(datos_obra, inicios_0)
assert list(carga_0) == [int(c) for c in cargas_de(gantt_0)]
ss_0 = int((carga_0 ** 2).sum())
total_0 = int(carga_0.sum())

# %%
Markdown(f'''Con inicios más tempranos, la carga semanal es {lista_y([str(c) for c in carga_0])} técnicos, y la suma de cuadrados vale

{cuadrados_txt(carga_0)}.

**Respuesta:** suma de cuadrados **{ss_0}**. Como referencia, la carga total es {total_0} técnicos·semana; repartida por igual en {T_obra} semanas daría {coma(total_0 / T_obra, 1)} técnicos por semana y un mínimo teórico de {total_0}²/{T_obra} = {coma(total_0 ** 2 / T_obra, 1)}.''')

# %% [markdown]
# ### Apartado 3

# %%
display(Markdown(pregunta_3))

# %% [markdown]
# Desarrollo paso a paso: arriba, el cuadro de sumas de cuadrados de cada actividad en cada retraso; abajo, el Gantt correspondiente (avance con los botones):

# %%
proyecto_obra.copy().display_nivelar_pasos_tikz(datos_obra.copy(), duration_label='duration', resource_label='resources')

# %%
desplazamientos, cuadrados, datos_niv, gantt_niv, dibujo_niv = proyecto_obra.copy().nivelar(
    datos_obra.copy(), 'duration', 'resources', report=False)

# %%
#| fig-cap: "Gantt estabilizado; las esperas aparecen rayadas"
#| label: fig-ganttObra1
pinta_tikz(dibujo_niv)

# %%
#| fig-cap: "Carga semanal de técnicos tras estabilizar"
#| label: fig-cargasObra1
plot_cargas(gantt_df=gantt_niv, limite_maximo_recursos=None)

# %%
esperas = {a: int(v) for a, v in desplazamientos['desplazamientos'].items()}
inicios_1 = inicios_con_esperas(datos_obra, esperas)
carga_1 = perfil(datos_obra, inicios_1)
assert list(carga_1) == [int(c) for c in cargas_de(gantt_niv)]
assert int((inicios_1 + datos_obra['duration']).max()) == T_obra
ss_1 = int((carga_1 ** 2).sum())
orden = list(cuadrados.data.index)
fin_temprano = calendario_obra['fin_mas_temprano'].astype(int)
inicio_tardio = calendario_obra['inicio_mas_tardio'].astype(int)
holgura_1 = (inicio_tardio - inicios_1).astype(int)
assert (holgura_1 == 0).all()


def paso_txt(a):
    fila = cuadrados.data.loc[a].dropna().astype(int)
    probados = ', '.join(f'{r} → {v}' for r, v in fila.items())
    r = esperas[a]
    eleccion = (f'se retrasa **{r} semana{"s" if r > 1 else ""}**' if r > 0
                else 'no se mueve')
    return f'- **{a}** (fin más temprano {fin_temprano[a]}, holgura {holgura_0[a]}). Retrasos probados y suma de cuadrados: {probados}. {eleccion.capitalize()}.'


empujadas = [a for a in no_criticas_0 if a != orden[0] and inicios_1[a] - esperas[a] > inicios_0[a]]
Markdown(f'''Orden de estudio: {lista_y(orden)}. {orden[1]} y {orden[2]} terminan a la vez (semana {fin_temprano[orden[1]]}); va antes {orden[1]} porque tiene más holgura ({holgura_0[orden[1]]} frente a {holgura_0[orden[2]]}).

{chr(10).join(paso_txt(a) for a in orden)}

Al retrasar {orden[0]} se empuja a sus sucesoras {lista_y(empujadas)}: {orden[2]} gasta así su única semana de holgura y, cuando le llega el turno, ya no admite ningún retraso; {orden[1]} conserva {holgura_0[orden[1]] - (inicios_1[orden[1]] - esperas[orden[1]] - inicios_0[orden[1]])} de sus {holgura_0[orden[1]]} semanas, que son las que se ensayan.

Perfil final: {lista_y([str(c) for c in carga_1])} técnicos, con suma de cuadrados {cuadrados_txt(carga_1)}.

**Respuesta:** se retrasa {lista_y([f"{a} {esperas[a]} semana{'s' if esperas[a] > 1 else ''}" for a in orden if esperas[a] > 0])}, y la suma de cuadrados baja de {ss_0} a **{ss_1}** (el mínimo teórico era {coma(total_0 ** 2 / T_obra, 1)}). No hace falta un segundo ciclo: tras el primero, a {lista_y(no_criticas_0)} no les queda holgura (todas las actividades de la fase 1 son ya críticas y la duración sigue siendo {T_obra} semanas), de modo que no hay ningún retraso que ensayar.''')

# %% [markdown]
# ## Parte 2: Montecarlo, fase 2

# %%
nodos = list(proyecto_servicio.nodes)
medias = {a: round(sum(p * datos_servicio.loc[a, c] for p, c in zip(PROB, ('optimista', 'mas_probable', 'pesimista'))), 1)
          for a in datos_servicio.index}
t_pert, llegadas_pert = tiempos_nodos(proyecto_servicio, medias)

# %% [markdown]
# ### Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| fig-cap: "Grafo PERT de la fase 2 (nudo 1 = fin de G)"
#| label: fig-pertServicio
proyecto_servicio.pert()

# %%
G_s = proyecto_servicio.pert_graph
arcos = [(i, k, d['activity']) for i, k, d in G_s.edges(data=True)]
dur_arco = {a: (0.0 if a.startswith('@') else medias[a]) for _, _, a in arcos}
t_tarde = {nodos[-1]: t_pert[nodos[-1]]}
for j in reversed(nodos[:-1]):
    t_tarde[j] = round(min(t_tarde[k] - dur_arco[a] for i, k, a in arcos if i == j), 1)
criticos = [j for j in nodos if abs(t_pert[j] - t_tarde[j]) < 1e-9]
caminos = []


def sigue(j, camino):
    if j == nodos[-1]:
        caminos.append(camino)
        return
    for i, k, a in arcos:
        if i == j and k in criticos and abs(t_pert[i] + dur_arco[a] - t_pert[k]) < 1e-9:
            sigue(k, camino + [(a, k)])


sigue(nodos[0], [])
assert caminos

# %%
#| tbl-cap: "Matriz de Zaderenko con las duraciones medias: tiempos tempranos (última columna) y tardíos (última fila)"
#| label: tbl-zaderenko
zad = pd.DataFrame('', index=nodos + ['tardío'], columns=nodos + ['temprano'])
for i, k, a in arcos:
    zad.loc[i, k] = f'{coma(dur_arco[a])} ({nombre_arco(a)})'
for j in nodos:
    zad.loc[j, 'temprano'] = coma(t_pert[j])
    zad.loc['tardío', j] = coma(t_tarde[j])
zad.index.name = 'nudo'
zad

# %%
def camino_txt(c):
    return nodos[0] + ''.join(f' –{nombre_arco(a)}→ {k}' for a, k in c)


Markdown(f'''Se parte de las medias {lista_y([f"{a} = {coma(medias[a])}" for a in medias])} semanas. Hacia delante, cada nudo toma el máximo de las llegadas; hacia atrás, el mínimo de «tardío del siguiente − duración».

- **Tiempos tempranos:** {lista_y([f"nudo {j}: {coma(t_pert[j])}" for j in nodos])} (la fase 2 terminaría en la semana **{coma(T_obra + t_pert[nodos[-1]])}** del proyecto).
- **Tiempos tardíos:** {lista_y([f"nudo {j}: {coma(t_tarde[j])}" for j in nodos])}.
- **Nudos críticos** (temprano = tardío): {lista_y(criticos)}. Los nudos de convergencia son {lista_y([j for j in nodos if sum(1 for _, k, _ in arcos if k == j) > 1])}.

**Respuesta:** el camino crítico con valores medios es {" y ".join("**" + camino_txt(c) + "**" for c in caminos)}.''')

# %% [markdown]
# ### Apartado 5

# %%
display(Markdown(pregunta_5))

# %%
#| tbl-cap: "Duraciones muestreadas y tiempos tempranos de los nudos en cada iteración (semanas desde el fin de G); «nudo 3 + J» es la llegada de J al nudo 4"
#| label: tbl-montecarlo
assert sorted((i, a) for i, _, a in proyecto_servicio.pert_graph.in_edges('4', data='activity')) == [('1', 'K'), ('3', 'J')]
filas = {}
for k in muestreo.index:
    dd = {a: float(muestreo.loc[k, a]) for a in datos_servicio.index}
    t, _ = tiempos_nodos(proyecto_servicio, dd)
    fila = dict(dd)
    for j in nodos[1:]:
        fila[f'nudo {j}'] = t[j]
        if j == '3':
            fila['nudo 3 + J'] = round(t['3'] + dd['J'], 1)
    filas[k] = fila
mc = pd.DataFrame(filas).T
mc.index.name = 'iteración'
cols_nudos = [c for c in mc.columns if c.startswith('nudo')]
cols_mc = list(datos_servicio.index) + cols_nudos      # duraciones muestreadas y, a su derecha, lo que se deriva de ellas
tabla_mc = pd.concat([mc[cols_mc], mc[cols_mc].mean().round(2).to_frame('media').T]).rename(columns={
    'nudo 2': 'nudo 2 = H', 'nudo 3': 'nudo 3 = máx(nudo 2, I)', 'nudo 4': 'nudo 4 = máx(nudo 3 + J, K)', 'nudo 5': 'nudo 5 = nudo 4 + L'})
con_coma(tabla_mc, 2).format(precision=1, decimal=',', subset=pd.IndexSlice[mc.index, :])

# %%
media_sim = {'1': 0.0, **{j: round(mc[f'nudo {j}'].mean(), 2) for j in nodos[1:]}}
assert all(abs(mc[a].mean() - medias[a]) < 1e-9 for a in datos_servicio.index)
f1 = mc.loc[1]
Markdown(f'''El nudo 2 recibe solo H; el 3 es el máximo del nudo 2 (por la ficticia) y de I; el 4, el máximo de «nudo 3 + J» y de K; el 5, el nudo 4 más L. Por ejemplo, en la iteración 1: nudo 2 = {coma(f1["H"])}; nudo 3 = máx({coma(f1["nudo 2"])}; {coma(f1["I"])}) = {coma(f1["nudo 3"])}; nudo 4 = máx({coma(f1["nudo 3"])} + {coma(f1["J"])}; {coma(f1["K"])}) = {coma(f1["nudo 4"])}; nudo 5 = {coma(f1["nudo 4"])} + {coma(f1["L"])} = {coma(f1["nudo 5"])}.

Las medias de las duraciones muestreadas, {lista_y([f"{a}: {coma(mc[a].mean())}" for a in datos_servicio.index])}, coinciden con las de la tabla de actividades; por eso las diferencias con el PERT no se deben a que, por azar, salgan duraciones largas o cortas, sino a los nudos de convergencia.

**Respuesta:** medias de los tiempos tempranos desde el fin de G: {lista_y([f"nudo {j}: {coma(media_sim[j], 2)}" for j in nodos[1:]])}.''')

# %% [markdown]
# ### Apartado 6
#
# **Sesgo de convergencia** (error) de un nudo: media simulada de su tiempo temprano menos su tiempo PERT (con duraciones medias). **Error heredado**: el del nudo que lo precede en el camino crítico PERT. **Error generado**: error menos error heredado.

# %%
display(Markdown(pregunta_6))

# %%
#| tbl-cap: "Error de cada nudo, heredado y generado (semanas)"
#| label: tbl-errores
error = {j: round(media_sim[j] - t_pert[j], 2) for j in nodos}
precede, heredado, generado = {}, {}, {}
for j in nodos:
    criticos = [(i, a) for i, a, v in llegadas_pert[j] if abs(v - t_pert[j]) < 1e-9]
    precede[j] = lista_y([f'{i} ({nombre_arco(a)})' for i, a in criticos]) if criticos else '—'
    heredado[j] = max((error[i] for i, _ in criticos), default=0.0)
    assert len({error[i] for i, _ in criticos}) <= 1   # sin ambigüedad: todos los precedentes críticos traen el mismo error
    generado[j] = round(error[j] - heredado[j], 2)
tabla_err = pd.DataFrame({
    'fecha PERT': {j: t_pert[j] for j in nodos},
    'media simulada': media_sim,
    'error': error,
    'precedente en el camino crítico': precede,
    'error heredado': heredado,
    'error generado': generado,
})
tabla_err.index.name = 'nudo'
con_coma(tabla_err, 2)

# %%
# Valores exactos (infinitas iteraciones): se enumeran las 3^5 = 243 combinaciones de duraciones
valores = {a: list(zip((datos_servicio.loc[a, c] for c in ('optimista', 'mas_probable', 'pesimista')), PROB))
           for a in datos_servicio.index}
media_exacta = {j: 0.0 for j in nodos}
for combo in product(*valores.values()):
    p = float(np.prod([q for _, q in combo]))
    dd = {a: v for a, (v, _) in zip(valores, combo)}
    t, _ = tiempos_nodos(proyecto_servicio, dd)
    for j in nodos:
        media_exacta[j] += p * t[j]
error_exacto = {j: media_exacta[j] - t_pert[j] for j in nodos}

j3, j4, j5 = '3', '4', '5'
Markdown(f'''- **Nudos 1 y 2:** el nudo 1 es el origen (fin de G, sin error). Al nudo 2 solo llega H y la media simulada de H es exactamente 4,2: no hereda ni genera error.
- **Nudo 3 (convergencia de H e I):** las dos llegadas son críticas en el PERT y vienen de nudos sin error. Todo su error, **{coma(error[j3], 2)}**, se genera en él: el PERT toma el máximo de las medias (4,2), cuando lo que importa es la media del máximo ({coma(media_sim[j3], 2)}).
- **Nudo 4 (convergencia de J y K):** hereda el error del nudo 3 ({coma(heredado[j4], 2)}), porque el camino crítico PERT llega por J, y genera **{coma(generado[j4], 2)}** más, por las iteraciones en que K llega después que J ({lista_y([str(k) for k in mc.index if mc.loc[k, "K"] > mc.loc[k, "nudo 3 + J"]])}). Error total, {coma(error[j4], 2)}.
- **Nudo 5:** hereda los {coma(heredado[j5], 2)} del nudo 4 y no genera nada.

Ningún nudo genera error negativo: en cada iteración, la fecha del nudo es el máximo de sus llegadas y, por tanto, nunca es menor que la llegada por el precedente crítico. Al promediar, la media del nudo no baja de la media del precedente más la duración media de la actividad, que es lo que suma el PERT (desigualdad de Jensen: la media del máximo es mayor o igual que el máximo de las medias).

El nudo 5 recibe una sola actividad: en cada iteración vale «nudo 4 + L», y la media de una suma es la suma de las medias. Una actividad aleatoria no sesga por sí sola la fecha media; solo la sesga el **máximo** de un nudo de convergencia.

**Respuesta:** errores {lista_y([f"nudo {j}: {coma(error[j], 2)}" for j in nodos])}. Se genera error solo en los nudos de convergencia: {coma(generado[j3], 2)} en el 3 y {coma(generado[j4], 2)} en el 4. El final de la fase 2 se espera en la semana {coma(T_obra + media_sim[j5], 2)}, no en la {coma(T_obra + t_pert[j5])} del PERT. Con infinitas iteraciones (las 243 combinaciones posibles de duraciones, con su probabilidad), los errores serían {coma(error_exacto[j3], 2)} (nudo 3) y {coma(error_exacto[j4], 2)} (nudo 4), con {coma(error_exacto[j4] - error_exacto[j3], 2)} generado en el 4: las 10 iteraciones dan una buena aproximación.''')

