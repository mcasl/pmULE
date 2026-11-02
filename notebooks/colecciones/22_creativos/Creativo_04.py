# ---
# title: Creativo 04
# subtitle: "reparto de recursos en el taller: dos caminos críticos, límite de 7 operarios y el camino crítico con recursos"
# coleccion: 22_creativos
# variante: zaderenko-asignacion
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
import networkx as nx
from scipy.stats import norm
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)

_aqui = os.path.abspath('.')
while _aqui != os.path.dirname(_aqui) and not os.path.isfile(os.path.join(_aqui, 'src', 'pmule.py')):
    _aqui = os.path.dirname(_aqui)
sys.path.append(os.path.join(_aqui, 'src'))
from pmule import (PredecessorTable, ProjectGraph, EarnedValue,
                   pinta_tikz, plot_cargas, plot_curvas_valor_ganado,
                   tanto_por_uno, ordena_rutas, muestra_test,
                   plural, lista_y, ordena_ruta, limpia_tabla, gantt_tramos_tikz)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
def tabla_asignacion(proyecto, datos, maximo, recurso='resources', duracion='duration'):
    """Semanas en que la demanda supera el límite: orden de prioridad, qué entra y qué se aplaza y por qué."""
    pasos, finales, _, _ = proyecto.copy().asignar_pasos(datos.copy(), duracion, recurso, maximo)
    filas = []
    for ps in pasos:
        if ps['total'] <= ps['limite']:
            continue
        t, L = ps['periodo'], int(ps['limite'])
        orden, aplazadas, acum = [], [], 0
        for a, f in ps['candidatas'].iterrows():
            r = int(f[t])
            orden.append(f'{a} (en curso, {r})' if f['Empezadas'] else f'{a} (H={int(f["H_total"])}, d={int(f[duracion])}, {r})')
            if a in ps['se_programan']:
                acum += r
            else:
                aplazadas.append(f'{a}: {acum} + {r} = {acum + r} > {L}')
        filas.append({'semana': t, 'límite': L, 'demanda': int(ps['total']),
                      'orden de prioridad (holgura, duración, recurso)': ' › '.join(orden),
                      'entran': lista_y(sorted(ps['se_programan'])) if ps['se_programan'] else '—',
                      'se aplazan una semana (no caben)': '; '.join(aplazadas)})
    return pd.DataFrame(filas).set_index('semana') if filas else Markdown('En ninguna semana la demanda supera el límite: no hay que aplazar nada.')


def primera_critica_aplazada(proyecto, datos, maximo, recurso='resources', duracion='duration'):
    """(semana, actividad) de la primera actividad sin holgura que la asignación tiene que aplazar, o None."""
    pasos, _, _, _ = proyecto.copy().asignar_pasos(datos.copy(), duracion, recurso, maximo)
    for ps in pasos:
        for a in ps['candidatas'].index:
            if a in ps['se_retrasan'] and float(ps['candidatas'].loc[a, 'H_total']) == 0:
                return ps['periodo'], a
    return None


def esperas_asignacion(datos_asignados):
    """{actividad: semanas de espera} a partir de las filas 💤 que añade la asignación."""
    e = datos_asignados[datos_asignados.index.str.startswith('💤')]
    return {i[1:]: int(f.duration) for i, f in e.iterrows()}


def duracion_gantt(gantt_df):
    """Duración del proyecto según las columnas-semana de un Gantt de pmule."""
    return int(max(c for c in gantt_df.data.columns if not isinstance(c, str)))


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
# Un taller de calderería va a fabricar e instalar un **colector de proceso**. El cuadro de prelaciones, las duraciones (semanas) y los operarios que ocupa cada actividad mientras dura son:

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                          , predecessor, duration, resources
    ('A'     , 'Corte y preparación de chapa'      , '---'      , 2       , 3        ),
    ('B'     , 'Mecanizado de bridas y tubuladuras', 'A'        , 4       , 4        ),
    ('C'     , 'Soldadura del cuerpo'              , 'A'        , 3       , 5        ),
    ('D'     , 'Tratamiento térmico'               , 'B'        , 3       , 2        ),
    ('E'     , 'Montaje en bancada'                , 'C'        , 4       , 3        ),
    ('F'     , 'Cableado e instrumentación'        , 'C'        , 2       , 2        ),
    ('G'     , 'Ajuste y alineación final'         , 'D,E'      , 2       , 4        ),
    ('H'     , 'Pruebas hidráulicas y entrega'     , 'G,F'      , 1       , 2        ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'resources']).set_index('activity')
datos_enunciado

# %% [markdown]
# El taller dispone de una plantilla de **7 operarios** polivalentes. El jefe de taller sostiene que «el camino crítico da 12 semanas, así que en 12 semanas se entrega».

# %%
pregunta_1 = "1. Resuelva la red por Zaderenko: tiempos de los sucesos, calendario de las actividades y holguras. ¿Cuáles son los caminos críticos?  "
pregunta_2 = "2. Dibuje el Gantt de inicios más tempranos con las cargas de operarios. ¿Cuál es el pico de plantilla y en qué semanas se supera el límite de 7?  "
pregunta_3 = "3. Aplique la asignación de recursos con el límite de 7 operarios. ¿Qué actividades se aplazan, cuánto dura ahora el proyecto y por qué se equivoca el jefe de taller?  "
pregunta_4 = "4. Interprete: ¿qué secuencia de actividades limita realmente la entrega una vez contados los operarios (el «camino crítico con recursos»)? Si pudiera contratar 2 operarios de refuerzo solo durante las semanas 3 a 6, ¿recuperaría las 12 semanas? Compruébelo.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
limite = 7
datos_proyecto = datos_enunciado.copy()
prelaciones = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor')
proyecto = prelaciones.create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion_red = int(proyecto.duration(datos_proyecto['duration']))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %% [markdown]
# Resolución por Zaderenko paso a paso (el primer paso muestra la matriz resuelta; con los botones se reconstruye desde el principio):

# %%
#| fig-cap: "Matriz de Zaderenko con el grafo PERT"
#| label: fig-zaderenko
proyecto.display_zaderenko_tikz(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario de las actividades y holguras"
#| label: tbl-calendario
proyecto.display_calendario(datos_proyecto['duration'])

# %%
Markdown(f'''**Respuesta:** la duración de la red es de **{duracion_red} semanas** y hay **{len(proyecto.critical_path(datos_proyecto['duration']))} caminos críticos**: {criticas_txt(proyecto, datos_proyecto['duration'])}. Solo F tiene holgura apreciable; el resto de la red está tensa.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| fig-cap: "Gantt de inicios más tempranos con las cargas de operarios"
#| label: fig-ganttCargas
gantt_inicial, dibujo = proyecto.copy().gantt_cargas(datos_proyecto.copy(), 'duration', 'resources', report=False, tikz=True, params=GANTT_PARAMS)
pinta_tikz(dibujo)

# %%
#| fig-cap: "Diagrama de cargas de operarios con el límite de plantilla"
#| label: fig-cargas
plot_cargas(gantt_df=gantt_inicial, limite_maximo_recursos=limite)

# %%
cargas = gantt_inicial.data.loc['Total'].drop('H_total', errors='ignore')
cargas = cargas[[c for c in cargas.index if not isinstance(c, str)]].astype(int)
semanas_exceso = [int(s) for s in cargas.index if cargas[s] > limite]
Markdown(f'''**Respuesta:** el pico de plantilla es de **{int(cargas.max())} operarios** y el límite de {limite} se supera en las semanas **{lista_y([str(s) for s in semanas_exceso])}** (cargas: {'; '.join(f"semana {int(s)}: {int(cargas[s])}" for s in semanas_exceso)}). El plan de inicios más tempranos es físicamente imposible para este taller.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %% [markdown]
# La asignación recorre las semanas en orden; cuando la demanda supera el límite, ordena las actividades candidatas (las en curso primero; después por holgura total creciente, duración decreciente y recurso decreciente) y aplaza las que no caben:

# %%
#| fig-cap: "Asignación de recursos paso a paso"
#| label: fig-asignacion
proyecto.copy().display_asignar_pasos_tikz(datos_proyecto.copy(), 'duration', 'resources', maximo=[limite])

# %%
#| tbl-cap: "Semanas conflictivas: prioridades, qué entra y qué se aplaza"
#| label: tbl-conflictos
display(tabla_asignacion(proyecto, datos_proyecto, [limite]))

# %%
proyecto_asignado = proyecto.copy()
datos_asignados, gantt_asignado, dibujo_asignado = proyecto_asignado.asignar(
    data=datos_proyecto.copy(), duration_label='duration', resource_label='resources',
    maximo=[limite], report=False, params=GANTT_PARAMS)

# %%
#| fig-cap: "Gantt resultante de la asignación con 7 operarios"
#| label: fig-ganttAsignado
pinta_tikz(dibujo_asignado)

# %%
duracion_asignada = duracion_gantt(gantt_asignado)
esperas = esperas_asignacion(datos_asignados)
critica_aplazada = primera_critica_aplazada(proyecto, datos_proyecto, [limite])
esperas_txt = '; '.join(f'{a} espera {plural(s, "semana")}' for a, s in sorted(esperas.items())) if esperas else 'ninguna espera'
Markdown(f'''**Respuesta:** con el límite de {limite} operarios el proyecto dura **{duracion_asignada} semanas**, {duracion_asignada - duracion_red} más que las {duracion_red} de la red ({esperas_txt}). El jefe de taller se equivoca porque el camino crítico clásico solo mira las prelaciones: supone operarios infinitos. En cuanto dos actividades sin holgura compiten por la misma plantilla{f" (la primera víctima es {critica_aplazada[1]}, aplazada en la semana {critica_aplazada[0]})" if critica_aplazada else ""}, una de las dos tiene que esperar, y esa espera va directa a la fecha de entrega.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
# Secuencia limitante: actividades sin holgura en el calendario asignado (esperas incluidas)
refuerzo = [limite, limite] + [limite + 2] * 4 + [limite]     # semanas 3–6 con 2 operarios más
proyecto_refuerzo = proyecto.copy()
datos_ref, gantt_ref, dibujo_ref = proyecto_refuerzo.asignar(
    data=datos_proyecto.copy(), duration_label='duration', resource_label='resources',
    maximo=refuerzo, report=False, params=GANTT_PARAMS)
duracion_refuerzo = duracion_gantt(gantt_ref)

# %%
#| fig-cap: "Gantt con 2 operarios de refuerzo en las semanas 3 a 6"
#| label: fig-ganttRefuerzo
pinta_tikz(dibujo_ref)

# %%
Markdown(f'''La secuencia que limita la entrega ya no es solo una cadena de prelaciones: es una cadena de prelaciones **y de recursos**. En el Gantt asignado se lee qué actividad espera a que otra libere operarios aunque la red se lo permitiera: ese encadenamiento (prelación o recurso, lo que llegue más tarde) es el **camino crítico con recursos** — la idea que la cadena crítica convierte en método.

Con 2 operarios de refuerzo en las semanas 3 a 6 (límite {limite + 2} esas semanas, {limite} el resto) el proyecto dura **{duracion_refuerzo} semanas**: {'recupera las ' + str(duracion_red) + ' de la red, porque el único cuello estaba en esas semanas' if duracion_refuerzo == duracion_red else f'todavía no recupera las {duracion_red} de la red: queda algún conflicto fuera de esa ventana'}.

**Respuesta:** la entrega la limita la cadena con esperas del Gantt asignado, no el camino crítico clásico; el refuerzo de 2 operarios en las semanas 3 a 6 {'sí' if duracion_refuerzo == duracion_red else 'no'} devuelve el proyecto a {duracion_red} semanas (lo deja en {duracion_refuerzo}).''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La duración que da el camino crítico clásico supone…', ['recursos ilimitados: solo cuenta las prelaciones', 'que los recursos están nivelados', 'que hay un único camino crítico', 'que las holguras son nulas'],
     'El CPM ignora los recursos; con plantilla finita la duración real puede ser mayor.'),
    ('En la asignación de recursos, cuando dos actividades sin holgura no caben a la vez…', ['una se aplaza y el proyecto se alarga', 'se reparte el recurso a partes iguales', 'se acorta la más larga', 'el algoritmo falla'],
     'Sin holgura no hay dónde esconder la espera: va directa al final.'),
    ('El «camino crítico con recursos» de un proyecto es…', ['la cadena de actividades enlazadas por prelaciones o por esperas de recursos que determina la entrega', 'el camino crítico de la red más largo', 'la actividad con más operarios', 'el conjunto de actividades con holgura cero en la red'],
     'Es la cadena limitante real: prelación o recurso, lo que llegue más tarde (base de la cadena crítica).'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_04.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 04 — reparto de recursos en el taller'))
muestra_test(preguntas_test)
