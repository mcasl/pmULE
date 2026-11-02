# ---
# title: Creativo 08
# subtitle: "la cadena de montaje de Zaderenko: dos proyectos, un horno; ¿quién espera y cuánto cuesta?"
# coleccion: 22_creativos
# variante: dos-proyectos-recurso-compartido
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
                   plural, lista_y, ordena_ruta, limpia_tabla, gantt_tramos_tikz)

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
# Su taller ejecuta a la vez **dos pedidos** (proyecto X: un intercambiador; proyecto Y: un conjunto de soportes). Las dos redes son independientes **salvo por un recurso**: el **horno de tratamiento térmico**, único en el taller, que necesitan la actividad **D del proyecto X** y la actividad **C del proyecto Y**, y que solo admite una pieza a la vez (semanas completas).
#
# Cada contrato tiene su penalización por semana de retraso sobre la duración de su propia red: **5 k€/semana el proyecto X** y **4 k€/semana el proyecto Y**.

# %%
#| tbl-cap: "Proyecto X (intercambiador)"
#| label: tbl-proyectoX
datos_X = pd.DataFrame([
#  activity, descripcion                   , predecessor, duration
    ('A'     , 'Preparación y corte'        , '---'      , 2       ),
    ('B'     , 'Soldadura del haz'          , 'A'        , 2       ),
    ('D'     , 'Tratamiento térmico (horno)', 'B'        , 2       ),
    ('E'     , 'Pruebas y acabado'          , 'D'        , 3       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_X

# %%
#| tbl-cap: "Proyecto Y (soportes)"
#| label: tbl-proyectoY
datos_Y = pd.DataFrame([
#  activity, descripcion                   , predecessor, duration
    ('F'     , 'Acopio y despiece'          , '---'      , 3       ),
    ('G'     , 'Armado de los soportes'     , 'F'        , 1       ),
    ('C'     , 'Tratamiento térmico (horno)', 'G'        , 2       ),
    ('H'     , 'Pintura y entrega'          , 'C'        , 2       ),
    ('I'     , 'Mecanizado de placas base'  , 'F'        , 4       ),
    ('J'     , 'Montaje final'              , 'I,H'      , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_Y

# %%
pregunta_1 = "1. Resuelva cada red por Zaderenko y obtenga su calendario y sus holguras. ¿Qué duración tiene cada proyecto por separado y por qué semanas pasa el horno en cada uno (fechas tempranas y tardías de D y de C)?  "
pregunta_2 = "2. Construya el calendario conjunto del horno con los inicios más tempranos. ¿Hay conflicto? ¿En qué semanas?  "
pregunta_3 = "3. Compare las dos ordenaciones posibles (X primero en el horno, o Y primero) usando las holguras de cada red: retraso que sufre cada proyecto y coste total de penalizaciones. ¿Cuál es la ordenación óptima?  "
pregunta_4 = "4. El fabricante del horno ofrece habilitar un segundo turno durante dos semanas por 3 k€, lo que permitiría tratar las dos piezas a la vez. ¿Compensa? Compare con la mejor ordenación del apartado 3.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
pen_X, pen_Y = 5, 4
pX = PredecessorTable.from_dataframe_of_strings(datos_X, activity='activity', predecessor='predecessor').create_project()
pY = PredecessorTable.from_dataframe_of_strings(datos_Y, activity='activity', predecessor='predecessor').create_project()
cal_X = pX.calendar(datos_X['duration'])
cal_Y = pY.calendar(datos_Y['duration'])
dur_X = int(pX.duration(datos_X['duration']))
dur_Y = int(pY.duration(datos_Y['duration']))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Zaderenko del proyecto X"
#| label: fig-zaderenkoX
pX.display_zaderenko_tikz(datos_X['duration'])

# %%
#| tbl-cap: "Calendario del proyecto X"
#| label: tbl-calX
pX.display_calendario(datos_X['duration'])

# %%
#| fig-cap: "Zaderenko del proyecto Y"
#| label: fig-zaderenkoY
pY.display_zaderenko_tikz(datos_Y['duration'])

# %%
#| tbl-cap: "Calendario del proyecto Y"
#| label: tbl-calY
pY.display_calendario(datos_Y['duration'])

# %%
def ventana(cal, a):
    es, ef = int(cal.loc[a, 'inicio_mas_temprano']), int(cal.loc[a, 'fin_mas_temprano'])
    ls, lf = int(cal.loc[a, 'inicio_mas_tardio']), int(cal.loc[a, 'fin_mas_tardio'])
    return es, ef, ls, lf

esD, efD, lsD, lfD = ventana(cal_X, 'D')
esC, efC, lsC, lfC = ventana(cal_Y, 'C')
H_D, H_C = int(cal_X.loc['D', 'H_total']), int(cal_Y.loc['C', 'H_total'])
Markdown(f'''**Respuesta:** X dura **{dur_X} semanas** (camino crítico {criticas_txt(pX, datos_X['duration'])}) e Y dura **{dur_Y}** ({criticas_txt(pY, datos_Y['duration'])}).
El horno lo usa D en las semanas **{esD + 1}–{efD}** como pronto ({lsD + 1}–{lfD} como tarde: holgura {H_D}),
y C en las semanas **{esC + 1}–{efC}** como pronto ({lsC + 1}–{lfC} como tarde: holgura **{H_C}**). La holgura de C será la clave del apartado 3.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "Ocupación del horno con los inicios más tempranos"
#| label: tbl-horno
horizonte = max(dur_X, dur_Y)
uso = pd.DataFrame('', index=['D (proyecto X)', 'C (proyecto Y)'], columns=range(1, horizonte + 1))
for s in range(esD + 1, efD + 1):
    uso.loc['D (proyecto X)', s] = '🔥'
for s in range(esC + 1, efC + 1):
    uso.loc['C (proyecto Y)', s] = '🔥'
display(uso)

conflicto = sorted(set(range(esD + 1, efD + 1)) & set(range(esC + 1, efC + 1)))

# %%
Markdown(f'''**Respuesta:** {'sí hay conflicto: las dos piezas quieren el horno en ' + ('la semana ' if len(conflicto) == 1 else 'las semanas ') + lista_y([str(s) for s in conflicto]) if conflicto else 'no hay conflicto'}. Las redes, cada una por su lado, son perfectamente válidas; el problema solo aparece al superponer los calendarios sobre el recurso común — por eso un taller no puede planificar pedido a pedido.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
# Ordenación 1: X primero (D en sus fechas tempranas); C espera a que el horno quede libre
inicio_C_1 = max(esC, efD)              # C no puede empezar antes de que D termine
retraso_C_1 = inicio_C_1 - esC          # semanas que C se mueve respecto a su fecha temprana
retraso_Y_1 = max(0, retraso_C_1 - H_C) # lo que no absorbe la holgura va al final del proyecto
retraso_X_1 = 0
coste_1 = retraso_X_1 * pen_X + retraso_Y_1 * pen_Y

# Ordenación 2: Y primero (C en sus fechas tempranas); D espera
inicio_D_2 = max(esD, efC)
retraso_D_2 = inicio_D_2 - esD
retraso_X_2 = max(0, retraso_D_2 - H_D)
retraso_Y_2 = 0
coste_2 = retraso_X_2 * pen_X + retraso_Y_2 * pen_Y

#| tbl-cap: "Las dos ordenaciones del horno"
#| label: tbl-ordenaciones
tabla_ord = pd.DataFrame([
    ('X primero', f'D: semanas {esD + 1}–{efD}', f'C espera {plural(retraso_C_1, "semana")}; su holgura ({H_C}) absorbe {min(H_C, retraso_C_1)}',
     retraso_X_1, retraso_Y_1, coste_1),
    ('Y primero', f'C: semanas {esC + 1}–{efC}', f'D espera {plural(retraso_D_2, "semana")}; su holgura ({H_D}) absorbe {min(H_D, retraso_D_2)}',
     retraso_X_2, retraso_Y_2, coste_2),
], columns=['ordenación', 'horno', 'efecto en el otro proyecto', 'retraso X (sem)', 'retraso Y (sem)', 'coste (k€)']).set_index('ordenación')
display(tabla_ord)

# %%
mejor = tabla_ord['coste (k€)'].idxmin()
Markdown(f'''Comprobación con la red: si C se retrasa {retraso_C_1} semana{'s' if retraso_C_1 != 1 else ''}, su holgura total de {H_C} absorbe parte, y el proyecto Y termina en la semana {dur_Y + retraso_Y_1}; si D se retrasa {retraso_D_2}, al ser crítica (holgura {H_D}) el proyecto X se va a la semana {dur_X + retraso_X_2}.

**Respuesta:** la ordenación óptima es **{mejor}** ({tabla_ord.loc[mejor, 'coste (k€)']:g} k€ frente a {tabla_ord['coste (k€)'].max():g}). La regla general no es «primero el proyecto con más penalización», sino **primero el que no puede esperar**: se compara, para cada ordenación, penalización × retraso *no absorbido por la holgura*. La holgura de C hace barato que Y espere; X no tiene esa suerte.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
coste_turno = 3
mejor_coste = float(tabla_ord['coste (k€)'].min())
Markdown(f'''Con el segundo turno las dos piezas se tratan a la vez: nadie espera, ningún proyecto se retrasa y el coste es el del turno, **{coste_turno} k€**.

**Respuesta:** {'compensa' if coste_turno < mejor_coste else 'no compensa'}: {coste_turno} k€ del turno frente a {mejor_coste:g} k€ de la mejor ordenación. {'Pagar por capacidad extra del cuello de botella es más barato que pagar penalizaciones: el horno es, en pequeño, la lección de la teoría de las restricciones — el dinero se gana o se pierde en el recurso que limita.' if coste_turno < mejor_coste else 'La espera bien ordenada (usando las holguras) es más barata que la capacidad extra.'}''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Dos proyectos independientes que comparten un recurso único…', ['pueden retrasarse aunque cada red, por separado, esté bien planificada', 'no interfieren si sus caminos críticos no usan el recurso', 'se resuelven sumando sus duraciones', 'solo interfieren si tienen la misma penalización'],
     'El conflicto aparece al superponer calendarios sobre el recurso común, no dentro de cada red.'),
    ('Para decidir qué proyecto espera por un recurso compartido se compara…', ['penalización × retraso no absorbido por la holgura, en cada ordenación', 'las penalizaciones por semana, y espera el de menor penalización', 'las duraciones de los proyectos', 'los caminos críticos más largos'],
     'La holgura abarata la espera: lo que cuesta es el retraso que llega al final del proyecto.'),
    ('Pagar capacidad extra en el recurso cuello de botella compensa cuando…', ['su coste es menor que las penalizaciones de la mejor ordenación posible', 'siempre: los cuellos de botella deben eliminarse', 'nunca: es mejor usar las holguras', 'el recurso lo usan actividades críticas'],
     'Es una comparación de costes: capacidad extra contra la mejor espera ordenada.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_08.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 08 — la cadena de montaje de Zaderenko'))
muestra_test(preguntas_test)
