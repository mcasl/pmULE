# ---
# title: Creativo 01
# subtitle: "el hospital que no puede parar: +3 semanas en C, −1 en E; penalización 6 k€/semana"
# coleccion: 22_creativos
# variante: hospital-replanificacion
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
pd.set_option('display.max_colwidth', None)   # las columnas «… = suma» no se truncan con «...»

# Versión local de la librería: se busca src/pmule.py subiendo desde el directorio actual
_aqui = os.path.abspath('.')
while _aqui != os.path.dirname(_aqui) and not os.path.isfile(os.path.join(_aqui, 'src', 'pmule.py')):
    _aqui = os.path.dirname(_aqui)
sys.path.append(os.path.join(_aqui, 'src'))
from pmule import (PredecessorTable, ProjectGraph, EarnedValue,
                   pinta_tikz, plot_cargas, plot_curvas_valor_ganado,
                   tanto_por_uno, ordena_rutas, muestra_test,
                   explica_camino_critico, explica_rutas, explica_suma, explica_sigma_ruta,
                   explica_probabilidad, explica_intervalo, explica_percentil,
                   display_normal_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla, gantt_tramos_tikz)

GANTT_PARAMS = dict(arrows=True)   # flechas de prelación en los diagramas de Gantt (rojas las críticas)


# %%
# Funciones auxiliares para mostrar los cálculos intermedios paso a paso
from itertools import combinations as _combinations


def detalle_rutas(R, valores, nombre='duración', decimales=0):
    """Suma término a término de un valor (duraciones, varianzas…) a lo largo de cada ruta."""
    filas = {}
    for r in R.index:
        acts = list(R.columns[R.loc[r] == 1])
        total = float(sum(valores[a] for a in acts))
        filas[r] = {'actividades': ' - '.join(acts),
                    f'{nombre} = suma': ' + '.join(f'{a}({valores[a]:.{decimales}f})' for a in acts) + f' = {total:.{decimales}f}',
                    nombre: total}
    return pd.DataFrame(filas).T


def detalle_ackoff(proyecto, duraciones, topes, cur, pasos):
    """En cada paso de Ackoff-Sasieni: rutas críticas, opciones consideradas (actividades comunes y parejas)
    con su coste, y la elegida."""
    R = proyecto.path_matrix(dummies=False)
    d = duraciones.astype(float).copy()
    filas = []
    for paso, elegidas in sorted(pasos.items()):
        L = R @ d[R.columns]
        T = float(L.max())
        criticas = [r for r in L.index if np.isclose(L[r], T)]
        conjuntos = [set(R.columns[R.loc[r] == 1]) for r in criticas]
        con_margen = {x for x in R.columns if d[x] > topes[x] and np.isfinite(cur[x])}
        opciones = {x: float(cur[x]) for x in set.intersection(*conjuntos) & con_margen}
        if len(conjuntos) > 1:
            cand = sorted(set().union(*conjuntos) & con_margen)
            for p, q in _combinations(cand, 2):
                if all(p in s or q in s for s in conjuntos) and p not in opciones and q not in opciones:
                    opciones[f'{p}+{q}'] = float(cur[p] + cur[q])
        orden = sorted(opciones.items(), key=lambda kv: kv[1])
        filas.append({'paso': paso + 1, 'duración': int(T), 'rutas críticas': ', '.join(criticas),
                      'opciones (coste)': '; '.join(f'{k} ({round(v, 2):g})' for k, v in orden[:6]) + (' …' if len(orden) > 6 else ''),
                      'elegida': ', '.join(elegidas), 'coste del paso': float(sum(cur[x] for x in elegidas))})
        for x in elegidas:
            d[x] -= 1
    return pd.DataFrame(filas).set_index('paso')


def criticas_txt(proyecto, duraciones):
    '''Caminos críticos en orden de ejecución: «A–C–F / B–D–F».'''
    cal = proyecto.calendar(duraciones)
    return ' / '.join('–'.join(ordena_ruta(list(r), cal)) for r in proyecto.critical_path(duraciones).values())


def suma_caminos_criticos(p, d, unidad='semanas'):
    '''Cada camino crítico, en orden de ejecución, escrito como suma de duraciones.'''
    cal = p.calendar(d)
    T = float(p.duration(d))
    return '; '.join('–'.join(ordena_ruta(r, cal)) + ' = ' + ' + '.join(f'{float(d[a]):g}' for a in ordena_ruta(r, cal)) + f' = {T:g} {unidad}'
                     for r in p.critical_path(d).values())


def resumen_prob(p, d, sd, plazo):
    '''Duración media, desviación típica del camino crítico (la mayor si hay varios), P(T ≤ plazo) y retraso esperado.'''
    R = p.path_matrix(dummies=False)
    L = R @ d.reindex(R.columns)
    V = R @ (sd.reindex(R.columns).fillna(0) ** 2)
    T = float(L.max()); sigma = float(np.sqrt(V[L == T].max()))
    z = (plazo - T) / sigma
    retraso_esp = sigma * (norm.pdf(z) - z * norm.cdf(-z))      # E[máx(0, X − plazo)] con X ~ N(T, σ)
    return T, sigma, float(norm.cdf(z)), float(retraso_esp)


def explica_retraso_esperado(media, sigma, plazo, unidad='semanas'):
    '''E[máx(0, T − plazo)] con T ~ N(media, σ): σ·(f(z) − z·Φ(−z)) con z = (plazo − μ)/σ.'''
    z = (plazo - media) / sigma
    valor = sigma * (norm.pdf(z) - z * norm.cdf(-z))
    return (f'E[máx(0, T − {plazo:g})] = σ·(f(z) − z·Φ(−z)) con z = ({plazo:g} − {media:g})/{sigma:.3f} = {z:.3f}: '
            f'{sigma:.3f}·({norm.pdf(z):.4f} − ({z:.3f})·{norm.cdf(-z):.4f}) = **{valor:.2f} {unidad}**')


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
# Usted dirige el proyecto de **reforma del ala de consultas externas** de un hospital comarcal. El hospital no puede parar: el ala reformada tiene que entregarse en la **semana 20** desde el inicio de los trabajos, y el contrato con el Servicio de Salud fija una **penalización de 6 k€ por cada semana de retraso** sobre esa fecha (el hospital tiene que seguir alquilando y manteniendo las consultas provisionales instaladas en un módulo prefabricado). El plan aprobado es el siguiente (duraciones en semanas; costes en k€). Las columnas `tope` y `CUR` recogen lo que el contratista ofrece por contrato: duración mínima alcanzable y coste de cada semana que se acorte (infinito si la actividad no puede acelerarse). La columna `sd` es la desviación típica estimada de cada duración.

# %%
#| tbl-cap: "Plan aprobado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                                        , predecessor, duration, tope, CUR   , sd
    ('A'     , 'Licencias, replanteo y vallado'                  , '---'      , 2       , 2   , np.inf, 0.3),
    ('B'     , 'Demoliciones y desescombro'                      , 'A'        , 3       , 3   , np.inf, 0.4),
    ('C'     , 'Instalaciones clínicas (gases medicinales)'      , 'B'        , 6       , 4   , 4     , 1.0),
    ('D'     , 'Electricidad, datos y seguridad'                 , 'B'        , 4       , 3   , 3     , 0.5),
    ('E'     , 'Albañilería y acabados'                          , 'B'        , 5       , 4   , 2     , 0.6),
    ('F'     , 'Equipamiento médico (suministro y montaje)'      , 'C'        , 4       , 3   , 5     , 0.8),
    ('G'     , 'Mobiliario clínico y señalética'                 , 'D,E'      , 3       , 3   , np.inf, 0.4),
    ('H'     , 'Certificaciones y legalización'                  , 'F,G'      , 2       , 2   , np.inf, 0.3),
    ('I'     , 'Traslado de servicios y puesta en marcha'        , 'H'        , 2       , 1   , 6     , 0.4),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'tope', 'CUR', 'sd']).set_index('activity')
datos_enunciado.replace(np.inf, '—')

# %% [markdown]
# Al final de la **semana 5** (A y B han terminado exactamente según el plan y acaban de empezar C, D y E) recibe, el mismo día, dos mensajes:

# %% [markdown]
# > **De: Instaladora de gases medicinales (actividad C)**
# > La homologación de la nueva central de vacío exige ensayos adicionales que no estaban previstos. Necesitaremos **3 semanas más**: 9 en lugar de 6. Los topes y costes de aceleración pactados siguen en vigor (podemos recuperar hasta 2 de esas semanas con turnos dobles, al CUR del contrato); la duración mínima alcanzable pasa a ser de 7 semanas.

# %% [markdown]
# > **De: Jefe de obra (actividad E)**
# > Buenas noticias para compensar: la albañilería va mejor de lo previsto y terminaremos los acabados **una semana antes**: 4 en lugar de 5. Eso que ganamos, ¿no?

# %%
plazo, penalizacion = 20, 6   # semana contractual; k€ por semana de retraso

# %% [markdown]
# Responda a las preguntas siguientes. En las partes con incertidumbre, considere que A y B ya están ejecutadas (su duración ya no es aleatoria: desviación típica cero) y que la duración del proyecto se aproxima con la distribución normal del camino crítico.

# %%
pregunta_1 = "1. Reconstruya el plan original: calendario, camino crítico y holguras. ¿Con cuánta holgura contaba el proyecto respecto a la semana 20?  "
pregunta_2 = "2. Incorpore los dos mensajes y recalcule. ¿Cuánto se retrasa el proyecto si no se hace nada? Separe el efecto de cada mensaje: ¿cuántas semanas aporta el retraso de C y cuántas recupera el adelanto de E? ¿Por qué?  "
pregunta_3 = "3. Sin actuar, ¿qué probabilidad hay de entregar en la semana 20? ¿Y cuál es el retraso esperado (en semanas y en k€ de penalización)?  "
pregunta_4 = "4. Evalúe la aceleración con el algoritmo de Ackoff-Sasieni sobre el plan replanificado: ¿qué cuesta recuperar 1 y 2 semanas, y qué actividades se acortan en cada paso? Compare el coste marginal de cada semana con la penalización de 6 k€/semana. ¿Qué diría un análisis puramente determinista?  "
pregunta_5 = "5. Repita la comparación teniendo en cuenta la incertidumbre: para 0, 1 y 2 semanas de compresión, calcule el coste total esperado (coste de comprimir + penalización esperada). Criterio de decisión: elija la alternativa de menor coste total esperado. ¿Coincide con la respuesta determinista? Comente.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
datos_proyecto = datos_enunciado.copy()
prelaciones = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor')
proyecto = prelaciones.create_project()

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %% [markdown]
# Cálculo de los tiempos de los sucesos y de las holguras paso a paso (el primer paso muestra el grafo resuelto; con los botones se reconstruye desde el principio):

# %%
#| fig-cap: "Grafo PERT del plan original con el camino crítico"
#| label: fig-pertOriginal
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras del plan original"
#| label: tbl-calendarioOriginal
calendario_0 = proyecto.calendar(datos_proyecto['duration'])
display(calendario_0)
duracion_0 = int(proyecto.duration(datos_proyecto['duration']))

# %%
#| fig-cap: "Gantt del plan original (última columna: holgura total)"
#| label: fig-ganttOriginal
_g, _dibujo = proyecto.gantt(datos_proyecto, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''El camino crítico es **{criticas_txt(proyecto, datos_proyecto['duration'])}**: {suma_caminos_criticos(proyecto, datos_proyecto['duration'])}.

**Respuesta:** el plan original dura **{duracion_0} semanas** y el contrato da {plazo}, de modo que el proyecto arrancó con **{plazo - duracion_0} semana{'s' if plazo - duracion_0 != 1 else ''} de margen** sobre la fecha contractual. Las holguras de las actividades son las de la tabla (D y E tienen holgura; C, F, H e I, ninguna).''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
# Plan replanificado: C pasa de 6 a 9 (tope 7), E de 5 a 4 (ya no puede acortarse más)
datos_replan = datos_proyecto.copy()
datos_replan.loc['C', ['duration', 'tope']] = [9, 7]
datos_replan.loc['E', ['duration', 'tope']] = [4, 4]
# A y B ya ejecutadas: no pueden acelerarse y su duración ya no es incierta
datos_replan.loc[['A', 'B'], 'sd'] = 0.0
calendario_1 = proyecto.calendar(datos_replan['duration'])
duracion_1 = int(proyecto.duration(datos_replan['duration']))

# Efectos por separado
d_solo_C = datos_proyecto['duration'].copy(); d_solo_C['C'] = 9
d_solo_E = datos_proyecto['duration'].copy(); d_solo_E['E'] = 4
dur_solo_C = int(proyecto.duration(d_solo_C))
dur_solo_E = int(proyecto.duration(d_solo_E))

# %%
#| tbl-cap: "Calendario y holguras del plan replanificado"
#| label: tbl-calendarioReplan
display(calendario_1)

# %%
#| fig-cap: "Gantt del plan replanificado"
#| label: fig-ganttReplan
_g, _dibujo = proyecto.gantt(datos_replan, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
#| tbl-cap: "Duración de cada ruta con el plan replanificado"
#| label: tbl-rutasReplan
R = proyecto.path_matrix(dummies=False)
detalle_rutas(R, datos_replan['duration'])

# %%
holgura_E = int(calendario_0.loc['E', 'H_total'])
Markdown(f'''- Solo con el retraso de C: el proyecto pasa de {duracion_0} a **{dur_solo_C} semanas** (+{dur_solo_C - duracion_0}): C es crítica y cada semana suya va directa al final.
- Solo con el adelanto de E: el proyecto sigue en **{dur_solo_E} semanas** (+0): E no era crítica (tenía {holgura_E} semana{'s' if holgura_E != 1 else ''} de holgura total) y su adelanto solo agranda esa holgura.
- Con los dos mensajes a la vez: **{duracion_1} semanas**. Los efectos no se suman aritméticamente ({dur_solo_C - duracion_0} + 0 = {duracion_1 - duracion_0}): cada cambio hay que propagarlo por la red, y el adelanto de una actividad con holgura no compensa el retraso de una crítica.

**Respuesta:** sin hacer nada el proyecto termina en la semana **{duracion_1}**, es decir, **{duracion_1 - plazo} semanas tarde**. El retraso lo aporta íntegramente C; el adelanto de E no recupera nada, porque las semanas solo se ganan y se pierden en el camino crítico ({criticas_txt(proyecto, datos_replan['duration'])}).''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %% [markdown]
# La duración del proyecto se aproxima con la normal del camino crítico: media la suma de duraciones y varianza la suma de varianzas de sus actividades (A y B, ya ejecutadas, aportan varianza cero).

# %%
#| tbl-cap: "Media y varianza por ruta (plan replanificado, A y B sin varianza)"
#| label: tbl-varianzasReplan
tabla_rutas = detalle_rutas(R, datos_replan['duration'], 'duración')
tabla_rutas['varianza = suma'] = detalle_rutas(R, (datos_replan['sd'] ** 2).round(3), 'varianza', 2)['varianza = suma']
display(tabla_rutas)

T1, sigma1, prob1, retraso1 = resumen_prob(proyecto, datos_replan['duration'], datos_replan['sd'], plazo)

# %%
#| fig-cap: "Distribución de la duración del proyecto y probabilidad de cumplir la semana 20"
#| label: fig-normalReplan
display_normal_tikz(T1, sigma1, hasta=plazo)

# %%
Markdown(f'''Con T ~ N({T1:g}; {sigma1:.3f}): z = ({plazo} − {T1:g}) / {sigma1:.3f} = {(plazo - T1)/sigma1:.3f}, y P(T ≤ {plazo}) = Φ({(plazo - T1)/sigma1:.3f}) = **{pct(prob1)}**.

El retraso esperado no es «{T1:g} − {plazo} = {T1 - plazo:g}» sin más, porque el retraso es máx(0, T − {plazo}) y la parte favorable de la distribución también cuenta: {explica_retraso_esperado(T1, sigma1, plazo)}

**Respuesta:** la probabilidad de entregar a tiempo sin actuar es de un **{prob1 * 100:.1f} %**, el retraso esperado es de **{retraso1:.2f} semanas** y la penalización esperada, de {retraso1:.2f} × {penalizacion} = **{retraso1 * penalizacion:.1f} k€**.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| tbl-cap: "Ackoff-Sasieni sobre el plan replanificado (recuperar 2 semanas)"
#| label: tbl-ackoff
semanas_pedidas = 2
tabla_ack, pasos_ack, duraciones_ack, margen_ack = proyecto.ackoff(
    durations=datos_replan['duration'], min_durations=datos_replan['tope'],
    costs=datos_replan['CUR'], reduction=semanas_pedidas, report=False)
proyecto.display_ackoff_pasos_tikz(
    durations=datos_replan['duration'], min_durations=datos_replan['tope'],
    costs=datos_replan['CUR'], reduction=semanas_pedidas)

# %%
#| tbl-cap: "Opciones consideradas en cada paso"
#| label: tbl-ackoffOpciones
detalle_ackoff(proyecto, datos_replan['duration'], datos_replan['tope'], datos_replan['CUR'], pasos_ack)

# %%
acts_ack = [a for _, paso in sorted(pasos_ack.items()) for a in paso]
costes_marginales = [float(datos_replan.loc[paso, 'CUR'].sum()) for _, paso in sorted(pasos_ack.items())]
Markdown(f'''En ambos pasos la única ruta crítica es {criticas_txt(proyecto, datos_replan['duration'])} y la actividad más barata de acortar en ella es **C** (CUR {datos_replan.loc['C', 'CUR']:g} k€/semana, frente a F con {datos_replan.loc['F', 'CUR']:g} e I con {datos_replan.loc['I', 'CUR']:g}); C puede bajar de 9 a su nuevo tope de 7.

**Respuesta:** recuperar 1 semana cuesta **{costes_marginales[0]:g} k€** y recuperar 2 cuesta **{sum(costes_marginales):g} k€** (acortando C dos veces). Determinísticamente, cada semana recuperada cuesta {costes_marginales[0]:g} k€ y evita {penalizacion} k€ de penalización, de modo que el análisis determinista diría: **comprimir las 2 semanas** y entregar justo en la semana {plazo} (beneficio aparente: 2 × ({penalizacion} − {costes_marginales[0]:g}) = {2 * (penalizacion - costes_marginales[0]):g} k€).''')

# %% [markdown]
# ## Apartado 5

# %%
display(Markdown(pregunta_5))

# %% [markdown]
# Con incertidumbre, comprimir hasta la media {plazo} no garantiza nada: la mitad de las veces se entrega tarde. La cuenta correcta compara, para cada número de semanas comprimidas, el coste cierto de comprimir con la **penalización esperada** = E[máx(0, T − plazo)] × penalización por semana.

# %%
#| tbl-cap: "Coste total esperado de cada alternativa de compresión"
#| label: tbl-decision
filas = []
d_k = datos_replan['duration'].astype(float).copy()
coste_acum = 0.0
detalle_lineas = []
for k in range(semanas_pedidas + 1):
    if k > 0:
        paso = sorted(pasos_ack.items())[k - 1][1]
        for x in paso:
            d_k[x] -= 1
        coste_acum += float(datos_replan.loc[paso, 'CUR'].sum())
    T_k, s_k, p_k, r_k = resumen_prob(proyecto, d_k, datos_replan['sd'], plazo)
    filas.append({'semanas comprimidas': k, 'duración media': T_k, 'σ': round(s_k, 3),
                  'P(T ≤ 20)': round(p_k, 3), 'retraso esperado (sem)': round(r_k, 2),
                  'coste compresión (k€)': coste_acum, 'penalización esperada (k€)': round(r_k * penalizacion, 2),
                  'coste total esperado (k€)': round(coste_acum + r_k * penalizacion, 2)})
    detalle_lineas.append(f'- {k} semana{"s" if k != 1 else ""}: ' + explica_retraso_esperado(T_k, s_k, plazo) +
                          f'; coste total = {coste_acum:g} + {r_k:.2f} × {penalizacion} = {coste_acum + r_k * penalizacion:.2f} k€.')
decision = pd.DataFrame(filas).set_index('semanas comprimidas')
display(decision)

# %%
mejor_k = int(decision['coste total esperado (k€)'].idxmin())
Markdown('Cómo sale cada penalización esperada:\n\n' + '\n'.join(detalle_lineas) + f'''

**Respuesta:** por el criterio del coste total esperado la mejor alternativa es comprimir **{plural(mejor_k, 'semana')}** ({decision.loc[mejor_k, 'coste total esperado (k€)']:.2f} k€ de coste total esperado, frente a {decision.loc[0, 'coste total esperado (k€)']:.2f} sin comprimir y {decision.loc[semanas_pedidas, 'coste total esperado (k€)']:.2f} comprimiendo {semanas_pedidas}). **No coincide** con la respuesta determinista del apartado 4: la segunda semana de compresión cuesta lo mismo ({costes_marginales[-1]:g} k€) pero ya no evita {penalizacion} k€ de penalización, sino solo la diferencia entre dos penalizaciones esperadas ({decision.loc[1, 'penalización esperada (k€)']:.2f} − {decision.loc[2, 'penalización esperada (k€)']:.2f} = {decision.loc[1, 'penalización esperada (k€)'] - decision.loc[2, 'penalización esperada (k€)']:.2f} k€), porque aun entregando en media en la semana {plazo} la mitad de los escenarios siguen siendo tardíos. La incertidumbre convierte la penalización en una función suave de la compresión y el óptimo se queda antes de donde lo pone el análisis determinista.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Si una actividad con holgura total positiva termina antes de lo previsto, la duración del proyecto…', ['no cambia', 'se reduce en el adelanto', 'se reduce en el adelanto menos la holgura', 'aumenta'],
     'Los adelantos y retrasos solo llegan al final del proyecto a través del camino crítico.'),
    ('El retraso esperado de un proyecto con T ~ N(μ, σ) y plazo L es…', ['σ·(f(z) − z·Φ(−z)) con z = (L − μ)/σ', 'μ − L', 'máx(0, μ − L)', '(1 − Φ(z))·(μ − L)'],
     'Es la esperanza de máx(0, T − L): una integral de la cola, no la diferencia de medias.'),
    ('Comprimir el plan hasta que la duración media iguale el plazo contractual implica…', ['entregar tarde aproximadamente la mitad de las veces', 'cumplir el plazo con seguridad', 'una probabilidad de cumplir de en torno al 84 %', 'que la penalización esperada sea cero'],
     'Con la media en el plazo, P(T ≤ L) ≈ 0,5: la media no es una garantía.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_01.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 01 — hospital que no puede parar'))
muestra_test(preguntas_test)
