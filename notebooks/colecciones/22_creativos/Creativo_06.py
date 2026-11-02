# ---
# title: Creativo 06
# subtitle: "firmar o no firmar: penalización 5 e incentivo 2 k€/semana; comprimir D cambia el camino crítico"
# coleccion: 22_creativos
# variante: pert-prob-contrato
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
                   tanto_por_uno, ordena_rutas, muestra_test, display_normal_tikz, display_beta_pert_tikz,
                   plural, lista_y, ordena_ruta, limpia_tabla, gantt_tramos_tikz)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
def detalle_estimaciones(datos, a='a', m='m', b='b'):
    """Media y varianza PERT de cada actividad con los números sustituidos."""
    filas = {}
    for act, fila in datos.iterrows():
        A, M, B = float(fila[a]), float(fila[m]), float(fila[b])
        filas[act] = {'D = (a + 4m + b)/6': f'({A:g} + 4·{M:g} + {B:g})/6 = {(A + 4 * M + B) / 6:.2f}',
                      'σ² = ((b − a)/6)²': f'(({B:g} − {A:g})/6)² = {((B - A) / 6) ** 2:.3f}'}
    return pd.DataFrame(filas).T


def detalle_rutas(R, valores, nombre='duración', decimales=2):
    """Suma término a término de un valor (duraciones, varianzas…) a lo largo de cada ruta."""
    filas = {}
    for r in R.index:
        acts = list(R.columns[R.loc[r] == 1])
        total = float(sum(valores[a] for a in acts))
        filas[r] = {'actividades': ' - '.join(acts),
                    f'{nombre} = suma': ' + '.join(f'{a}({valores[a]:.{decimales}f})' for a in acts) + f' = {total:.{decimales}f}',
                    nombre: total}
    return pd.DataFrame(filas).T


def resumen_prob(p, d, var, plazo):
    '''Media y σ del camino crítico (la mayor varianza si hay varios), P(T ≤ plazo), E[retraso] y E[adelanto].'''
    R = p.path_matrix(dummies=False)
    L = R @ d.reindex(R.columns)
    V = R @ var.reindex(R.columns).fillna(0)
    T = float(L.max()); sigma = float(np.sqrt(V[L == T].max()))
    z = (plazo - T) / sigma
    retraso_esp = (T - plazo) * norm.cdf(-z) + sigma * norm.pdf(z)     # E[máx(0, X − plazo)]
    adelanto_esp = (plazo - T) * norm.cdf(z) + sigma * norm.pdf(z)     # E[máx(0, plazo − X)]
    return T, sigma, float(norm.cdf(z)), float(retraso_esp), float(adelanto_esp)


def criticas_txt(proyecto, duraciones):
    cal = proyecto.calendar(duraciones)
    return ' / '.join('–'.join(ordena_ruta(list(r), cal)) for r in proyecto.critical_path(duraciones).values())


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
# Su empresa está a punto de **firmar un contrato** para construir una estación de bombeo. El cliente propone estas condiciones de plazo: entrega en la **semana 18**, con una **penalización de 5 k€ por semana de retraso** y un **incentivo de 2 k€ por semana de adelanto**. Antes de firmar, usted quiere saber qué esperar del contrato y si conviene **comprimir preventivamente** el plan.
#
# Las actividades, con sus estimaciones optimista (a), más probable (m) y pesimista (b) en semanas, y las condiciones de aceleración (tope y coste por semana, CUR, en k€) son:

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                       , predecessor, a, m, b, tope, CUR
    ('A'     , 'Replanteo y accesos'            , '---'      , 2, 3, 4, 3   , np.inf),
    ('B'     , 'Obra civil del edificio'        , 'A'        , 3, 5, 7, 4   , 2.5   ),
    ('C'     , 'Depósito y colectores'          , 'A'        , 4, 6, 8, 5   , 3     ),
    ('D'     , 'Equipos de bombeo (suministro)' , 'B'        , 5, 6, 9, 4   , 1.5   ),
    ('E'     , 'Montaje electromecánico'        , 'C'        , 3, 4, 5, 3   , 4     ),
    ('F'     , 'Pruebas y puesta en marcha'     , 'D,E'      , 2, 3, 4, 2   , 5     ),
], columns=['activity', 'descripcion', 'predecessor', 'a', 'm', 'b', 'tope', 'CUR']).set_index('activity')
datos_enunciado.replace(np.inf, '—')

# %% [markdown]
# ## Criterio de referencia
#
# La decisión de firmar y la de comprimir se toman por **valor esperado**: beneficio esperado del contrato = incentivo esperado − penalización esperada − coste de las compresiones. Con T ~ N(μ, σ) y plazo L:
# penalización esperada = pen · E[máx(0, T − L)] y prima esperada = prima · E[máx(0, L − T)], con
# E[máx(0, T − L)] = (μ − L)·Φ(−z) + σ·f(z) y E[máx(0, L − T)] = (L − μ)·Φ(z) + σ·f(z), donde z = (L − μ)/σ.

# %%
pregunta_1 = "1. Calcule la duración media y la varianza de cada actividad por el método de los tres valores. Dibuje la distribución de la actividad D.  "
pregunta_2 = "2. Construya la red y calcule el camino crítico, su media y su desviación típica. ¿Qué probabilidad hay de entregar en la semana 18?  "
pregunta_3 = "3. Si se firma sin tocar el plan: ¿cuál es la penalización esperada, el incentivo esperado y el resultado neto esperado del contrato en plazos?  "
pregunta_4 = "4. Estudie la compresión preventiva de 1 y de 2 semanas de la media (empiece por la actividad crítica más barata y vigile el camino crítico en cada paso). Para cada alternativa calcule el resultado neto esperado (incentivos − penalizaciones − coste de comprimir). ¿Dónde está el óptimo y por qué deja de compensar seguir comprimiendo?  "
pregunta_5 = "5. ¿Firmaría? ¿Con qué plan? Resuma la recomendación en dos frases con sus números.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
plazo, pen, prima = 18, 5, 2
datos_proyecto = datos_enunciado.copy()
datos_proyecto['duration'] = (datos_proyecto['a'] + 4 * datos_proyecto['m'] + datos_proyecto['b']) / 6
datos_proyecto['varianza'] = ((datos_proyecto['b'] - datos_proyecto['a']) / 6) ** 2
prelaciones = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor')
proyecto = prelaciones.create_project()
R = proyecto.path_matrix(dummies=False)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Media y varianza de cada actividad (tres valores)"
#| label: tbl-estimaciones
detalle_estimaciones(datos_enunciado)

# %%
#| fig-cap: "Distribución beta-PERT de la actividad D (a = 5, m = 6, b = 9)"
#| label: fig-betaD
display_beta_pert_tikz(float(datos_enunciado.loc['D', 'a']), float(datos_enunciado.loc['D', 'm']), float(datos_enunciado.loc['D', 'b']), actividad='D')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| fig-cap: "Grafo PERT con el camino crítico (duraciones medias)"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Duración media y varianza de cada ruta"
#| label: tbl-rutas
tabla_rutas = detalle_rutas(R, datos_proyecto['duration'], 'duración media')
tabla_rutas['varianza = suma'] = detalle_rutas(R, datos_proyecto['varianza'], 'varianza', 3)['varianza = suma']
display(tabla_rutas)

T0, s0, p0, r0, a0 = resumen_prob(proyecto, datos_proyecto['duration'], datos_proyecto['varianza'], plazo)

# %%
#| fig-cap: "Distribución de la duración del proyecto y probabilidad de cumplir la semana 18"
#| label: fig-normal
display_normal_tikz(T0, s0, hasta=plazo)

# %%
Markdown(f'''**Respuesta:** el camino crítico es **{criticas_txt(proyecto, datos_proyecto['duration'])}**, con media {T0:.2f} y desviación típica {s0:.3f} semanas. z = ({plazo} − {T0:.2f})/{s0:.3f} = {(plazo - T0)/s0:.3f} y P(T ≤ {plazo}) = **{pct(p0)}**. Obsérvese que la otra ruta no va muy por detrás ({float(tabla_rutas['duración media'].min()):.2f} semanas de media): conviene no perderla de vista.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
z0 = (plazo - T0) / s0
neto_0 = prima * a0 - pen * r0
Markdown(f'''Con z = {z0:.3f}:

- E[retraso] = (μ − L)·Φ(−z) + σ·f(z) = ({T0:.2f} − {plazo})·{norm.cdf(-z0):.4f} + {s0:.3f}·{norm.pdf(z0):.4f} = **{r0:.3f} semanas** → penalización esperada = {pen} × {r0:.3f} = **{pen * r0:.2f} k€**.
- E[adelanto] = (L − μ)·Φ(z) + σ·f(z) = ({plazo} − {T0:.2f})·{norm.cdf(z0):.4f} + {s0:.3f}·{norm.pdf(z0):.4f} = **{a0:.3f} semanas** → incentivo esperado = {prima} × {a0:.3f} = **{prima * a0:.2f} k€**.

**Respuesta:** firmando tal cual, el resultado neto esperado en plazos es {prima * a0:.2f} − {pen * r0:.2f} = **{neto_0:+.2f} k€**. Nótese la asimetría del contrato: cada semana de retraso cuesta {pen} y cada semana de adelanto solo ingresa {prima}, así que la incertidumbre —aunque la media vaya holgada— trabaja en contra.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# Compresión preventiva paso a paso. En cada paso se acorta una semana la actividad **del camino crítico** con menor CUR que aún tenga margen, y se vuelve a mirar el camino crítico, porque comprimir una ruta puede hacer crítica a la otra:

# %%
#| tbl-cap: "Compresión preventiva: decisión con incertidumbre"
#| label: tbl-decision
d_k = datos_proyecto['duration'].copy()
filas, detalle = [], []
coste_acum = 0.0
for k in range(3):
    if k > 0:
        L_rutas = R @ d_k[R.columns]
        criticas = [set(R.columns[R.loc[r] == 1]) for r in L_rutas.index if np.isclose(L_rutas[r], L_rutas.max())]
        candidatas = set.intersection(*criticas) & {x for x in d_k.index
                                                    if d_k[x] > datos_proyecto.loc[x, 'tope'] and np.isfinite(datos_proyecto.loc[x, 'CUR'])}
        elegida = min(candidatas, key=lambda x: datos_proyecto.loc[x, 'CUR'])
        d_k[elegida] -= 1
        coste_acum += float(datos_proyecto.loc[elegida, 'CUR'])
        detalle.append(f'- Paso {k}: ruta(s) crítica(s) {criticas_txt(proyecto, d_k)}; se acorta **{elegida}** (CUR {datos_proyecto.loc[elegida, "CUR"]:g} k€).')
    T_k, s_k, p_k, r_k, a_k = resumen_prob(proyecto, d_k, datos_proyecto['varianza'], plazo)
    filas.append({'semanas comprimidas': k, 'μ': round(T_k, 2), 'σ': round(s_k, 3),
                  'P(T ≤ 18)': round(p_k, 3),
                  'penalización esperada (k€)': round(pen * r_k, 2), 'incentivo esperado (k€)': round(prima * a_k, 2),
                  'coste compresión (k€)': coste_acum,
                  'neto esperado (k€)': round(prima * a_k - pen * r_k - coste_acum, 2)})
decision = pd.DataFrame(filas).set_index('semanas comprimidas')
display(decision)

# %%
mejor_k = int(decision['neto esperado (k€)'].idxmax())
d_1 = datos_proyecto['duration'].copy(); d_1['D'] -= 1
Markdown('\n'.join(detalle) + f'''

Al comprimir D por segunda vez la media del proyecto apenas baja ({decision.loc[1, 'μ']:.2f} → {decision.loc[2, 'μ']:.2f}): la ruta A–C–E–F, que estaba a {decision.loc[0, 'μ'] - float((R @ datos_proyecto['duration'][R.columns]).min()):.2f} semanas, pasa a mandar y **el camino crítico cambia**. Pagar el CUR de D para ganar casi nada es el final natural de toda compresión: el óptimo llega cuando el coste marginal supera el beneficio marginal (aquí, cuando las rutas se igualan y una semana pagada ya no es una semana ganada).

**Respuesta:** el óptimo es comprimir **{plural(mejor_k, 'semana')}** (neto esperado {decision.loc[mejor_k, 'neto esperado (k€)']:+.2f} k€, frente a {decision.loc[0, 'neto esperado (k€)']:+.2f} sin comprimir y {decision.loc[2, 'neto esperado (k€)']:+.2f} con dos).''')

# %% [markdown]
# ## Apartado 5

# %%
display(Markdown(pregunta_5))

# %%
Markdown(f'''**Respuesta:** sí, conviene firmar: incluso sin tocar el plan el contrato tiene valor esperado en plazos de {decision.loc[0, 'neto esperado (k€)']:+.2f} k€, y con la compresión preventiva de {plural(mejor_k, 'semana')} (acortando D) sube a **{decision.loc[mejor_k, 'neto esperado (k€)']:+.2f} k€**, con P(entregar a tiempo) = {pct(float(decision.loc[mejor_k, 'P(T ≤ 18)']))}. No conviene comprimir más: el cambio de camino crítico hace que la segunda semana pagada a D ya casi no mueva la fecha.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La penalización esperada de un contrato con plazo L y duración T ~ N(μ, σ) es proporcional a…', ['(μ − L)·Φ(−z) + σ·f(z), con z = (L − μ)/σ', 'máx(0, μ − L)', '(μ − L) siempre', 'σ·z'],
     'Es pen·E[máx(0, T − L)]: una esperanza de la cola, no una diferencia de medias.'),
    ('Al comprimir repetidamente la actividad más barata del camino crítico, hay que vigilar…', ['que otra ruta se vuelva crítica y la compresión deje de mover la fecha', 'que la varianza aumente', 'que el CUR disminuya', 'que la actividad se vuelva no crítica sin avisar'],
     'Cuando las rutas se igualan, pagar una semana en una sola ruta ya no gana una semana de proyecto.'),
    ('Un contrato con penalización de 5 e incentivo de 2 k€/semana, con la media justo en el plazo, tiene valor esperado en plazos…', ['negativo: la asimetría castiga la incertidumbre', 'cero, por simetría de la normal', 'positivo: media en plazo es buena señal', 'igual a σ·(5 − 2)'],
     'E[retraso] = E[adelanto] con μ = L, pero cada semana de retraso cuesta más de lo que ingresa una de adelanto.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_06.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 06 — firmar o no firmar'))
muestra_test(preguntas_test)
