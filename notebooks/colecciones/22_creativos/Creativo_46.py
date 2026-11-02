# ---
# title: Creativo 46
# subtitle: "el proyecto que se quedó sin gasolina: runway, el hito que libera caja y la programación tardía como financiación"
# coleccion: 22_creativos
# variante: runway-caja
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
# Una empresa de base tecnológica desarrolla su **primer equipo de diagnóstico**. Dispone de **205 k€** de caja; el inversor liberará **otros 150 k€ al validarse el prototipo** (fin de la actividad D, verificada por tercero), y la entrega contractual del conjunto es la **semana 20** (el plan tiene margen sobre ella). El plan y el gasto de cada actividad (k€, repartido uniformemente durante su ejecución):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                                   , predecessor, duration, coste
    ('A'     , 'Diseño del equipo'                          , '---'      , 4       , 28 ),
    ('B'     , 'Compra de componentes de industrialización' , 'A'        , 3       , 60 ),
    ('C'     , 'Software embebido y electrónica'            , 'A'        , 6       , 36 ),
    ('D'     , 'Prototipo y validación (HITO de cobro)'     , 'C'        , 2       , 24 ),
    ('E'     , 'Certificación'                              , 'D'        , 4       , 36 ),
    ('F'     , 'Industrialización'                          , 'D,B'      , 5       , 70 ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'coste']).set_index('activity')
datos_enunciado

# %% [markdown]
# Además del gasto por actividad, la empresa quema **4 k€/semana** de gastos fijos desde la semana 1 hasta la entrega. Y un detalle que importa: si el software (C) se alarga, su equipo sigue cobrando — **cada semana extra de C añade 6 k€ a su coste**.

# %%
pregunta_1 = "1. Con el calendario de inicios más tempranos: calcule la red, el fin del hito D y la curva de caja (saldo semanal, con la inyección al terminar D). ¿Cuál es el saldo mínimo y cuándo?  "
pregunta_2 = "2. Estrés: recalcule la curva si el software (C) dura 7, 8 y 9 semanas. ¿Cuántas semanas de retraso del hito aguanta la caja?  "
pregunta_3 = "3. Palanca gratuita: B (los 60 k€ de componentes) solo la necesita F; reprográmela para después del hito (sin incumplir la semana 20) y recalcule curva y resistencia al estrés. ¿Cuánta financiación «fabrica» ese movimiento?  "
pregunta_4 = "4. La programación tardía mejora la caja pero consume holgura. Enuncie el dilema temprano/tardío en términos de qué colchón protege cada uno y proponga la programación mixta para este proyecto, con su justificación.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
caja_inicial, inyeccion, fijos, entrega = 205.0, 150.0, 4.0, 20
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion = int(proyecto.duration(datos_proyecto['duration']))

def curva_caja(inicios, duraciones, costes):
    '''Saldo semanal hasta la entrega: caja − gasto de actividades − fijos + inyección al acabar D.'''
    fin_D = int(inicios['D'] + duraciones['D'])
    gasto = pd.Series(fijos, index=range(1, entrega + 1))
    for a in duraciones.index:
        semanas = [s for s in range(int(inicios[a]) + 1, int(inicios[a] + duraciones[a]) + 1) if s <= entrega]
        gasto[semanas] += costes[a] / duraciones[a]
    saldo, s = caja_inicial, []
    for sem in gasto.index:
        saldo -= gasto[sem]
        if sem == fin_D:
            saldo += inyeccion
        s.append(round(saldo, 1))
    return pd.Series(s, index=gasto.index), fin_D

def escenario(d_C=6, B_tardia=False):
    d = datos_proyecto['duration'].copy(); d['C'] = d_C
    costes = datos_proyecto['coste'].astype(float).copy()
    costes['C'] += 6.0 * (d_C - 6)                      # el equipo de C sigue cobrando si se alarga
    cal = proyecto.calendar(d)
    inicios = {a: int(cal.loc[a, 'inicio_mas_temprano']) for a in d.index}
    if B_tardia:
        inicios['F'] = entrega - 5                      # F apurando la entrega de la semana 20
        inicios['B'] = inicios['F'] - int(d['B'])       # B pegada a F, tras el hito
        inicios['E'] = inicios['D'] + int(d['D'])
    serie, fin_D = curva_caja(inicios, d.astype(int), costes)
    return serie, fin_D

def valle(serie, fin_D):
    '''Saldo mínimo antes de cobrar el hito (el valle que hay que poder financiar).'''
    return float(serie[serie.index < fin_D].min())

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Gantt del plan a inicios más tempranos (gasto semanal por actividad)"
#| label: fig-gantt
datos_g = datos_proyecto.copy()
datos_g['gasto_sem'] = (datos_g['coste'] / datos_g['duration']).round(1)
_g, _dibujo = proyecto.gantt(datos_g, 'duration', 'gasto_sem', total='ambas', acumulado=True, tikz=True, params=dict(period_width=1.1, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
saldo_0, fin_D_0 = escenario()
#| fig-cap: "Curva de caja del plan a inicios más tempranos"
#| label: fig-caja0
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(saldo_0.index, saldo_0.values, 'o-')
ax.axhline(0, color='red', linewidth=0.8)
ax.set_xlabel('semana'); ax.set_ylabel('saldo (k€)'); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
valle_0 = valle(saldo_0, fin_D_0)
Markdown(f'''**Respuesta:** la red dura {duracion} semanas (entrega contractual: {entrega}; margen de {entrega - duracion}); el hito D se valida en la semana **{fin_D_0}** y hasta entonces no entra un euro. El fondo del valle previo al cobro es de **{valle_0:.1f} k€** — se sobrevive, pero con un colchón que da vértigo. La curva es la típica del proyecto financiado por hitos: cae, cae, y un escalón la rescata; todo el drama es si el suelo llega antes que el escalón.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "Estrés del hito: la caja según el retraso de C (plan a inicios tempranos)"
#| label: tbl-estres
filas = []
for d_C in [6, 7, 8, 9]:
    s, fd = escenario(d_C)
    quiebra = s.index[s < 0].min() if (s < 0).any() else None
    filas.append({'C dura': d_C, 'retraso del hito (sem)': d_C - 6, 'valle antes del cobro (k€)': valle(s, fd),
                  'semana sin caja': int(quiebra) if quiebra else '—'})
estres = pd.DataFrame(filas).set_index('C dura')
display(estres)

# %%
sobreviven = estres[(estres['semana sin caja'] == '—') & (estres['valle antes del cobro (k€)'] >= 0)]['retraso del hito (sem)']
aguanta = int(sobreviven.max()) if len(sobreviven) else -1
Markdown(f'''**Respuesta:** la caja aguanta **{plural(max(aguanta, 0), 'semana')} de retraso del hito**; a partir de ahí la empresa se queda sin dinero **antes** de poder cobrar la validación (véase la columna «semana sin caja»). El dato para el consejo no es «¿cuánto puede retrasarse el proyecto?» (contractualmente, {entrega - duracion} semanas) sino «¿cuánto puede retrasarse **el hito que cobra**?»: la respuesta es otra, es menor, y es de tesorería — el proyecto moriría de iliquidez mucho antes que de incumplimiento.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
saldo_LS, fin_D_LS = escenario(B_tardia=True)
#| fig-cap: "Las dos programaciones: B temprana frente a B tras el hito"
#| label: fig-cajaLS
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(saldo_0.index, saldo_0.values, 'o-', label='B temprana (semanas 5–7)')
ax.plot(saldo_LS.index, saldo_LS.values, 's-', label='B tardía (tras el hito)')
ax.axhline(0, color='red', linewidth=0.8)
ax.set_xlabel('semana'); ax.set_ylabel('saldo (k€)'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
#| tbl-cap: "Estrés con B tardía"
#| label: tbl-estresLS
filas = []
for d_C in [6, 7, 8, 9]:
    s, fd = escenario(d_C, B_tardia=True)
    quiebra = s.index[s < 0].min() if (s < 0).any() else None
    filas.append({'retraso del hito (sem)': d_C - 6, 'valle antes del cobro (k€)': valle(s, fd),
                  'semana sin caja': int(quiebra) if quiebra else '—'})
estres_LS = pd.DataFrame(filas).set_index('retraso del hito (sem)')
display(estres_LS)

# %%
sobreviven_LS = estres_LS[(estres_LS['semana sin caja'] == '—') & (estres_LS['valle antes del cobro (k€)'] >= 0)].index
aguanta_LS = int(sobreviven_LS.max()) if len(sobreviven_LS) else -1
valle_LS = valle(saldo_LS, fin_D_LS)
Markdown(f'''**Respuesta:** con los 60 k€ de B pospuestos a después del cobro, el valle previo al hito mejora de {valle_0:.1f} a **{valle_LS:.1f} k€** y la caja aguanta **{plural(max(aguanta_LS, 0), 'semana')}** de retraso del hito (antes, {max(aguanta, 0)}). El movimiento «fabrica» {valle_LS - valle_0:.0f} k€ de colchón en el valle, sin tocar la entrega de la semana {entrega}: es **financiación gratuita** — ningún banco presta tan barato como el propio calendario. (A cambio, B y F quedan pegadas a la entrega: su holgura se ha gastado en liquidez.)''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta — el dilema:** los dos extremos protegen colchones distintos. **Temprano** maximiza el colchón de **plazo** (todas las holguras por delante: cualquier contratiempo se absorbe) pero adelanta los desembolsos y estrecha la caja. **Tardío** maximiza el colchón de **caja**, pero deja las actividades sin holgura: un retraso del proveedor de B pegaría entonces directamente en la entrega. Programar es decidir **qué riesgo se queda sin colchón**: el de ejecución o el de liquidez.
#
# **La mixta para este proyecto:** (1) la cadena del hito (A–C–D) **temprana y vigilada** — es la que cobra, y el estrés del apartado 2 enseñó cuánto cuesta cada semana suya; (2) **B tardía pero no al límite**: pedirla para que llegue una o dos semanas antes de que F la necesite (colchón de proveedor), que sigue siendo después del cobro; (3) E temprana tras el hito (su caja ya está cobrada y conserva su holgura para los imprevistos de certificación). Y la decisión, **documentada en el plan**: quien vea el Gantt debe saber que B va tarde *a propósito* — una actividad retrasada por diseño y una retrasada por descuido se ven igual en el papel y son gestiones opuestas.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('En un proyecto financiado por hitos, la pregunta de supervivencia es…', ['si el suelo de la curva de caja llega antes que el hito que cobra', 'si el VAN es positivo', 'si se cumple el plazo contractual', 'si el margen cubre los fijos'],
     'Se muere de iliquidez antes que de incumplimiento.'),
    ('Reprogramar hacia tarde un desembolso grande con holgura más allá del hito de cobro…', ['fabrica colchón de caja sin mover fechas comprometidas, a cambio de holgura de ejecución', 'retrasa la entrega', 'reduce el coste total del proyecto', 'aumenta el riesgo del hito'],
     'El calendario presta más barato que cualquier banco; cobra en holguras.'),
    ('Programar temprano frente a tardío es elegir…', ['qué riesgo se queda sin colchón: el de ejecución o el de liquidez', 'entre coste y plazo', 'entre el cliente y el inversor', 'la duración del proyecto'],
     'Cada extremo protege un colchón y desnuda el otro; la mixta se decide desembolso a desembolso.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_46.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 46 — el proyecto que se quedó sin gasolina'))
muestra_test(preguntas_test)
