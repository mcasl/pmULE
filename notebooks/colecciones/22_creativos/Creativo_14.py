# ---
# title: Creativo 14
# subtitle: "la curva S que mentía: el 60 % que libera el pago depende de la regla de medición"
# coleccion: 22_creativos
# variante: reglas-medicion-avance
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
                   pinta_tikz, plot_curvas_valor_ganado, tanto_por_uno, muestra_test,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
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
# Un contrato de **instalación de una planta fotovoltaica sobre cubierta** establece que, al final de la **semana 8**, el cliente libera un pago intermedio si el **avance del proyecto alcanza el 60 %**. El contrato, redactado con prisa, no dice *cómo* se mide el avance.
#
# La planificación (duraciones en semanas, presupuesto por actividad en k€) y el estado real al final de la semana 8 son:

# %%
#| tbl-cap: "Planificación y estado en la semana 8"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                        , predecessor, duration, BAC, fisico, AC , empezada
    ('A'     , 'Ingeniería y legalización previa', '---'      , 3       , 40 , 100   , 42 , 'sí'),
    ('B'     , 'Estructura soporte'              , 'A'        , 3       , 30 , 100   , 31 , 'sí'),
    ('C'     , 'Tendido de canalizaciones'       , 'A'        , 4       , 25 , 40    , 12 , 'sí'),
    ('D'     , 'Montaje de módulos'              , 'B'        , 5       , 80 , 30    , 30 , 'sí'),
    ('E'     , 'Inversores y cuadros'            , 'C'        , 4       , 60 , 5     , 6  , 'sí'),
    ('F'     , 'Monitorización y SCADA'          , 'C'        , 3       , 25 , 5     , 3  , 'sí'),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'BAC', 'fisico', 'AC', 'empezada']).set_index('activity')
datos_enunciado

# %% [markdown]
# (`fisico` es el porcentaje de unidades físicamente completadas de cada actividad, verificado a pie de obra; `AC`, el coste real incurrido.)
#
# El contratista presenta su certificación:
#
# > **De: Contratista**
# > Todas las actividades del proyecto están **en marcha**, como puede comprobar su técnico. Aplicando la regla 50/50 —el 50 % del valor al empezar, el otro 50 % al terminar—, el avance es del **63,5 %**, por encima del umbral: procede liberar el pago. Adjuntamos también el dato de esfuerzo: ya hemos incurrido en 124 k€ de los 260 presupuestados.

# %% [markdown]
# ## Criterio de referencia
#
# El avance de un proyecto es su **valor ganado sobre el presupuesto total (EV/BAC)**, donde el EV de cada actividad se mide con una **regla pactada de antemano y adecuada a la duración de la actividad**: 0/100 para actividades cortas, 50/50 o por hitos para intermedias, y **porcentaje físico verificable** para las largas. Dos principios: (1) la regla se fija **antes** de medir, no después; (2) el coste incurrido (AC) **nunca** es avance: medir el avance por lo gastado premia gastar.

# %%
pregunta_1 = "1. Calcule el avance del proyecto en la semana 8 con cuatro reglas: (a) 50/50 como propone el contratista; (b) 0/100; (c) porcentaje físico verificado; (d) el «avance por esfuerzo» AC/BAC que el contratista desliza al final. ¿Qué regla supera el umbral del 60 %?  "
pregunta_2 = "2. ¿Por qué la regla 50/50 da un número tan alto aquí? Señale qué decisión de obra del contratista infla ese número y cuantifíquela (¿cuántos puntos de avance aportan E y F bajo cada regla?).  "
pregunta_3 = "3. ¿Qué avance habría que certificar según el criterio de referencia y qué pasa con el pago? ¿Qué debería haber dicho el contrato para que esta disputa no existiera?  "
pregunta_4 = "4. Con el calendario planificado, ¿qué avance físico *debería* llevar el proyecto en la semana 8 (PV/BAC)? Compare con el real y diagnostique en una frase.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
umbral = 60
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
BAC = float(datos_proyecto['BAC'].sum())
semana_control = 8

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "EV de cada actividad bajo cada regla de medición (k€)"
#| label: tbl-reglas
ev = pd.DataFrame(index=datos_proyecto.index)
ev['50/50'] = [fila['BAC'] * (1.0 if fila['fisico'] == 100 else 0.5) for _, fila in datos_proyecto.iterrows()]
ev['0/100'] = [fila['BAC'] * (1.0 if fila['fisico'] == 100 else 0.0) for _, fila in datos_proyecto.iterrows()]
ev['físico'] = datos_proyecto['BAC'] * datos_proyecto['fisico'] / 100
ev.loc['total'] = ev.sum()
display(ev.round(1))

avance = pd.Series({
    '(a) 50/50': float(ev.loc['total', '50/50']) / BAC,
    '(b) 0/100': float(ev.loc['total', '0/100']) / BAC,
    '(c) físico': float(ev.loc['total', 'físico']) / BAC,
    '(d) esfuerzo AC/BAC': float(datos_proyecto['AC'].sum()) / BAC,
})

#| tbl-cap: "Avance del proyecto según la regla"
#| label: tbl-avances
tabla_avance = pd.DataFrame({'avance': (avance * 100).round(1), 'supera el 60 %': np.where(avance * 100 >= umbral, '✓', '✗')})
display(tabla_avance)

# %%
Markdown(f'''**Respuesta:** el mismo proyecto, en la misma semana, «avanza» un {avance.iloc[0] * 100:.1f} % (50/50), un {avance.iloc[1] * 100:.1f} % (0/100), un {avance.iloc[2] * 100:.1f} % (físico) o un {avance.iloc[3] * 100:.1f} % (esfuerzo). Solo {lista_y(list(tabla_avance.index[tabla_avance['supera el 60 %'] == '✓']))} supera{'' if (tabla_avance['supera el 60 %'] == '✓').sum() == 1 else 'n'} el umbral. El avance no es un hecho físico sino una **medida**: sin regla pactada, el número lo elige quien certifica.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
aporte = pd.DataFrame({
    '50/50 (puntos de avance)': (ev.loc[['E', 'F'], '50/50'] / BAC * 100).round(1),
    'físico (puntos de avance)': (ev.loc[['E', 'F'], 'físico'] / BAC * 100).round(1),
})
display(aporte)

# %%
infla = float((ev.loc[['E', 'F'], '50/50'].sum() - ev.loc[['E', 'F'], 'físico'].sum()) / BAC * 100)
Markdown(f'''La regla 50/50 regala el 50 % del valor **por el mero hecho de empezar**. Al contratista le bastó con presentarse una tarde a desembalar un inversor (E: físico 5 %) y conectar un router (F: físico 5 %) para que dos actividades que apenas existen aporten {float(aporte['50/50 (puntos de avance)'].sum()):.1f} puntos de avance en vez de {float(aporte['físico (puntos de avance)'].sum()):.1f}: **{infla:.1f} puntos de avance fabricados** arrancando actividades, no ejecutándolas. Es la jugada clásica contra el 50/50: abrir muchos frentes baratos justo antes del hito de pago.

**Respuesta:** E y F aportan {float(aporte['50/50 (puntos de avance)'].sum()):.1f} puntos con 50/50 y {float(aporte['físico (puntos de avance)'].sum()):.1f} con medición física: ahí viven los puntos que al contratista le faltan. (Y el «dato de esfuerzo» del final es el truco de reserva: AC/BAC = {avance.iloc[3] * 100:.1f} % mide lo *gastado*, no lo *hecho* — con sobrecostes, gastar rápido sube ese número.)''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
Markdown(f'''**Respuesta:** con el criterio de referencia, la regla adecuada aquí es el **porcentaje físico verificado** para las actividades largas (C, D, E) y 0/100 o 50/50 para las cortas; con los datos de obra el avance certificable es del **{avance.iloc[2] * 100:.1f} %** y el pago **no se libera**. El contrato debió decir: «el avance se medirá como EV/BAC; el EV de cada actividad se calculará con la regla indicada en su ficha (física para las de más de N semanas, 50/50 para las demás), reglas que no podrán cambiarse una vez iniciada la actividad». Una línea en el contrato vale lo que este pleito: la regla 50/50 no es mala —es barata de administrar—, lo malo es poder **elegir la regla después de conocer el resultado**.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
pv_i = {}
for a, fila in datos_proyecto.iterrows():
    es, dur = int(calendario.loc[a, 'inicio_mas_temprano']), int(fila['duration'])
    frac = min(max(semana_control - es, 0), dur) / dur
    pv_i[a] = fila['BAC'] * frac
PV = float(sum(pv_i.values()))
EV_fisico = float(ev.loc['total', 'físico'])

# %%
#| fig-cap: "Gantt del plan (coste planificado semanal por actividad)"
#| label: fig-gantt
datos_gantt = datos_proyecto.copy()
datos_gantt['pv_semanal'] = (datos_gantt['BAC'] / datos_gantt['duration']).round(1)
_g, _dibujo = proyecto.gantt(datos_gantt, 'duration', 'pv_semanal', total='ambas', acumulado=True, tikz=True, params=dict(period_width=1.1, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
Markdown(f'''**Respuesta:** el plan preveía a la semana 8 un valor planificado PV = {PV:.1f} k€, es decir, un avance del **{PV / BAC * 100:.1f} %**; el avance físico real es del {EV_fisico / BAC * 100:.1f} % (SPI físico = {EV_fisico / PV:.2f}). Diagnóstico en una frase: el proyecto no solo no llega al umbral de pago, sino que va por detrás del plan, y la certificación del contratista intentaba convertir un retraso en un cobro.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Medir el avance de un proyecto como AC/BAC (gastado sobre presupuestado)…', ['premia gastar: con sobrecostes el «avance» sube sin que avance la obra', 'es equivalente al valor ganado', 'es conservador: siempre da menos que el EV', 'es correcto si el CPI es 1'],
     'El avance se mide en valor producido (EV), nunca en coste consumido.'),
    ('La regla 50/50 es vulnerable a…', ['abrir muchas actividades baratas justo antes de un hito de pago', 'los proyectos con pocas actividades', 'las actividades críticas', 'los sobrecostes'],
     'Regala medio valor por empezar: multiplicar los frentes abiertos fabrica avance.'),
    ('La regla de medición del avance de cada actividad debe fijarse…', ['antes de medir, en el plan o el contrato, y no cambiarse tras conocer el resultado', 'al certificar, eligiendo la más representativa', 'por el contratista, que conoce la obra', 'siempre como porcentaje físico, sea cual sea la actividad'],
     'Cualquier regla razonable sirve; elegirla a posteriori es lo que la corrompe.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_14.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 14 — la curva S que mentía'))
muestra_test(preguntas_test)
