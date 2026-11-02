# ---
# title: Creativo 05
# subtitle: "la auditoría del proyecto fantasma: tres errores plantados (un SPI, una holgura y un EAC imposible)"
# coleccion: 22_creativos
# variante: auditoria-errores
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
def detalle_valor_ganado(datos_vg, calendario, semana):
    """PV, EV y AC actividad a actividad en el punto de control."""
    filas = {}
    for a, fila in datos_vg.iterrows():
        es, dur = int(calendario.loc[a, 'inicio_mas_temprano']), int(calendario.loc[a, 'duracion'])
        frac = min(max(semana - es, 0), dur) / dur
        filas[a] = {'BAC': float(fila['BAC']), 'planificado hasta la semana': f'{min(max(semana - es, 0), dur)} de {dur}',
                    'PV = BAC·fracción': f'{fila["BAC"]:.0f}·{frac:.2f} = {fila["BAC"] * frac:.1f}',
                    'realizado (%)': int(fila['performed']),
                    'EV = BAC·%': f'{fila["BAC"]:.0f}·{fila["performed"] / 100:.2f} = {fila["BAC"] * fila["performed"] / 100:.1f}',
                    'AC': float(fila['AC']), 'PV_i': fila['BAC'] * frac, 'EV_i': fila['BAC'] * fila['performed'] / 100}
    return pd.DataFrame(filas).T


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
# La dirección le encarga **auditar el informe mensual** de un proyecto de implantación de un sistema de gestión documental. Dispone de los datos de origen (planificación y punto de control) y del informe que presenta el jefe de proyecto. Se sabe que el informe contiene **exactamente tres errores**; su trabajo es encontrarlos, demostrarlos con los cálculos y corregirlos. Lo que no sea uno de los tres errores debe darse por bueno.
#
# **Datos de origen.** Planificación (duraciones en semanas, BAC en k€, reparto uniforme del coste):

# %%
#| tbl-cap: "Planificación (datos de origen)"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                        , predecessor, duration, BAC
    ('A'     , 'Análisis y diseño funcional'     , '---'      , 2       , 20 ),
    ('B'     , 'Instalación de la plataforma'    , 'A'        , 3       , 45 ),
    ('C'     , 'Migración de datos'              , 'A'        , 4       , 40 ),
    ('D'     , 'Desarrollo de integraciones'     , 'B'        , 5       , 80 ),
    ('E'     , 'Formación de usuarios'           , 'C'        , 3       , 30 ),
    ('F'     , 'Arranque y soporte inicial'      , 'D,E'      , 2       , 25 ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'BAC']).set_index('activity')
datos_enunciado

# %% [markdown]
# Punto de control al final de la **semana 7** (semanas trabajadas, coste real AC en k€, porcentaje realizado):

# %%
#| tbl-cap: "Punto de control (datos de origen, final de la semana 7)"
#| label: tbl-seguimiento
seguimiento = pd.DataFrame([
#  activity, actual_duration, AC, performed
    ('A'     , 2              , 22, 100      ),
    ('B'     , 3              , 50, 100      ),
    ('C'     , 4              , 36, 100      ),
    ('D'     , 2              , 30, 35       ),
    ('E'     , 1              , 12, 40       ),
    ('F'     , 0              , 0 , 0        ),
], columns=['activity', 'actual_duration', 'AC', 'performed']).set_index('activity')
seguimiento

# %% [markdown]
# **El informe del jefe de proyecto** dice, literalmente:
#
# > 1. *La red da una duración de 12 semanas, con camino crítico A–B–D–F.*
# > 2. *La actividad E dispone de una holgura total de 4 semanas (su cadena A–C–E dura 9 semanas y E puede terminar en la semana 13, antes de que F la necesite).*
# > 3. *En la semana 7: PV = 147 k€, EV = 145 k€ y AC = 150 k€.*
# > 4. *Índices: CPI = 0,97 y SPI = 1,08 — vamos ligeramente caros pero adelantados.*
# > 5. *El avance físico del proyecto es del 60 %.*
# > 6. *Previsión de coste final: EAC = 148 k€, por debajo de lo gastado gracias a las eficiencias pendientes.*

# %%
pregunta_1 = "1. Verifique las afirmaciones de red del informe (duración, camino crítico y holgura de E) reconstruyendo el calendario y las holguras. Si encuentra un error, demuéstrelo y explique qué cálculo equivocado pudo producirlo.  "
pregunta_2 = "2. Verifique las métricas de la semana 7 (PV, EV, AC, CPI, SPI y avance físico). Si encuentra un error, demuéstrelo y explique de dónde puede salir el número equivocado.  "
pregunta_3 = "3. Verifique la previsión EAC. ¿Puede ser correcta una previsión de 148 k€ con estos datos, sea cual sea la hipótesis? Formule la condición general que toda EAC debe cumplir.  "
pregunta_4 = "4. Redacte el informe corregido (tabla final con los valores auditados) y clasifique cada error: ¿de cálculo, de concepto o de incentivo?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
datos_proyecto = datos_enunciado.copy()
prelaciones = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor')
proyecto = prelaciones.create_project()
calendario = proyecto.calendar(datos_proyecto['duration'])
duracion = int(proyecto.duration(datos_proyecto['duration']))
semana_control = 7

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT con el camino crítico"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras (auditoría)"
#| label: tbl-calendario
display(calendario)

# %%
H_E = int(calendario.loc['E', 'H_total'])
H_C = int(calendario.loc['C', 'H_total'])
Markdown(f'''La duración ({duracion} semanas) y el camino crítico ({criticas_txt(proyecto, datos_proyecto['duration'])}) del informe son **correctos**.

La holgura de E, no: la holgura total de E es LS − ES = {int(calendario.loc['E', 'inicio_mas_tardio'])} − {int(calendario.loc['E', 'inicio_mas_temprano'])} = **{H_E} semana{'s' if H_E != 1 else ''}**, no 4. El razonamiento del informe («su cadena dura 9 y E podría terminar en la 13») calcula la holgura de E contra el final del proyecto como si E no tuviera sucesores intermedios que respetar: F no empieza en la semana 13 «cuando la necesite», sino que su inicio más tardío es la semana {int(calendario.loc['F', 'inicio_mas_tardio'])}; la holgura hay que propagarla **hacia atrás por la red**, no estimarla cadena a cadena. **Error nº 1 (de concepto): la holgura de E es {H_E}, no 4.**''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "PV, EV y AC actividad a actividad en la semana 7"
#| label: tbl-detalleVG
datos_valor_ganado = pd.concat([datos_proyecto, seguimiento], axis=1)
detalle_vg = detalle_valor_ganado(datos_valor_ganado, calendario, semana_control)
display(detalle_vg[['BAC', 'planificado hasta la semana', 'PV = BAC·fracción', 'realizado (%)', 'EV = BAC·%', 'AC']])

PV = float(detalle_vg['PV_i'].sum())
EV = float(detalle_vg['EV_i'].sum())
AC = float(datos_valor_ganado['AC'].sum())
BAC = float(datos_valor_ganado['BAC'].sum())
CPI, SPI = EV / AC, EV / PV
avance = EV / BAC

# %%
Markdown(f'''PV = **{PV:.0f} k€**, EV = **{EV:.0f} k€** y AC = **{AC:.0f} k€**: las tres cifras del informe son correctas. También lo son el CPI = {EV:.0f}/{AC:.0f} = **{CPI:.3f}** ≈ 0,97 y el avance físico EV/BAC = {EV:.0f}/{BAC:.0f} = **{pct(avance)}** ≈ 60 %.

El SPI, no: SPI = EV/PV = {EV:.0f}/{PV:.0f} = **{SPI:.3f}**, menor que 1. Con EV = {EV:.0f} **menor** que PV = {PV:.0f} es aritméticamente imposible un SPI de 1,08: el proyecto va ligeramente **retrasado**, no adelantado. Un 1,08 solo sale invirtiendo el cociente (PV/EV = {PV / EV:.3f} ≈ 1,01… no exactamente) o comparando EV con el PV de otra semana; sea cual sea el despiste, el informe afirma a la vez «EV &lt; PV» (sus propias cifras) y «SPI &gt; 1», que es contradictorio. **Error nº 2: SPI = {SPI:.2f}, no 1,08.**''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
EAC_min = AC + 0   # ETC no puede ser negativo
EAC_a = AC + (BAC - EV)
EAC_b = BAC / CPI
Markdown(f'''Toda previsión de coste final se construye como EAC = AC + ETC, donde el ETC es el coste **del trabajo que falta**. Como el trabajo que falta no puede costar dinero negativo (ETC ≥ 0), toda EAC debe cumplir:

$$EAC \\;\\ge\\; AC = {AC:.0f}\\ \\text{{k€}}$$

y el informe propone 148 &lt; {AC:.0f}. Para que el coste final fuera 148 k€, el {pct(1 - avance)} del trabajo que queda tendría que **devolver** {AC - 148:.0f} k€ a la caja del proyecto. Ninguna «eficiencia pendiente» hace eso: las eficiencias abaratan el trabajo futuro, no borran el coste ya incurrido (que es un hecho, no una previsión). Las previsiones razonables son EAC ∈ [{EAC_a:.0f}, {EAC_b:.0f}] k€ (resto a presupuesto o manteniendo el CPI). **Error nº 3 (el EAC imposible).**''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| tbl-cap: "Informe corregido: afirmación a afirmación"
#| label: tbl-auditoria
auditoria = pd.DataFrame([
    ('duración y camino crítico', f'{duracion} semanas, A–B–D–F', f'{duracion} semanas, {criticas_txt(proyecto, datos_proyecto["duration"])}', '✓ correcto'),
    ('holgura total de E', '4 semanas', f'{H_E} semana{"s" if H_E != 1 else ""}', '✗ error de concepto'),
    ('PV / EV / AC (semana 7)', '147 / 145 / 150', f'{PV:.0f} / {EV:.0f} / {AC:.0f}', '✓ correcto'),
    ('CPI', '0,97', f'{CPI:.3f}', '✓ correcto'),
    ('SPI', '1,08', f'{SPI:.3f}', '✗ error de cálculo (incompatible con EV < PV)'),
    ('avance físico', '60 %', pct(avance), '✓ correcto'),
    ('EAC', '148 k€', f'[{EAC_a:.0f}, {EAC_b:.0f}] k€ (y siempre ≥ AC = {AC:.0f})', '✗ error imposible (EAC < AC)'),
], columns=['afirmación', 'informe', 'auditoría', 'veredicto']).set_index('afirmación')
display(auditoria)

# %% [markdown]
# Clasificación de los tres errores:
#
# - **Holgura de E — error de concepto:** calcular holguras cadena a cadena en lugar de propagarlas por la red. Es el error del que no ha entendido el algoritmo; se corrige con formación.
# - **SPI = 1,08 — error de cálculo** (cociente invertido o dato de otra semana), pero con un matiz de **incentivo**: el error, casualmente, convierte un retraso en un adelanto. Un informe que se equivoca siempre a favor de quien lo firma merece una segunda auditoría.
# - **EAC = 148 — error de incentivo:** no hay hipótesis bajo la cual una EAC sea menor que lo ya gastado; es el número que hace falta para no reconocer el sobrecoste. La defensa objetiva del auditor es la desigualdad EAC ≥ AC, que no depende de ninguna hipótesis.
#
# **Respuesta:** el informe corregido es la columna «auditoría» de la tabla: proyecto al {'60'} % físico, ligeramente retrasado (SPI ≈ 0,99) y con sobrecoste (CPI ≈ 0,97), coste final previsible 240–248 k€, holgura de E de 1 semana.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Toda previsión de coste final (EAC) debe cumplir…', ['EAC ≥ AC, porque el ETC no puede ser negativo', 'EAC ≤ BAC, porque el presupuesto es el límite', 'EAC = BAC/CPI en todos los casos', 'EAC ≥ BAC siempre'],
     'EAC = AC + ETC con ETC ≥ 0: lo gastado es un hecho; lo que falta no devuelve dinero.'),
    ('Si EV < PV, el SPI…', ['es menor que 1 necesariamente', 'puede ser mayor que 1 si el CPI compensa', 'es mayor que 1 si el avance físico supera el 50 %', 'no puede calcularse'],
     'SPI = EV/PV: con numerador menor que denominador, el cociente es menor que 1.'),
    ('Calcular la holgura de una actividad comparando su cadena con el final del proyecto, sin propagar por la red, produce…', ['holguras infladas: ignora los inicios más tardíos de los sucesores', 'holguras correctas si la actividad no es crítica', 'holguras negativas', 'el mismo resultado que el algoritmo'],
     'La holgura se propaga hacia atrás; los sucesores intermedios la recortan.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_05.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 05 — la auditoría del proyecto fantasma'))
muestra_test(preguntas_test)
