# ---
# title: Creativo 02
# subtitle: "el pliego que se pasa de presupuesto: CPI 0.90, dos EAC y una previsión incoherente; cierre de agosto"
# coleccion: 22_creativos
# variante: evm-eac-calendario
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

# Versión local de la librería: se busca src/pmule.py subiendo desde el directorio actual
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
# Usted lleva el control económico de un contrato público de **digitalización de archivos** adjudicado por concurso (de ahí el «pliego»). El cronograma aprobado y el presupuesto por actividad (BAC, k€; reparto uniforme del coste a lo largo de cada actividad) son los siguientes (duraciones en semanas):

# %%
#| tbl-cap: "Planificación aprobada"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                                 , predecessor, duration, BAC
    ('A'     , 'Inventario y catalogación previa'         , '---'      , 3       , 30 ),
    ('B'     , 'Preparación física de los fondos'         , 'A'        , 4       , 60 ),
    ('C'     , 'Instalación de los equipos de captura'    , 'A'        , 3       , 30 ),
    ('D'     , 'Digitalización en masa'                   , 'B'        , 5       , 100),
    ('E'     , 'Control de calidad y reprocesos'          , 'C'        , 4       , 40 ),
    ('F'     , 'Indexación y carga en el gestor documental', 'D,E'     , 3       , 45 ),
    ('G'     , 'Auditoría final y entrega'                , 'F'        , 2       , 20 ),
], columns=['activity', 'descripcion', 'predecessor', 'duration', 'BAC']).set_index('activity')
datos_enunciado

# %% [markdown]
# El proyecto empezó el **lunes 7 de junio de 2027**. El pliego fija la entrega el **viernes 29 de octubre de 2027**, con una penalización de **8 k€ por semana** de retraso. La empresa cierra por vacaciones las **4 semanas de agosto** (del 2 al 29 de agosto de 2027): esas semanas no se trabaja y no cuentan como semanas de proyecto.

# %% [markdown]
# Al final de la **semana 9** de trabajo se hace el punto de control. Las semanas trabajadas, el coste real incurrido (AC, k€) y el porcentaje realizado de cada actividad son:

# %%
#| tbl-cap: "Datos del punto de control (final de la semana 9 de trabajo)"
#| label: tbl-seguimiento
seguimiento = pd.DataFrame([
#  activity, actual_duration, AC, performed
    ('A'     , 3              , 32, 100      ),
    ('B'     , 4              , 66, 100      ),
    ('C'     , 3              , 28, 100      ),
    ('D'     , 2              , 45, 40       ),
    ('E'     , 3              , 30, 50       ),
    ('F'     , 0              , 0 , 0        ),
    ('G'     , 0              , 0 , 0        ),
], columns=['activity', 'actual_duration', 'AC', 'performed']).set_index('activity')
seguimiento

# %% [markdown]
# > **De: Director del contrato**
# > No os preocupéis por las cifras: el equipo va a recuperar el ritmo y, además, el trabajo que queda nos va a costar **un 10 % menos de lo presupuestado**, porque ya tenemos los equipos rodados. Mi previsión de coste final es esa.

# %% [markdown]
# ## Criterio de referencia
#
# Para el apartado 3 se usa el criterio habitual de coherencia de las previsiones de coste: una previsión del coste del trabajo restante es **coherente** si el rendimiento en coste que supone para lo que queda (el CPI futuro implícito) está **entre el CPI observado y 1**: suponer que se repetirá lo presupuestado (CPI futuro = 1) es optimista pero admisible; suponer un rendimiento futuro **mejor que 1** (hacer el trabajo restante por menos de su presupuesto) exige una causa nueva, concreta y cuantificada, que no sea el propio deseo de que ocurra.

# %%
pregunta_1 = "1. Construya los tres Gantt del valor ganado (PV, EV y AC) y las curvas S del proyecto.  "
pregunta_2 = "2. Calcule, en la semana 9: PV, EV, AC, CV, SV, CPI y SPI. Diagnostique en una frase el estado del proyecto.  "
pregunta_3 = "3. Calcule el EAC con las dos hipótesis habituales: (a) el trabajo restante costará lo presupuestado; (b) se mantendrá el CPI observado. Calcule también el EAC implícito en la previsión del director y, con el criterio de referencia, diga cuál de las tres previsiones es incoherente y por qué.  "
pregunta_4 = "4. Traduzca el retraso a fechas de calendario: con el SPI observado, ¿cuántas semanas de trabajo necesitará el proyecto y en qué fecha terminaría, contando el cierre de agosto? ¿Entra la entrega en el 29 de octubre? ¿Qué penalización habría que provisionar?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
datos_proyecto = datos_enunciado.copy()
prelaciones = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor')
proyecto = prelaciones.create_project()
calendario_plan = proyecto.calendar(datos_proyecto['duration'])
duracion_plan = int(proyecto.duration(datos_proyecto['duration']))
semana_control = 9
plazo_fecha = pd.Timestamp('2027-10-29')
penalizacion = 8
inicio = pd.Timestamp('2027-06-07')
paron_inicio, paron_fin = pd.Timestamp('2027-08-02'), pd.Timestamp('2027-08-29')

def fecha_fin_semana(n_semanas):
    '''Viernes de la n-ésima semana trabajada desde el inicio, saltando el cierre de agosto.'''
    lunes = inicio
    trabajadas = 0
    while True:
        if not (paron_inicio <= lunes <= paron_fin):
            trabajadas += 1
            if trabajadas == n_semanas:
                return lunes + pd.Timedelta(days=4)
        lunes += pd.Timedelta(weeks=1)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT con el camino crítico"
# | label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
datos_valor_ganado = pd.concat([datos_proyecto, seguimiento], axis=1)
vg = EarnedValue(proyecto)
gantts = vg.calcula_gantts(datos_valor_ganado, planned_durations_label='duration',
                           actual_durations_label='actual_duration', PV_label='BAC', AC_label='AC',
                           percentage_complete_label='performed', tikz=True,
                           params=dict(period_width=1, row_height=0.7, activity_relative_height=0.6, **GANTT_PARAMS,
                                       critical_background_color='white!90!green', regular_background_color='white!90!green',
                                       regular_text_color='black', critical_text_color='black'))

# %%
#| fig-cap: "PV: valor planificado"
#| label: fig-ganttPV
pinta_tikz(gantts['gantt_PV'])

# %%
#| fig-cap: "EV: valor ganado"
#| label: fig-ganttEV
pinta_tikz(gantts['gantt_EV'])

# %%
#| fig-cap: "AC: coste real"
#| label: fig-ganttAC
pinta_tikz(gantts['gantt_AC'])

# %%
#| fig-cap: "Curvas S del proyecto"
#| label: fig-curvasS
plot_curvas_valor_ganado(gantts)

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| tbl-cap: "PV, EV y AC actividad a actividad en la semana 9"
#| label: tbl-detalleVG
detalle_vg = detalle_valor_ganado(datos_valor_ganado, calendario_plan, semana_control)
display(detalle_vg[['BAC', 'planificado hasta la semana', 'PV = BAC·fracción', 'realizado (%)', 'EV = BAC·%', 'AC']])

PV = float(detalle_vg['PV_i'].sum())
EV = float(detalle_vg['EV_i'].sum())
AC = float(datos_valor_ganado['AC'].sum())
BAC = float(datos_valor_ganado['BAC'].sum())
CV, SV = EV - AC, EV - PV
CPI, SPI = EV / AC, EV / PV

# %%
Markdown(f'''- PV = suma de los valores planificados = **{PV:.1f} k€**; EV = **{EV:.1f} k€**; AC = **{AC:.1f} k€** (BAC total: {BAC:.0f} k€).
- CV = EV − AC = {EV:.1f} − {AC:.1f} = **{CV:.1f} k€**; SV = EV − PV = {EV:.1f} − {PV:.1f} = **{SV:.1f} k€**.
- CPI = EV/AC = {EV:.1f}/{AC:.1f} = **{CPI:.3f}**; SPI = EV/PV = {EV:.1f}/{PV:.1f} = **{SPI:.3f}**.

**Respuesta:** el proyecto va **ligeramente retrasado** (SPI {SPI:.2f}: ha producido el {pct(EV/BAC)} del valor frente al {pct(PV/BAC)} planificado) y, sobre todo, **más caro de lo previsto** (CPI {CPI:.2f}: cada euro gastado produce {CPI:.2f} € de valor). El pliego, efectivamente, se está pasando de presupuesto.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
mejora_director = 0.10
EAC_a = AC + (BAC - EV)
EAC_b = BAC / CPI
EAC_dir = AC + (1 - mejora_director) * (BAC - EV)
CPI_futuro_a = 1.0
CPI_futuro_b = CPI
CPI_futuro_dir = (BAC - EV) / ((1 - mejora_director) * (BAC - EV))
tabla_eac = pd.DataFrame({
    'hipótesis sobre el trabajo restante': ['costará lo presupuestado', 'se mantiene el CPI observado', 'costará un 10 % menos de lo presupuestado'],
    'ETC (k€)': [BAC - EV, (BAC - EV) / CPI, (1 - mejora_director) * (BAC - EV)],
    'EAC = AC + ETC (k€)': [EAC_a, EAC_b, EAC_dir],
    'CPI futuro implícito': [CPI_futuro_a, CPI_futuro_b, CPI_futuro_dir],
}, index=['(a)', '(b)', 'director'])
display(tabla_eac.round(2))

# %%
Markdown(f'''- (a) EAC = AC + (BAC − EV) = {AC:.1f} + ({BAC:.0f} − {EV:.1f}) = **{EAC_a:.1f} k€**.
- (b) EAC = BAC / CPI = {BAC:.0f} / {CPI:.3f} = **{EAC_b:.1f} k€**.
- Director: EAC = AC + 0,9·(BAC − EV) = {AC:.1f} + 0,9·{BAC - EV:.1f} = **{EAC_dir:.1f} k€**.

El criterio de referencia mira el **CPI futuro implícito** de cada previsión: (a) supone 1 (admisible, aunque optimista tras 9 semanas con CPI {CPI:.2f}); (b) supone {CPI:.3f} (prolonga lo observado); la del director supone (BAC − EV)/ETC = {CPI_futuro_dir:.3f} — es decir, que el equipo pasará de rendir {CPI:.2f} a rendir {CPI_futuro_dir:.2f}, una mejora del {pct(CPI_futuro_dir / CPI - 1)} de un día para otro, sin ninguna medida nueva que la justifique: «tener los equipos rodados» ya está dentro del CPI observado, que es el rendimiento *con* los equipos rodados.

**Respuesta:** la previsión **incoherente es la del director**: su CPI futuro implícito ({CPI_futuro_dir:.2f}) queda fuera de la banda [CPI observado, 1] = [{CPI:.2f}, 1] sin causa nueva cuantificada. La horquilla razonable de coste final es **{EAC_a:.0f}–{EAC_b:.0f} k€**, es decir, entre {EAC_a - BAC:.0f} y {EAC_b - BAC:.0f} k€ por encima del presupuesto.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
semanas_previstas = duracion_plan / SPI
semanas_previstas_ent = int(np.ceil(semanas_previstas))
fecha_plan = fecha_fin_semana(duracion_plan)
fecha_prevista = fecha_fin_semana(semanas_previstas_ent)
semanas_tarde = max(0, int(np.ceil((fecha_prevista - plazo_fecha).days / 7)))

tabla_fechas = pd.DataFrame({
    'semanas de trabajo': [duracion_plan, semanas_previstas_ent],
    'fecha de fin (con cierre de agosto)': [fecha_plan.strftime('%d-%m-%Y'), fecha_prevista.strftime('%d-%m-%Y')],
}, index=['plan', f'previsión (17/SPI = {semanas_previstas:.1f} → {semanas_previstas_ent})'])
display(tabla_fechas)

# %%
Markdown(f'''El plan necesita {duracion_plan} semanas de trabajo. Empezando el {inicio.strftime('%d-%m-%Y')} y saltando las 4 semanas de agosto, la semana {duracion_plan} termina el **{fecha_plan.strftime('%d-%m-%Y')}**: el plan entregaba justo en la fecha del pliego ({plazo_fecha.strftime('%d-%m-%Y')}), sin margen.

Con el SPI observado, el trabajo total llevará aproximadamente {duracion_plan}/{SPI:.3f} = {semanas_previstas:.1f} ≈ **{semanas_previstas_ent} semanas**, cuyo final cae el **{fecha_prevista.strftime('%d-%m-%Y')}**. (La previsión por SPI es una aproximación: el SPI en coste mezcla actividades críticas y no críticas; la red diría algo más fino. Aquí D, que es crítica, va al 40 % cuando debía ir al 40 % de sus 2/5 — el orden de magnitud es correcto.)

**Respuesta:** la entrega se iría al **{fecha_prevista.strftime('%d-%m-%Y')}**, {plural(semanas_tarde, 'semana')} después del {plazo_fecha.strftime('%d-%m-%Y')}: habría que provisionar {semanas_tarde} × {penalizacion} = **{semanas_tarde * penalizacion} k€** de penalización, además del sobrecoste del apartado 3. Obsérvese el efecto del calendario: una semana de trabajo perdida en julio se paga con una semana natural en noviembre, porque agosto no recupera nada.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Una previsión de coste final (EAC) es incoherente cuando…', ['su CPI futuro implícito es mejor que 1 sin causa nueva cuantificada', 'es mayor que el BAC', 'usa el CPI observado', 'supone que el resto costará lo presupuestado'],
     'Mejorar el rendimiento presupuestado exige una causa concreta; desear que ocurra no lo es.'),
    ('Con CPI = 0,90 y BAC = 325 k€, el EAC que mantiene el rendimiento observado es…', ['BAC / CPI ≈ 361 k€', 'BAC · CPI ≈ 293 k€', 'AC + BAC', 'BAC + CV'],
     'EAC = BAC/CPI: cada euro de valor está costando 1/CPI euros.'),
    ('Si el proyecto pierde una semana de trabajo justo antes de un cierre de 4 semanas, la entrega se mueve…', ['una semana natural después del cierre (el cierre no recupera nada)', 'cuatro semanas', 'nada, el cierre la absorbe', 'cinco semanas naturales'],
     'Las semanas de parón se saltan: el trabajo pendiente se reanuda después, desplazado.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_02.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 02 — el pliego que se pasa de presupuesto'))
muestra_test(preguntas_test)
