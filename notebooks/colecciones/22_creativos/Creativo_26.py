# ---
# title: Creativo 26
# subtitle: "la ventana de hielo: cuando una semana de retraso cuesta siete meses — calendario estacional y discontinuidad"
# coleccion: 22_creativos
# variante: ventana-estacional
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
# Proyecto de **repetidor de telecomunicaciones en alta montaña**. La cadena de actividades es simple (duraciones en semanas), pero una de ellas tiene dueño: el invierno.

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                                , predecessor, duration
    ('A'     , 'Permisos y acopios en el valle'          , '---'      , 6       ),
    ('B'     , 'Pista de acceso y explanada'             , 'A'        , 5       ),
    ('H'     , 'Cimentación y hormigonado en cota'       , 'B'        , 6       ),
    ('C'     , 'Montaje de torre y caseta'               , 'H'        , 4       ),
    ('D'     , 'Equipamiento y puesta en servicio'       , 'C'        , 3       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# Restricciones de montaña:
#
# - **H (hormigonado) solo puede ejecutarse entre la semana 18 y la semana 44 del año** (de principios de mayo a finales de octubre: fuera de ahí, heladas). Debe caber **entera** en la ventana, sin partirse.
# - B (movimiento de tierras) tampoco se trabaja en invierno, pero su ventana es más ancha (semanas 10 a 48) y en la práctica no limita.
# - A, C y D pueden ejecutarse todo el año (C y D son montaje mecánico y equipos).
#
# El proyecto puede arrancar (empezar A) en la semana del año que se decida. Cada mes que la puesta en servicio se retrase respecto a lo mejor posible cuesta **5 k€** (alquiler del repetidor provisional).

# %%
pregunta_1 = "1. Sin la restricción de la ventana, ¿cuánto dura el proyecto? Con ella, ¿cuál es la *última* semana del año en que puede arrancar A para que H quepa en la ventana de este año?  "
pregunta_2 = "2. Construya la función «semana de arranque → semana de puesta en servicio» para arranques entre la semana 1 y la 30, y dibújela. Describa la discontinuidad.  "
pregunta_3 = "3. Suponga que el proyecto arranca en su última semana viable y A se retrasa 1 semana. ¿Cuánto se retrasa la puesta en servicio y cuánto cuesta? ¿Y si el mismo retraso de 1 semana ocurre arrancando 10 semanas antes?  "
pregunta_4 = "4. El contratista ofrece, por 12 k€, cimentar con encofrado calefactado, que amplía la ventana de H hasta la semana 48. ¿En qué arranques cambia eso la respuesta y cuándo merece la pena pagarlo? Formule la lección general sobre holguras frente a ventanas.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
ventana_ini, ventana_fin = 18, 44
coste_mes = 5
semanas_anno = 52
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
dur_sin = int(proyecto.duration(datos_proyecto['duration']))
d = datos_proyecto['duration']

def fin_proyecto(arranque, v_fin=ventana_fin):
    '''Semana (absoluta, puede pasar de 52) de puesta en servicio arrancando A en la semana dada.'''
    fin_B = arranque - 1 + d['A'] + d['B']          # H puede empezar la semana siguiente
    ini_H = fin_B + 1
    # H debe empezar no antes de la semana 18 (de algún año) y terminar no después de la 44 (v_fin)
    while True:
        ini_H_anno = (ini_H - 1) % semanas_anno + 1
        ini_valido = max(ini_H, ini_H + (ventana_ini - ini_H_anno) if ini_H_anno < ventana_ini else ini_H)
        iva = (ini_valido - 1) % semanas_anno + 1
        if iva >= ventana_ini and iva + d['H'] - 1 <= v_fin:
            ini_H = ini_valido
            break
        # no cabe este año: saltar al 18 del año siguiente
        ini_H = ini_H + (semanas_anno - iva) + ventana_ini
    return ini_H + d['H'] - 1 + d['C'] + d['D']

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Gantt de la cadena, sin la restricción estacional"
#| label: fig-gantt
_g, _dibujo = proyecto.gantt(datos_proyecto, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
# Última semana de arranque con H dentro de la ventana de este año:
# H empieza en arranque + 11 y debe terminar (6 semanas después) antes de la 44.
ultima = ventana_fin - d['H'] + 1 - d['A'] - d['B']
Markdown(f'''**Respuesta:** la cadena dura **{dur_sin} semanas** sin restricciones. Con la ventana: H empieza en la semana de arranque + {int(d['A'] + d['B'])} y necesita {int(d['H'])} semanas acabando no más tarde de la {ventana_fin}, así que el último inicio viable de H es la semana {ventana_fin - int(d['H']) + 1} y **la última semana de arranque es la {int(ultima)}** ({int(ultima)} + {int(d['A'] + d['B'])} = {int(ultima + d['A'] + d['B'])}, H ocupa las semanas {int(ultima + d['A'] + d['B'] + 1)}–{ventana_fin}).''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
#| fig-cap: "Semana de puesta en servicio según la semana de arranque: la función tiene un precipicio"
#| label: fig-discontinuidad
arranques = list(range(1, 31))
fines = [fin_proyecto(a) for a in arranques]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.step(arranques, fines, where='post')
ax.set_xlabel('semana de arranque de A'); ax.set_ylabel('semana de puesta en servicio')
ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

#| tbl-cap: "Algunos valores de la función arranque → fin"
#| label: tbl-funcion
muestra = pd.DataFrame({'arranque': arranques, 'puesta en servicio (semana absoluta)': fines}).set_index('arranque')
display(muestra.T)

# %%
salto_en = next(a for a in arranques if fin_proyecto(a + 1) - fin_proyecto(a) > 10)
salto = fin_proyecto(salto_en + 1) - fin_proyecto(salto_en)
Markdown(f'''**Respuesta:** para arranques tempranos la función es curiosa: el fin **no mejora** por arrancar antes de cierta semana (H no puede empezar antes de la semana {ventana_ini} y toda la cadena espera al deshielo: la espera se come el adelanto). Para arranques entre la semana {ventana_ini - int(d['A'] + d['B'])} y la {int(ultima)}, cada semana de arranque mueve el fin una semana. Y entre la semana {int(ultima)} y la {int(ultima) + 1} hay un **precipicio de {int(salto)} semanas**: H pierde la ventana y salta al mayo siguiente. La relación duración→fin deja de ser lineal: tiene mesetas (la ventana absorbe), tramos lineales y un salto de medio año.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
fin_borde = fin_proyecto(int(ultima))
# retraso de 1 semana en A arrancando en la última viable = arrancar una semana más tarde a efectos de H
fin_tarde = fin_proyecto(int(ultima) + 1)
coste_borde = (fin_tarde - fin_borde) / 4.33 * coste_mes
fin_holgado = fin_proyecto(int(ultima) - 10)
fin_holgado_retraso = fin_proyecto(int(ultima) - 10 + 1)
Markdown(f'''**Respuesta:** arrancando en la semana {int(ultima)} (el borde), un retraso de 1 semana en A desplaza el inicio de H más allá de la ventana: la puesta en servicio pasa de la semana {fin_borde} a la **{fin_tarde}** — **{fin_tarde - fin_borde} semanas (≈ {(fin_tarde - fin_borde) / 4.33:.1f} meses) por una semana de retraso**, unos **{coste_borde:.0f} k€** de repetidor provisional. Arrancando 10 semanas antes, el mismo retraso de 1 semana mueve el fin de {fin_holgado} a {fin_holgado_retraso}: **{fin_holgado_retraso - fin_holgado} semana{'s' if fin_holgado_retraso - fin_holgado != 1 else ''}**. La «holgura» frente a una ventana estacional no es proporcional al retraso, y la criticidad de A depende de **cuándo** se arranque: la misma red, con el calendario encima, tiene dos regímenes de riesgo completamente distintos.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
coste_encofrado = 12
fin_borde_ampliado = fin_proyecto(int(ultima) + 1, v_fin=48)
ahorro_borde = fin_tarde - fin_borde_ampliado
Markdown(f'''El encofrado calefactado amplía el fin de la ventana a la semana 48: la última semana de arranque pasa de la {int(ultima)} a la **{48 - int(d['H']) + 1 - int(d['A'] + d['B'])}**. Para quien arranca pronto no cambia nada (su H ya cabía). Para quien está **cerca del precipicio** lo cambia todo: en el escenario del apartado 3 (arranque {int(ultima)} + retraso de 1), el fin pasa de la semana {fin_tarde} a la **{fin_borde_ampliado}**: {ahorro_borde} semanas ≈ {ahorro_borde / 4.33:.1f} meses ≈ {ahorro_borde / 4.33 * coste_mes:.0f} k€ de ahorro por {coste_encofrado} k€ de coste — se paga de sobra.

**Respuesta:** merece la pena **solo si el inicio previsto de H queda a menos de 4 semanas del cierre de la ventana** (el margen que el encofrado añade); antes de eso es un seguro sin siniestro posible. Lección general: frente a una ventana estacional, la holgura no se mide en semanas sino en **distancia al precipicio**, y las mitigaciones no «aceleran el proyecto»: **ensanchan la ventana**. En redes con calendario real, el análisis de riesgos debe hacerse sobre fechas, no sobre duraciones — una distribución estrecha de duraciones puede esconder una distribución bimodal de fechas de fin.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Con una actividad sujeta a ventana estacional, la función «retraso → fin del proyecto» es…', ['no lineal: mesetas donde la ventana absorbe y saltos de meses donde se pierde', 'lineal, como en toda red', 'proporcional a la holgura total', 'siempre creciente en una semana por semana'],
     'El calendario introduce discontinuidades que la red pura no tiene.'),
    ('Arrancar un proyecto de montaña mucho antes de lo necesario…', ['puede no adelantar nada: la cadena espera al deshielo de todos modos', 'siempre adelanta la puesta en servicio', 'reduce el riesgo del precipicio proporcionalmente', 'encarece la ventana'],
     'La espera a la ventana se come el adelanto: hay una meseta a la izquierda.'),
    ('Una mitigación que amplía la ventana estacional (encofrado de invierno, p. ej.) vale la pena…', ['solo cuando el inicio previsto de la actividad queda cerca del cierre de la ventana', 'siempre, por prudencia', 'nunca: es mejor arrancar antes', 'cuando la actividad no es crítica'],
     'Es un seguro contra el precipicio: lejos del borde no hay siniestro que cubrir.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_26.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 26 — la ventana de hielo'))
muestra_test(preguntas_test)
