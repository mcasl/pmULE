# ---
# title: Creativo 44
# subtitle: "la curva de aprendizaje: ocho unidades al 85 % — el error de planificar la octava como la primera"
# coleccion: 22_creativos
# variante: curva-aprendizaje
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
# Un proyecto de **pasarelas peatonales modulares** incluye la fabricación de **8 módulos idénticos** en taller (actividad M). El primer módulo lleva **100 horas**; el taller trabaja con una **curva de aprendizaje del 85 %**: cada vez que la producción acumulada se duplica, el tiempo unitario cae al 85 % (t(n) = 100·n^b, con b = log 0,85 / log 2). El taller dedica **40 horas/semana** a este pedido.
#
# El planificador junior presupuestó M como 8 × 100 = 800 horas = **20 semanas**. La red del proyecto:

# %%
#| tbl-cap: "Red del proyecto (duraciones en semanas; M según se calcule)"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                      , predecessor, duration
    ('A'     , 'Ingeniería y utillaje'         , '---'      , 4       ),
    ('M'     , 'Fabricación de los 8 módulos'  , 'A'        , 20      ),
    ('B'     , 'Cimentaciones en campo'        , 'A'        , 12      ),
    ('C'     , 'Transporte y montaje'          , 'M,B'      , 4       ),
    ('D'     , 'Pruebas de carga y entrega'    , 'C'        , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %%
pregunta_1 = "1. Calcule el tiempo de cada módulo y el total con la curva del 85 %. ¿Cuánto se equivocaba el presupuesto de 800 horas y por qué ese error nunca es simétrico?  "
pregunta_2 = "2. Traduzca a semanas y recalcule la red: nueva duración de M, duración del proyecto y camino crítico (¿cambia?).  "
pregunta_3 = "3. Seguimiento: al final de la semana 8 de fabricación, ¿cuántos módulos deberían estar terminados? ¿Qué porcentaje de avance físico (módulos) y de esfuerzo (horas) corresponde? ¿Por qué medir el avance de M «a módulos por semana constantes» da una falsa alarma al principio?  "
pregunta_4 = "4. Límites: el taller avisa de que entre el módulo 4 y el 5 cambiará el turno completo de operarios. ¿Qué pasa con la curva y con el plan? Recalcule suponiendo que el aprendizaje se reinicia en el módulo 5 y extraiga las reglas de uso prudente de las curvas de aprendizaje.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
t1, tasa, n_mod, horas_sem = 100.0, 0.85, 8, 40.0
b = np.log(tasa) / np.log(2)
tiempos = pd.Series({n: t1 * n ** b for n in range(1, n_mod + 1)})

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Horas por módulo con la curva del 85 %"
#| label: tbl-tiempos
tabla_t = tiempos.round(1).to_frame('horas').T
display(tabla_t)

#| fig-cap: "La curva de aprendizaje"
#| label: fig-curva
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(tiempos.index, tiempos.values, 'o-')
ax.axhline(t1, color='gray', linestyle='--', label='hipótesis del junior (100 h/módulo)')
ax.set_xlabel('módulo'); ax.set_ylabel('horas'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
total = float(tiempos.sum())
Markdown(f'''**Respuesta:** b = log 0,85/log 2 = {b:.4f}; los tiempos van de 100 h (módulo 1) a {tiempos[8]:.1f} h (módulo 8: 100·8^{b:.3f} — tres duplicaciones: 100·0,85³). Total: **{total:.0f} horas** frente a las 800 presupuestadas: un **{pct(1 - total / 800)} de exceso**. El error no es simétrico porque presupuestar trabajo repetitivo al tiempo de la *primera* unidad ignora un fenómeno que casi siempre existe y casi siempre en el mismo sentido: con repetición se mejora. (El error inverso —presupuestar al tiempo de la unidad madura— es el clásico de las ofertas optimistas: mismas curvas, pecados opuestos.)''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
dur_M = float(np.ceil(total / horas_sem))
datos_corr = datos_enunciado.copy()
datos_corr.loc['M', 'duration'] = int(dur_M)
p0 = PredecessorTable.from_dataframe_of_strings(datos_enunciado, activity='activity', predecessor='predecessor').create_project()
p1 = PredecessorTable.from_dataframe_of_strings(datos_corr, activity='activity', predecessor='predecessor').create_project()
dur_plan0 = int(p0.duration(datos_enunciado['duration']))
dur_plan1 = int(p1.duration(datos_corr['duration']))

#| fig-cap: "Gantt con la fabricación corregida por la curva"
#| label: fig-gantt
_g, _dibujo = p1.gantt(datos_corr, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
H_B0 = int(p0.calendar(datos_enunciado['duration']).loc['B', 'H_total'])
H_B1 = int(p1.calendar(datos_corr['duration']).loc['B', 'H_total'])
Markdown(f'''**Respuesta:** M pasa de 20 a {total:.0f}/40 ≈ **{dur_M:.0f} semanas**. El proyecto baja de {dur_plan0} a **{dur_plan1} semanas**; el camino crítico {'cambia a ' + criticas_txt(p1, datos_corr['duration']) if criticas_txt(p0, datos_enunciado['duration']) != criticas_txt(p1, datos_corr['duration']) else 'sigue siendo ' + criticas_txt(p1, datos_corr['duration'])}, pero la holgura de las cimentaciones en campo (B) **cae de {H_B0} a {H_B1} semanas**: con la fabricación corregida, el campo queda a {H_B1} semanas de mandar. Una estimación inflada no solo engorda el plazo: esconde qué rama está de verdad apretada, y el equipo vigila el taller cuando el riesgo ya casi vive en el campo.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
acumulado = tiempos.cumsum()
horas_8sem = 8 * horas_sem
modulos_8sem = int((acumulado <= horas_8sem).sum())
avance_fisico = modulos_8sem / n_mod
avance_horas = float(acumulado[modulos_8sem] / total)

#| tbl-cap: "Horas acumuladas y semana de fin de cada módulo"
#| label: tbl-acumulado
tabla_acum = pd.DataFrame({'horas acumuladas': acumulado.round(0), 'semana en que acaba': (acumulado / horas_sem).round(1)}).T
display(tabla_acum)

# %%
Markdown(f'''**Respuesta:** en la semana 8 (= {horas_8sem:.0f} h) deberían estar terminados **{modulos_8sem} módulos** ({pct(avance_fisico)} del avance físico, {pct(avance_horas)} del esfuerzo). La producción **se acelera sola**: los primeros módulos tardan ~2,5 semanas y los últimos ~1,5. Quien controle M esperando «8 módulos en {dur_M:.0f} semanas ≈ ritmo constante» verá el taller «retrasado» el primer mes y «recuperando milagrosamente» el último — dos falsas noticias. La línea base de una actividad con aprendizaje debe ser su **curva acumulada**, no una recta: el plan correcto ya sabe que el principio es lento.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
tiempos_reinicio = tiempos.copy()
for n in range(5, n_mod + 1):
    tiempos_reinicio[n] = t1 * (n - 4) ** b       # el nuevo turno aprende desde cero
total_reinicio = float(tiempos_reinicio.sum())
dur_M_reinicio = float(np.ceil(total_reinicio / horas_sem))
Markdown(f'''Si el turno cambia entero tras el módulo 4, los módulos 5–8 los hace gente que empieza su propia curva: tiempos {', '.join(f"{tiempos_reinicio[n]:.0f}" for n in range(5, 9))} h en lugar de {', '.join(f"{tiempos[n]:.0f}" for n in range(5, 9))}. El total sube a **{total_reinicio:.0f} horas** ({total_reinicio - total:+.0f}) y M a **{dur_M_reinicio:.0f} semanas**: el cambio de turno le cuesta al proyecto casi tanto como todo lo que la curva había regalado.

**Respuesta — reglas de uso prudente:** (1) la curva pertenece a **quien repite**, no al producto: cambios de personal, de taller o interrupciones largas la reinician total o parcialmente; (2) la tasa (85 %) debe salir de datos propios de trabajos similares, no de un manual — y verificarse contra los primeros módulos reales, corrigiendo el plan como en la clase de referencia; (3) no extrapolar alegremente más allá de lo observado: las curvas se aplanan (hay un mínimo técnico por módulo); y (4) protegér la curva es gestión: mantener el equipo estable durante la serie **es** una decisión de cronograma, y este ejercicio le ha puesto precio ({total_reinicio - total:.0f} horas).''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Con una curva de aprendizaje del 85 %, el tiempo del módulo 8 es…', ['100·0,85³: tres duplicaciones desde el primero', '85 % del módulo 7', '100·0,85⁸', 'el 15 % del primero'],
     'La reducción se aplica al duplicar la producción acumulada: 1→2→4→8.'),
    ('La línea base de avance de una actividad con aprendizaje debe ser…', ['su curva acumulada: lenta al principio y rápida al final', 'una recta de unidades por semana', 'el tiempo medio por unidad', 'la curva del 85 % invertida'],
     'Contra una recta, el principio parece retraso y el final milagro: dos falsas noticias.'),
    ('Un cambio completo del equipo a mitad de una serie con aprendizaje…', ['reinicia la curva: el coste de la rotación es cuantificable en horas', 'no afecta si el utillaje se mantiene', 'mejora la curva por ojos nuevos', 'solo afecta a la calidad'],
     'La curva es de quien repite; protegerla es una decisión de cronograma con precio.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_44.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 44 — la curva de aprendizaje'))
muestra_test(preguntas_test)
