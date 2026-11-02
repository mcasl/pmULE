# ---
# title: Creativo 40
# subtitle: "nueve mujeres, un mes: canales de comunicación, el tamaño de equipo que minimiza el plazo y el que minimiza el coste"
# coleccion: 22_creativos
# variante: tamano-equipo
# nivel: 3
# grafo: none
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
# El desarrollo del **gemelo digital de una planta** requiere **120 persona-semanas** de trabajo técnico que, en principio, puede repartirse entre tantas personas como se quiera. Pero el trabajo exige coordinación: en un equipo de n personas hay **n(n−1)/2 canales** de comunicación, y la experiencia de la empresa es que cada compañero adicional consume a cada persona un **6 % de su jornada** (reuniones, dudas, integración, repaso del trabajo ajeno): la capacidad efectiva de cada miembro es (1 − 0,06·(n−1)) y la del equipo, n·(1 − 0,06·(n−1)) personas-equivalentes.
#
# Cada persona cuesta **1,8 k€/semana**, y cada semana que el gemelo tarde en estar disponible cuesta a la planta **4 k€** de mejoras no capturadas.

# %%
pregunta_1 = "1. Modele la capacidad y la duración del proyecto en función de n, y dibújelas. ¿Qué tamaño de equipo minimiza el plazo y por qué existe ese mínimo?  "
pregunta_2 = "2. «Nueve mujeres, un mes»: si con 5 personas el proyecto lleva su tiempo, ¿duplicar a 10 lo deja en la mitad? Calcule y explique la diferencia entre capacidad nominal y efectiva.  "
pregunta_3 = "3. Calcule el coste de personal y el coste total (personal + 4 k€ por semana de duración) en función de n. ¿Qué n minimiza cada uno? ¿Por qué no coinciden plazo óptimo, coste de personal óptimo y coste total óptimo?  "
pregunta_4 = "4. La arquitecta propone partir el sistema en dos módulos con interfaz documentada: dos subequipos que solo se coordinan entre sí a través de dos personas (el coste de coordinación baja al 3 %). Recalcule el óptimo y formule la lección sobre arquitectura y organización (ley de Conway, leída al revés).  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
W, c, salario, valor_semana = 120.0, 0.06, 1.8, 4.0

def capacidad(n, c=c):
    return n * max(0.0, 1 - c * (n - 1))

def duracion(n, c=c):
    cap = capacidad(n, c)
    return W / cap if cap > 0 else np.inf

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Capacidad efectiva y duración según el tamaño del equipo"
#| label: fig-capacidad
ns = np.arange(1, 17)
caps = [capacidad(n) for n in ns]
durs = [duracion(n) for n in ns]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
ax[0].plot(ns, caps, 'o-'); ax[0].set_xlabel('personas (n)'); ax[0].set_ylabel('capacidad (personas-equiv.)'); ax[0].grid(alpha=0.3)
ax[1].plot(ns, durs, 'o-', color='indianred'); ax[1].set_xlabel('personas (n)'); ax[1].set_ylabel('duración (semanas)'); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
n_rapido = int(ns[int(np.argmin(durs))])
Markdown(f'''**Respuesta:** la capacidad n·(1 − 0,06·(n − 1)) crece, se aplana y **decrece**: cada persona añade una jornada pero resta un 6 % de la jornada de todas las demás, y a partir de cierto tamaño lo segundo pesa más (el máximo analítico está en n = (1/0,06 + 1)/2 ≈ {(1 / c + 1) / 2:.1f}). El plazo mínimo se alcanza con **n = {n_rapido}** personas ({duracion(n_rapido):.1f} semanas). Más allá, contratar **alarga** el proyecto: el equipo gigante trabaja sobre todo en hablarse.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
d5, d10 = duracion(5), duracion(10)
Markdown(f'''**Respuesta:** con 5 personas: capacidad {capacidad(5):.2f} → **{d5:.1f} semanas**; con 10: capacidad {capacidad(10):.2f} → **{d10:.1f} semanas**. Duplicar el equipo no deja el plazo en {d5 / 2:.1f} sino en {d10:.1f}: la capacidad **nominal** se duplica (de 5 a 10 jornadas) pero la **efectiva** solo pasa de {capacidad(5):.2f} a {capacidad(10):.2f}, porque los canales de comunicación pasan de {5 * 4 // 2} a {10 * 9 // 2}. El trabajo será divisible; la coordinación, no — esa es la mitad cuantificable del «nueve mujeres no gestan un niño en un mes» (la otra mitad, el trabajo estrictamente secuencial, la cuenta la red de precedencias de siempre).''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
#| tbl-cap: "Plazo, coste de personal y coste total según n"
#| label: tbl-costes
tabla = pd.DataFrame({'n': ns,
                      'duración (sem)': [round(duracion(n), 1) for n in ns],
                      'coste personal (n·1,8·T, k€)': [round(n * salario * duracion(n), 1) for n in ns],
                      'coste del plazo (4·T, k€)': [round(valor_semana * duracion(n), 1) for n in ns]})
tabla['coste total (k€)'] = (tabla['coste personal (n·1,8·T, k€)'] + tabla['coste del plazo (4·T, k€)']).round(1)
tabla = tabla.set_index('n')
display(tabla.T)

# %%
n_personal = int(tabla['coste personal (n·1,8·T, k€)'].idxmin())
n_total = int(tabla['coste total (k€)'].idxmin())
Markdown(f'''**Respuesta:** el coste de personal n·s·T = s·W/(1 − 0,06(n−1)) es **mínimo con n = {n_personal}** (una persona sola no pierde tiempo en coordinarse: {tabla.loc[n_personal, 'coste personal (n·1,8·T, k€)']:.0f} k€) y crece con cada contratación — todo lo que se paga de más es, exactamente, el coste de la coordinación. El plazo es mínimo con n = {n_rapido}. El **coste total**, que compra tiempo a {valor_semana} k€/semana, equilibra ambos: mínimo con **n = {n_total}** ({tabla.loc[n_total, 'coste total (k€)']:.0f} k€, {tabla.loc[n_total, 'duración (sem)']} semanas). Tres óptimos distintos para tres preguntas distintas — «¿cuánta gente ponemos?» no tiene respuesta hasta que se dice **qué se está minimizando** y cuánto vale la semana.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
c2 = 0.03
durs2 = [duracion(n, c2) for n in ns]
tabla2 = pd.DataFrame({'n': ns, 'duración (sem)': [round(d, 1) for d in durs2],
                       'coste total (k€)': [round(n * salario * d + valor_semana * d, 1) for n, d in zip(ns, durs2)]}).set_index('n')
n_rapido2 = int(ns[int(np.argmin(durs2))])
n_total2 = int(tabla2['coste total (k€)'].idxmin())
display(tabla2.T)

# %%
Markdown(f'''**Respuesta:** con la coordinación al 3 %, el equipo «se agranda» por dentro: el plazo mínimo pasa a n = {n_rapido2} ({min(durs2):.1f} semanas, frente a {min(durs):.1f}) y el óptimo económico a **n = {n_total2}** ({tabla2.loc[n_total2, 'coste total (k€)']:.0f} k€, frente a {tabla.loc[n_total, 'coste total (k€)']:.0f}). Partir el sistema en módulos con interfaces claras no es (solo) una decisión técnica: **cambia la curva entera de capacidad del equipo**, porque sustituye n(n−1)/2 canales por dos mallas pequeñas y un puente. Es la ley de Conway leída al revés: si la arquitectura del producto acaba copiando la estructura de comunicación del equipo, entonces **diseñar la arquitectura es diseñar la organización** — y el arquitecto que documenta una interfaz está, de paso, contratando capacidad gratis.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La capacidad efectiva de un equipo crece con n hasta un máximo y luego cae porque…', ['cada incorporación añade una jornada pero resta coordinación a todas las demás', 'los salarios crecen con n', 'el trabajo no es divisible', 'los canales de comunicación crecen linealmente'],
     'Los canales crecen como n(n−1)/2: a partir de cierto n, hablar pesa más que trabajar.'),
    ('El tamaño de equipo que minimiza el coste de personal del proyecto es…', ['el mínimo viable: toda persona adicional paga su coordinación', 'el que minimiza el plazo', 'el máximo de la curva de capacidad', 'indiferente: el trabajo total es fijo'],
     'n·s·T crece con n: el trabajo es fijo y la coordinación se añade.'),
    ('Partir un sistema en módulos con interfaces documentadas afecta al equipo porque…', ['reduce el coste de coordinación y desplaza todos los óptimos hacia equipos mayores y plazos menores', 'permite eliminar las reuniones', 'duplica la capacidad nominal', 'no afecta: es una decisión técnica'],
     'La arquitectura del producto fija la curva de capacidad de la organización (Conway al revés).'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_40.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 40 — nueve mujeres, un mes'))
muestra_test(preguntas_test)
