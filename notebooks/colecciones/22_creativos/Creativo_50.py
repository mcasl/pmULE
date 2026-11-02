# ---
# title: Creativo 50
# subtitle: "la S que predice: ajustar una logística a la curva real y carearla con el EAC del valor ganado"
# coleccion: 22_creativos
# variante: ajuste-curva-s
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
from scipy.optimize import curve_fit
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
# Un proyecto de **18 meses** de implantación de un ERP industrial (BAC = **900 k€**) llega al final del **mes 7** con estos acumulados (k€):

# %%
#| tbl-cap: "Acumulados mensuales hasta el mes 7"
#| label: tbl-datosEnunciado
meses = list(range(1, 8))
PV = [25, 65, 125, 200, 290, 385, 480]     # plan
EV = [15, 40, 78, 128, 190, 262, 340]      # valor ganado
AC = [18, 48, 92, 150, 220, 300, 385]      # coste real
curvas = pd.DataFrame({'mes': meses, 'PV': PV, 'EV': EV, 'AC': AC}).set_index('mes')
curvas.T

# %% [markdown]
# El comité quiere dos números: **coste final** y **fecha de fin**. El controller ofrece el EAC del valor ganado; la analista de datos propone otra vía: *«la curva S del EV de todos los ERP se parece a una logística; ajustémosla a los datos y que la curva diga cuándo llega al BAC»*.

# %%
pregunta_1 = "1. Diagnóstico clásico en el mes 7: CPI, SPI y los pronósticos EAC = BAC/CPI y duración ≈ 18/SPI. "
pregunta_2 = "2. Ajuste la logística EV(t) = BAC/(1 + exp(−k·(t − t₀))) a los 7 puntos del EV (BAC fijo en 900): parámetros, curva sobre los datos y fecha en que alcanza el 99 % del BAC.  "
pregunta_3 = "3. Compare los pronósticos de fin (SPI contra logística). ¿Por qué difieren? ¿Qué supone cada método sobre el futuro del proyecto?  "
pregunta_4 = "4. Critique el método de la curva: ¿qué puede salir mal al extrapolar una forma impuesta desde el primer tercio de los datos? ¿Para qué par de preguntas usaría cada herramienta (EAC y logística), y qué tercera fuente desempata?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
BAC, PD = 900.0, 18
t = np.array(meses, dtype=float)
ev = np.array(EV, dtype=float)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
CPI = EV[-1] / AC[-1]
SPI = EV[-1] / PV[-1]
EAC = BAC / CPI
dur_spi = PD / SPI
Markdown(f'''**Respuesta:** CPI = {EV[-1]}/{AC[-1]} = **{CPI:.3f}** y SPI = {EV[-1]}/{PV[-1]} = **{SPI:.3f}**: el proyecto va caro y lento. Pronósticos clásicos: EAC = {BAC:.0f}/{CPI:.3f} = **{EAC:.0f} k€** y duración ≈ {PD}/{SPI:.3f} = **{dur_spi:.1f} meses**. (El pronóstico de plazo por SPI es tosco — ya se vio con el *earned schedule* —, pero en el mes 7 de 18, con la curva de PV aún empinada, todavía es orientativo.)''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
def logistica(t, k, t0):
    return BAC / (1 + np.exp(-k * (t - t0)))

(k_fit, t0_fit), _ = curve_fit(logistica, t, ev, p0=[0.3, 10.0])
t_fin_99 = t0_fit + np.log(0.99 / 0.01) / k_fit

#| fig-cap: "La logística ajustada a los 7 meses de EV"
#| label: fig-logistica
tt = np.linspace(0, 26, 200)
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.plot(t, ev, 'o', label='EV observado')
ax.plot(meses, PV, 's--', color='gray', alpha=0.6, label='PV (plan)')
ax.plot(tt, logistica(tt, k_fit, t0_fit), '-', label=f'logística ajustada (k={k_fit:.3f}, t₀={t0_fit:.1f})')
ax.axhline(BAC, color='k', linewidth=0.8)
ax.axhline(0.99 * BAC, color='red', linestyle=':', linewidth=0.8)
ax.axvline(t_fin_99, color='red', linestyle='--', label=f'99 % del BAC: mes {t_fin_99:.1f}')
ax.set_xlabel('mes'); ax.set_ylabel('k€ acumulados'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
Markdown(f'''**Respuesta:** el ajuste da k = **{k_fit:.3f}** (la «velocidad» de la S) y t₀ = **{t0_fit:.1f}** (su punto de inflexión: el mes de máximo ritmo). La curva alcanza el 99 % del BAC en el mes **{t_fin_99:.1f}** — esa es la fecha de fin que «ven» los datos si el proyecto sigue la forma de S que trae. (Nótese el detalle técnico: se fija el BAC y se ajustan solo k y t₀; dejar libre la asíntota con un tercio de los datos produce ajustes absurdos — la asíntota es información del alcance, no de la serie.)''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
Markdown(f'''**Respuesta:** el SPI pronostica ≈ {dur_spi:.1f} meses y la logística ≈ **{t_fin_99:.1f}**. Difieren porque suponen futuros distintos: el pronóstico por SPI asume que el proyecto mantendrá **la misma proporción de retraso** acumulada hasta hoy (una regla de tres sobre el plan); la logística asume que el proyecto seguirá **su propia forma de S** — acelerará hasta el punto de inflexión (t₀ ≈ {t0_fit:.1f}, todavía por delante) y decaerá después, como decaen todos: integraciones, pruebas y cierres rinden menos k€/mes que el desarrollo central. Por eso la curva suele ser más pesimista que la regla de tres en la primera mitad: ya sabe que el final es lento. Cuál creer no se decide por simpatía: se decide mirando **qué supuesto describe mejor lo que queda** — y lo que queda de un ERP (integración, migración, arranque) se parece más a la cola perezosa de la S que a un ritmo proporcional.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta — la crítica:** extrapolar una forma impuesta desde el primer tercio tiene tres riesgos: (1) **la forma es una hipótesis**, no un hecho — si el proyecto cambia de naturaleza (se añade alcance, se refuerza el equipo, se paraliza), la S vieja no sabe nada de eso: la curva solo extrapola inercia; (2) **pocos datos, parámetros sensibles** — con 7 puntos, t₀ y k tienen bandas de confianza anchas, y la fecha del 99 % (que vive en la cola, donde la curva es plana) hereda esa anchura multiplicada: la fecha ajustada merece intervalo, no decimales; (3) la curva mezcla coste y avance en una sola serie: no distingue «producimos menos» de «medimos tarde».
#
# **El reparto de papeles:** el **EAC del valor ganado** responde a la pregunta de **coste** («¿a cuánto saldrá el trabajo?» — extrapola eficiencia unitaria, {CPI:.2f} € de valor por euro); la **curva** responde a la de **ritmo** («¿cuándo se acaba?» — extrapola la forma del flujo). Cuando discrepan entre sí o con el plan, la **tercera fuente que desempata es la red**: re-estimar el trabajo restante actividad a actividad (como en el rescate del Creativo 09). Estadística de la serie para avisar pronto y barato; la red para decidir. Una curva S que se tuerce no dice qué pasa — dice **dónde mirar**.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Al ajustar una logística al EV acumulado conviene fijar la asíntota en el BAC porque…', ['la asíntota es información del alcance, no de la serie: dejarla libre con pocos datos da ajustes absurdos', 'así el ajuste converge más rápido', 'el BAC es el percentil 99', 'la logística lo exige matemáticamente'],
     'Lo que se sabe se impone; lo que no se sabe se ajusta.'),
    ('El pronóstico de fin por curva S suele ser más pesimista que la regla de tres del SPI porque…', ['incorpora que el tramo final de los proyectos rinde menos por mes (la cola de la S)', 'usa menos datos', 'incluye el CPI', 'supone retrasos crecientes'],
     'La S ya sabe que integraciones, pruebas y cierres son lentos.'),
    ('Cuando el EAC y el pronóstico por curva discrepan, el desempate es…', ['re-estimar el trabajo restante sobre la red, actividad a actividad', 'promediar ambos', 'el que dé la cifra más prudente', 'repetir el ajuste con más parámetros'],
     'La estadística avisa; la red decide.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_50.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 50 — la S que predice'))
muestra_test(preguntas_test)
