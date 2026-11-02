# ---
# title: Creativo 23
# subtitle: "la ley de Brooks: ¿hasta qué semana sirve de algo meter gente? Formación, rampa y el punto de no retorno"
# coleccion: 22_creativos
# variante: brooks-refuerzos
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
# La fase de **desarrollo del software de control** de un proyecto tiene **40 persona-semanas** de trabajo restante y un equipo de **4 personas**: a ritmo constante, 10 semanas. El plazo interno es la **semana 9**, así que el director propone lo de siempre: «metemos gente».
#
# El modelo de incorporación, pactado con el equipo, es este:
#
# - **Formación (2 primeras semanas de cada nuevo):** el nuevo rinde al **25 %**, y además un veterano le dedica **media jornada** (el equipo veterano pierde 0,5 personas por cada nuevo en formación).
# - **Rampa (semanas 3 y 4 del nuevo):** rinde al **75 %**, ya sin consumir veteranos.
# - **A partir de su 5ª semana:** rinde al 100 %.
#
# Se pueden incorporar hasta 3 personas, en la semana que se decida.

# %%
pregunta_1 = "1. Escriba la capacidad semanal del equipo (personas-equivalentes) cuando se incorporan k nuevos en la semana t, y calcule la semana de fin sin refuerzos.  "
pregunta_2 = "2. Si se incorporan 2 personas ya (semana 1): tabule la capacidad semana a semana y calcule la nueva fecha de fin. ¿Se llega a la semana 9?  "
pregunta_3 = "3. El retraso no suele verse hasta que es evidente: calcule la fecha de fin si las mismas 2 personas se incorporan en la semana 5, y en la semana 9. ¿En qué caso incorporar gente *retrasa* el proyecto respecto a no hacer nada?  "
pregunta_4 = "4. Trace la fecha de fin en función de la semana de incorporación (para k = 2) y determine la **última semana útil** de incorporación. Enuncie la ley de Brooks en versión cuantitativa: ¿qué dos costes del nuevo explican el fenómeno y cuál pesa más al final?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
W, n0 = 40.0, 4
plazo = 9

def capacidad_semana(s, k, t_inc):
    '''Personas-equivalentes en la semana s si k nuevos se incorporan al principio de la semana t_inc.'''
    if k == 0 or s < t_inc:
        return float(n0)
    edad = s - t_inc + 1          # semana de vida del nuevo
    if edad <= 2:
        return n0 - 0.5 * k + 0.25 * k
    if edad <= 4:
        return n0 + 0.75 * k
    return float(n0 + k)

def fin(k, t_inc, trabajo=W):
    '''Semana (fraccionaria) en que se completa el trabajo.'''
    hecho, s = 0.0, 0
    while hecho < trabajo - 1e-9:
        s += 1
        c = capacidad_semana(s, k, t_inc)
        if hecho + c >= trabajo:
            return s - 1 + (trabajo - hecho) / c
        hecho += c
    return float(s)

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
Markdown(f'''La capacidad semanal con k nuevos incorporados en la semana t es:

- antes de t: **{n0:.0f}** (el equipo veterano);
- semanas t y t+1 (formación): {n0:.0f} − 0,5·k (mentores) + 0,25·k (nuevos) = **{n0:.0f} − 0,25·k** — ¡incorporar gente *reduce* la capacidad al principio!;
- semanas t+2 y t+3 (rampa): **{n0:.0f} + 0,75·k**;
- después: **{n0:.0f} + k**.

**Respuesta:** sin refuerzos, fin = {W:.0f}/{n0:.0f} = **semana {fin(0, 1):.0f}** ({plazo} era el objetivo: falta una semana).''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
k, t1 = 2, 1
fin_t1 = fin(k, t1)
tabla = pd.DataFrame({f'semana {s}': {'capacidad': capacidad_semana(s, k, t1)} for s in range(1, 10)}).T
tabla['acumulado'] = tabla['capacidad'].cumsum()
display(tabla.T)

# %%
Markdown(f'''**Respuesta:** incorporando 2 personas en la semana 1, el trabajo se completa en la **semana {fin_t1:.1f}**: {'se llega' if fin_t1 <= plazo else 'no se llega'} al objetivo de la semana {plazo}. El peaje de la formación (dos semanas a {capacidad_semana(1, k, t1):.1f} en vez de {n0:.0f}) se recupera con creces porque quedan muchas semanas de rendimiento pleno por delante.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
fin_t5, fin_t9 = fin(k, 5), fin(k, 9)
fin_0 = fin(0, 1)
Markdown(f'''- Incorporando en la semana 5: fin en la **semana {fin_t5:.2f}**.
- Incorporando en la semana 9: fin en la **semana {fin_t9:.2f}**, frente a **{fin_0:.0f}** sin tocar nada.

**Respuesta:** incorporar en la semana 9 **retrasa el proyecto** ({fin_t9:.2f} &gt; {fin_0:.0f}): las dos semanas de formación caen justo al final, cuando el proyecto vive de sus últimas semanas de capacidad, y los nuevos alcanzarían el rendimiento pleno **cuando ya no queda trabajo que hacer**. El refuerzo tardío paga el peaje entero y no cobra el premio: eso es exactamente «añadir personas a un proyecto retrasado lo retrasa más».''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
#| fig-cap: "Fecha de fin según la semana de incorporación de 2 personas"
#| label: fig-brooks
semanas_inc = list(range(1, 10))
fines = [fin(k, t) for t in semanas_inc]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(semanas_inc, fines, 'o-', label='fin con +2 personas')
ax.axhline(fin_0, color='gray', linestyle='--', label='fin sin refuerzo (10)')
ax.axhline(plazo, color='red', linestyle=':', label='objetivo (9)')
ax.set_xlabel('semana de incorporación'); ax.set_ylabel('semana de fin')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %%
utiles = [t for t, f in zip(semanas_inc, fines) if f < fin_0 - 1e-9]
ultima_util = max(utiles) if utiles else None
tabla_fines = pd.DataFrame({'semana de incorporación': semanas_inc, 'semana de fin': [round(f, 2) for f in fines]}).set_index('semana de incorporación')
display(tabla_fines.T)

# %%
Markdown(f'''**Respuesta:** la última semana de incorporación que todavía **adelanta** el fin es la **semana {ultima_util}**; a partir de ahí el refuerzo es neutro o contraproducente. La versión cuantitativa de la ley de Brooks que muestra la curva: un incorporado tiene **dos costes** — el **peaje fijo** de formación (aquí, 2 semanas en las que además resta mentores: capacidad {n0:.0f} − 0,25·k &lt; {n0:.0f}) y el **premio diferido** de su rendimiento pleno, que solo se cobra en las semanas que queden después de la rampa. El que pesa al final es el segundo: el peaje es constante, pero el premio se encoge con cada semana que pasa, hasta que no alcanza a pagar el peaje. Por eso la pregunta correcta nunca es «¿metemos gente?» sino «**¿a cuántas semanas del final estamos?**» — y por eso los refuerzos se deciden pronto o no se deciden.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Durante la formación de los nuevos, la capacidad del equipo…', ['baja respecto a no haber contratado: los mentores pierden más de lo que los nuevos aportan', 'se mantiene: los nuevos compensan a los mentores', 'sube un 25 %', 'sube proporcionalmente a k'],
     'Peaje inicial: 0,5 de veterano por cada 0,25 de nuevo.'),
    ('Incorporar gente a un proyecto deja de ser útil cuando…', ['las semanas restantes no bastan para que el rendimiento pleno pague el peaje de formación', 'el equipo supera las 8 personas', 'el retraso es mayor que la formación', 'los nuevos no son expertos'],
     'El peaje es fijo; el premio se cobra en las semanas que quedan, y se encoge con cada semana.'),
    ('La ley de Brooks («añadir personas a un proyecto retrasado lo retrasa más») se cumple…', ['para incorporaciones tardías: el mismo refuerzo, hecho pronto, sí adelanta', 'siempre: nunca conviene reforzar', 'solo en proyectos de software', 'cuando los nuevos rinden menos del 50 %'],
     'No es una maldición sino una cuenta: la curva fin(t) la dibuja.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_23.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 23 — la ley de Brooks'))
muestra_test(preguntas_test)
