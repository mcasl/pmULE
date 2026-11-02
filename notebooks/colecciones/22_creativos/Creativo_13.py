# ---
# title: Creativo 13
# subtitle: "tres ofertas, tres calendarios: el barato, el rápido y el de las penalizaciones, con agosto por medio"
# coleccion: 22_creativos
# variante: ofertas-calendario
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
                   pinta_tikz, tanto_por_uno, muestra_test,
                   plural, lista_y, ordena_ruta, limpia_tabla)

GANTT_PARAMS = dict(arrows=True)


# %%
# Funciones auxiliares
def criticas_txt(proyecto, duraciones):
    cal = proyecto.calendar(duraciones)
    return ' / '.join('–'.join(ordena_ruta(list(r), cal)) for r in proyecto.critical_path(duraciones).values())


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
# Para la **reforma integral de un obrador de panadería industrial** hay tres ofertas. Las tres ejecutan las mismas actividades con las mismas prelaciones; cambian las duraciones (semanas de trabajo), el precio y las condiciones:

# %%
#| tbl-cap: "Actividades y duraciones ofertadas por cada contratista"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                    , predecessor, Lento, Rapido, Medio
    ('A'     , 'Desmontajes y previos'       , '---'      , 3    , 2     , 3    ),
    ('B'     , 'Obra civil e instalaciones'  , 'A'        , 8    , 6     , 7    ),
    ('C'     , 'Montaje de la maquinaria'    , 'B'        , 6    , 5     , 5    ),
    ('D'     , 'Pruebas y legalización'      , 'C'        , 3    , 3     , 3    ),
], columns=['activity', 'descripcion', 'predecessor', 'Lento', 'Rapido', 'Medio']).set_index('activity')
datos_enunciado

# %%
#| tbl-cap: "Precio y condiciones de cada oferta"
#| label: tbl-condiciones
condiciones = pd.DataFrame({
    'precio (k€)': [410, 455, 430],
    'condiciones': ['sin más condiciones',
                    'sin más condiciones',
                    'se compromete a terminar el 24-09-2027: penalización de 3 k€/semana si acaba después y prima de 3 k€/semana si acaba antes'],
}, index=['Lento', 'Rapido', 'Medio'])
condiciones

# %% [markdown]
# La obra empieza el **lunes 3 de mayo de 2027**. El obrador cierra por vacaciones las **2 semanas centrales de agosto** (del 9 al 22 de agosto de 2027): no se trabaja y no cuentan como semanas de obra. Cada semana natural que el obrador reformado **no** está produciendo cuesta a la propiedad **12 k€** de margen (es decir: cada semana natural de diferencia con la oferta que antes termine vale 12 k€).

# %%
pregunta_1 = "1. Calcule, para cada oferta, la duración de la obra en semanas de trabajo y la **fecha de calendario** en que termina, saltando el cierre de agosto. ¿A cuál de las tres le cuesta más caro el cierre?  "
pregunta_2 = "2. Calcule el coste total de cada oferta para la propiedad: precio + coste de oportunidad (12 k€ por semana natural de diferencia con la más rápida) + penalización o prima del contratista Medio respecto a su fecha comprometida.  "
pregunta_3 = "3. ¿Qué oferta conviene? ¿Cambiaría la respuesta si el margen perdido fuera de 4 k€/semana en vez de 12? Calcule el margen semanal para el que Lento y Rápido empatan.  "
pregunta_4 = "4. ¿Por qué la comparación 'precio contra precio' (la del sobre) y la comparación 'semanas contra semanas' (la del cronograma) dan las dos un ganador equivocado? ¿Qué convierte las semanas en euros en este problema?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
margen = 12
inicio = pd.Timestamp('2027-05-03')
paron_inicio, paron_fin = pd.Timestamp('2027-08-09'), pd.Timestamp('2027-08-22')
fecha_comprometida_M = pd.Timestamp('2027-09-24')
pen_prima_M = 3
ofertas = ['Lento', 'Rapido', 'Medio']
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()

def fecha_fin_semana(n_semanas):
    '''Viernes de la n-ésima semana trabajada desde el inicio, saltando el cierre de agosto.'''
    lunes, trabajadas = inicio, 0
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
#| fig-cap: "Gantt de la oferta del contratista Medio (en semanas de trabajo)"
#| label: fig-ganttMedio
_d = datos_proyecto.copy(); _d['duration'] = _d['Medio']
_g, _dibujo = proyecto.gantt(_d, 'duration', holguras=True, tikz=True, params=dict(inner_text=None, **GANTT_PARAMS))
pinta_tikz(_dibujo)

# %%
#| tbl-cap: "Duración y fecha de fin de cada oferta"
#| label: tbl-fechas
dur = {o: int(proyecto.duration(datos_proyecto[o])) for o in ofertas}
fin = {o: fecha_fin_semana(dur[o]) for o in ofertas}
fin_sin_paron = {o: inicio + pd.Timedelta(weeks=dur[o] - 1, days=4) for o in ofertas}
tabla_fechas = pd.DataFrame({o: {'semanas de trabajo': dur[o],
                                 'fin sin contar el cierre': fin_sin_paron[o].strftime('%d-%m-%Y'),
                                 'fin real (con el cierre de agosto)': fin[o].strftime('%d-%m-%Y'),
                                 'semanas naturales perdidas en el cierre': int((fin[o] - fin_sin_paron[o]).days / 7)} for o in ofertas}).T
display(tabla_fechas)

# %%
Markdown(f'''**Respuesta:** {'; '.join(f"{o}: {dur[o]} semanas de trabajo, termina el {fin[o].strftime('%d-%m-%Y')}" for o in ofertas)}. {'Todas cruzan el cierre' if all(int((fin[o] - fin_sin_paron[o]).days / 7) > 0 for o in ofertas) else 'No todas cruzan el cierre'}: el cierre le cuesta igual (2 semanas naturales) a quien lo cruza, pero **a quien termina antes de agosto no le costaría nada** — por eso las semanas de trabajo que separan a las ofertas no se traducen linealmente en fechas.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
mas_rapida = min(ofertas, key=lambda o: fin[o])
semanas_dif = {o: int((fin[o] - fin[mas_rapida]).days / 7) for o in ofertas}
ajuste_M = pen_prima_M * int(np.ceil((fin['Medio'] - fecha_comprometida_M).days / 7)) if fin['Medio'] > fecha_comprometida_M \
    else -pen_prima_M * int((fecha_comprometida_M - fin['Medio']).days / 7)

#| tbl-cap: "Coste total de cada oferta para la propiedad"
#| label: tbl-costeTotal
coste_total = pd.DataFrame({o: {'precio (k€)': float(condiciones.loc[o, 'precio (k€)']),
                                'semanas naturales tras la más rápida': semanas_dif[o],
                                'coste de oportunidad (k€)': semanas_dif[o] * margen,
                                'penalización (+) / prima (−) de Medio (k€)': float(ajuste_M) if o == 'Medio' else 0.0,
                                'coste total (k€)': float(condiciones.loc[o, 'precio (k€)']) + semanas_dif[o] * margen
                                                    + (ajuste_M if o == 'Medio' else 0.0)} for o in ofertas}).T
display(coste_total)

# %%
Markdown(f'''El contratista Medio termina el {fin['Medio'].strftime('%d-%m-%Y')} frente a su compromiso del {fecha_comprometida_M.strftime('%d-%m-%Y')}: {'paga penalización' if ajuste_M > 0 else 'cobra la prima'} de {abs(ajuste_M):g} k€ (que para la propiedad es {'un ingreso' if ajuste_M < 0 else 'un descuento… que no compensa el margen perdido'}).

**Respuesta:** los costes totales son {'; '.join(f"{o}: {coste_total.loc[o, 'coste total (k€)']:.0f} k€" for o in ofertas)}.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
ganadora = coste_total['coste total (k€)'].idxmin()
margen_alt = 4
coste_alt = {o: float(condiciones.loc[o, 'precio (k€)']) + semanas_dif[o] * margen_alt + (ajuste_M if o == 'Medio' else 0.0) for o in ofertas}
ganadora_alt = min(coste_alt, key=coste_alt.get)
# Empate Lento–Rápido: precio_L + m·dif_L = precio_R + m·dif_R
m_empate = (float(condiciones.loc['Rapido', 'precio (k€)']) - float(condiciones.loc['Lento', 'precio (k€)'])) / (semanas_dif['Lento'] - semanas_dif['Rapido'])

Markdown(f'''**Respuesta:** con 12 k€/semana conviene **{ganadora}** ({coste_total.loc[ganadora, 'coste total (k€)']:.0f} k€). Con 4 k€/semana los costes serían {'; '.join(f"{o}: {coste_alt[o]:.0f}" for o in ofertas)} y convendría **{ganadora_alt}**: la respuesta depende de cuánto vale el tiempo de la propiedad, no solo de las ofertas. Lento y Rápido empatan cuando el margen semanal vale ({condiciones.loc['Rapido', 'precio (k€)']:.0f} − {condiciones.loc['Lento', 'precio (k€)']:.0f}) / ({semanas_dif['Lento']} − {semanas_dif['Rapido']}) = **{m_empate:.2f} k€/semana**: por encima, el tiempo manda; por debajo, el precio.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta:** la comparación de sobres elige al Lento (410 es el menor precio) y la de cronogramas elige al Rápido (menos semanas), y las dos se equivocan porque comparan **magnitudes truncadas**: el precio ignora lo que cuesta esperar y las semanas ignoran lo que cuesta correr. Lo que convierte semanas en euros son **dos tipos de cambio** que no están en ninguna oferta: el **margen que pierde la propiedad** por semana natural sin producir (12 k€, un dato del negocio, no de la obra) y el **calendario real** (el cierre de agosto hace que una semana de trabajo de más pueda costar tres naturales). La oferta óptima solo aparece cuando las tres columnas —precio, red y calendario— se expresan en la misma unidad. Es la misma lección del valor del dinero en el tiempo, pero al revés: aquí es el valor del tiempo en dinero.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Una semana de trabajo perdida justo antes de un cierre de 2 semanas desplaza la entrega…', ['tres semanas naturales', 'una semana natural', 'dos semanas naturales', 'depende de la holgura total'],
     'La semana de trabajo cae al otro lado del cierre y arrastra las dos del parón.'),
    ('Para comparar ofertas con plazos distintos hace falta…', ['el valor del tiempo para la propiedad (margen por semana) y el calendario real', 'solo los precios, que es lo que se firma', 'solo las duraciones, que es lo objetivo', 'la media de precio y plazo normalizados'],
     'Sin el tipo de cambio semanas→euros y sin el calendario, ambas comparaciones parciales engañan.'),
    ('La prima o penalización que un contratista asocia a su fecha comprometida…', ['se suma al coste total de su oferta, pero no sustituye el coste de oportunidad de la propiedad', 'sustituye al coste de oportunidad', 'solo importa si el contratista llega tarde', 'es irrelevante para la comparación'],
     'Son flujos distintos: lo que el contratista paga o cobra y lo que la propiedad deja de ganar.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_13.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 13 — tres ofertas, tres calendarios'))
muestra_test(preguntas_test)
