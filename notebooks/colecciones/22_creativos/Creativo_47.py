# ---
# title: Creativo 47
# subtitle: "dos riesgos no suman dos: el complementario, la causa común y por qué el EMV se suma pero el percentil no"
# coleccion: 22_creativos
# variante: probabilidad-riesgos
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
from itertools import product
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
# El registro de riesgos de un proyecto de **urbanización costera** tiene tres riesgos con impacto en coste (k€):

# %%
#| tbl-cap: "Registro de riesgos"
#| label: tbl-datosEnunciado
riesgos = pd.DataFrame([
#  riesgo, descripcion                              , prob, impacto
    ('R1'  , 'Temporal marítimo daña la escollera'   , 0.30, 60 ),
    ('R2'  , 'Temporal inunda las excavaciones'      , 0.40, 40 ),
    ('R3'  , 'Sobrecoste del suministro de granito'  , 0.20, 50 ),
], columns=['riesgo', 'descripcion', 'prob', 'impacto']).set_index('riesgo')
riesgos

# %% [markdown]
# En el comité, el responsable comercial hace dos cuentas rápidas: *«probabilidad de que pase algo: 30 + 40 + 20 = 90 %; y para la reserva, con el EMV total nos sobra»*. El director técnico añade una inquietud: R1 y R2 **comparten causa** (los dos los dispara el mal tiempo del invierno), aunque el registro los lista como si fueran independientes. En concreto: la probabilidad de un **invierno duro es del 40 %**; con invierno duro, P(R1) = 0,60 y P(R2) = 0,85; con invierno benigno, P(R1) = 0,10 y P(R2) = 0,10 (R3 es independiente del clima).

# %%
pregunta_1 = "1. Suponiendo independencia: calcule bien la probabilidad de que ocurra al menos un riesgo (y por qué «sumar probabilidades» es un error que crece con el tamaño del registro). Compruebe que las probabilidades condicionadas del director técnico son coherentes con las marginales del registro.  "
pregunta_2 = "2. Bajo independencia: enumere los 8 escenarios, obtenga la distribución del impacto total, el EMV y la reserva al percentil 80.  "
pregunta_3 = "3. Con la causa común: re-enumere los escenarios condicionando en el tipo de invierno. Compruebe que el EMV total **no cambia** y calcule la nueva reserva al P80 y la probabilidad del escenario «R1 y R2 a la vez».  "
pregunta_4 = "4. Formule las dos reglas que este ejercicio demuestra (qué se puede sumar y qué no, y qué hace la correlación con las colas), y sus consecuencias prácticas para dimensionar reservas.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
p1, p2, p3 = riesgos['prob']
i1, i2, i3 = riesgos['impacto'].astype(float)
p_duro = 0.40
p1_duro, p2_duro = 0.60, 0.85
p1_ben, p2_ben = 0.10, 0.10

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
p_alguno = 1 - (1 - p1) * (1 - p2) * (1 - p3)
marg_1 = p_duro * p1_duro + (1 - p_duro) * p1_ben
marg_2 = p_duro * p2_duro + (1 - p_duro) * p2_ben
Markdown(f'''**Respuesta:** P(al menos uno) = 1 − P(ninguno) = 1 − {1 - p1:.1f}·{1 - p2:.1f}·{1 - p3:.1f} = **{pct(p_alguno)}**, no el 90 % de la suma. Sumar probabilidades cuenta varias veces los escenarios con coincidencias; con 3 riesgos el error es de {90 - p_alguno * 100:.0f} puntos, y con 15 riesgos la «suma» pasa alegremente del 300 % — el método se delata solo, pero en registros medianos (suma ≈ 80 %) cuela y nadie lo ve.

Coherencia de las condicionadas: P(R1) = {p_duro}·{p1_duro} + {1 - p_duro}·{p1_ben} = **{marg_1:.2f}** ✓ y P(R2) = {p_duro}·{p2_duro} + {1 - p_duro}·{p2_ben} = **{marg_2:.2f}** ✓: el director técnico no ha cambiado las probabilidades del registro, ha explicado **de dónde salen** — la estructura causal estaba escondida dentro de las marginales.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
def distribucion(p1_, p2_, p3_):
    filas = []
    for o1, o2, o3 in product([0, 1], repeat=3):
        prob = (p1_ if o1 else 1 - p1_) * (p2_ if o2 else 1 - p2_) * (p3_ if o3 else 1 - p3_)
        filas.append({'R1': o1, 'R2': o2, 'R3': o3, 'prob': prob, 'impacto': o1 * i1 + o2 * i2 + o3 * i3})
    return pd.DataFrame(filas)

esc_ind = distribucion(p1, p2, p3)
esc_ind_g = esc_ind.groupby('impacto')['prob'].sum().sort_index()
emv_ind = float((esc_ind['prob'] * esc_ind['impacto']).sum())
acum = esc_ind_g.cumsum()
p80_ind = float(acum.index[acum >= 0.80][0])

#| tbl-cap: "Los 8 escenarios bajo independencia"
#| label: tbl-escenariosInd
display(esc_ind.round(4))

#| tbl-cap: "Distribución del impacto total (independencia)"
#| label: tbl-distInd
display(pd.DataFrame({'probabilidad': esc_ind_g.round(4), 'acumulada': acum.round(4)}).T)

# %%
Markdown(f'''**Respuesta:** EMV = {p1}·{i1:.0f} + {p2}·{i2:.0f} + {p3}·{i3:.0f} = **{emv_ind:.0f} k€**; la reserva al percentil 80 es **{p80_ind:.0f} k€** (el menor impacto cuyo acumulado alcanza el 80 %). Obsérvese ya la diferencia entre ambas: la reserva a EMV cubriría el coste **medio** de muchos proyectos como este, pero este proyecto se hace una vez — por eso las reservas serias se fijan a percentil.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
esc_duro = distribucion(p1_duro, p2_duro, p3)
esc_ben = distribucion(p1_ben, p2_ben, p3)
esc_corr = pd.concat([esc_duro.assign(prob=esc_duro['prob'] * p_duro),
                      esc_ben.assign(prob=esc_ben['prob'] * (1 - p_duro))])
esc_corr_g = esc_corr.groupby('impacto')['prob'].sum().sort_index()
emv_corr = float((esc_corr['prob'] * esc_corr['impacto']).sum())
acum_c = esc_corr_g.cumsum()
p80_corr = float(acum_c.index[acum_c >= 0.80][0])
p_ambos_ind = float(p1 * p2)
p_ambos_corr = float(esc_corr[(esc_corr['R1'] == 1) & (esc_corr['R2'] == 1)]['prob'].sum())

#| tbl-cap: "Distribución del impacto total con la causa común"
#| label: tbl-distCorr
display(pd.DataFrame({'probabilidad': esc_corr_g.round(4), 'acumulada': acum_c.round(4)}).T)

# %%
Markdown(f'''**Respuesta:** el EMV sigue siendo **{emv_corr:.0f} k€** — idéntico, porque la esperanza es **lineal**: E[suma] = suma de EMVs, haya la dependencia que haya (las marginales no han cambiado). Lo que cambia es la forma: P(R1 ∧ R2) sube de {p_ambos_ind:.3f} (independencia) a **{p_ambos_corr:.3f}** — el mal invierno los dispara juntos — y la masa de probabilidad se desplaza a los extremos (más «no pasa nada» y más «pasa todo a la vez»). La reserva al P80 pasa de {p80_ind:.0f} a **{p80_corr:.0f} k€**. La media no se ha movido un euro; el percentil sí.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta — las dos reglas:**
#
# 1. **Lo que se suma:** los EMV, siempre — la linealidad de la esperanza no pide independencia. Las **probabilidades no se suman** (se componen por el complementario) y los **percentiles tampoco** (ni bajo independencia).
# 2. **Lo que hace la correlación:** no toca la media; **engorda las colas**. Los riesgos con causa común fallan juntos, y el escenario que arruina proyectos es exactamente ese: el invierno que trae a la vez la escollera y la inundación.
#
# Consecuencias prácticas: (a) una reserva dimensionada por EMV está pensada para una cartera que repite, no para un proyecto que ocurre una vez — las reservas de proyecto se fijan a percentil; (b) el percentil **requiere la estructura de dependencias**, así que el registro de riesgos debe anotar las causas comunes (clima, un mismo proveedor, un mismo permiso) y no solo las marginales; (c) tratar como independientes riesgos correlacionados infrareserva precisamente contra el escenario más peligroso — la lista de riesgos puede estar perfecta marginal a marginal y la reserva, mal calculada. El EMV responde «¿cuánto costará esto en promedio?»; el percentil responde «¿cuánto necesito para dormir?» — y las dependencias solo le importan a la segunda pregunta, que es la que importa.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('La probabilidad de que ocurra al menos uno de varios riesgos independientes es…', ['1 menos el producto de los complementarios', 'la suma de las probabilidades', 'la mayor de las probabilidades', 'el producto de las probabilidades'],
     'Sumar cuenta dos veces las coincidencias; con registros grandes supera el 100 %.'),
    ('Ante riesgos con causa común, el EMV total…', ['no cambia: la esperanza es lineal con o sin independencia', 'aumenta con la correlación', 'disminuye', 'solo se puede obtener por simulación'],
     'La correlación no toca la media; toca la forma.'),
    ('La correlación positiva entre riesgos afecta a la reserva porque…', ['engorda las colas: el percentil sube aunque la media no se mueva', 'aumenta el EMV', 'reduce la probabilidad de que no pase nada… y por eso baja el percentil', 'hace inválido el registro'],
     'Fallan juntos: más masa en «pasa todo a la vez», que es contra lo que se reserva.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_47.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 47 — dos riesgos no suman dos'))
muestra_test(preguntas_test)
