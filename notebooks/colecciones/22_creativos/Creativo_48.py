# ---
# title: Creativo 48
# subtitle: "el seguro o la reserva: cuando el EMV dice no asegures y la supervivencia dice otra cosa"
# coleccion: 22_creativos
# variante: seguro-supervivencia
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
# Una **ingeniería de 12 personas** ejecuta un proyecto llave en mano de **390 k€** de presupuesto para un cliente industrial. El análisis de riesgos identifica uno catastrófico: un **fallo en el izado del equipo principal** (una sola maniobra, subcontratada) que, si ocurre, destruye el equipo y cuesta **500 k€** reponerlo y rehacer la obra. Probabilidad estimada: **2 %**.
#
# La aseguradora ofrece dos pólizas para la maniobra:
#
# - **Póliza completa:** cubre los 500 k€. Prima: **15 k€**.
# - **Póliza con franquicia:** cubre todo lo que exceda de **100 k€** (la empresa paga los primeros 100). Prima: **12 k€**.
#
# La tesorería de la empresa puede absorber un golpe de **hasta 150 k€**; por encima, no hay crédito que la salve: **concurso de acreedores**. El director financiero hace la cuenta del EMV: «2 % de 500 son 10 k€; la prima de 15 es cara: autoaseguramos».

# %%
pregunta_1 = "1. Haga la cuenta del director financiero: EMV de autoasegurar, de la póliza completa y de la de franquicia. ¿Qué dice el criterio del valor esperado?  "
pregunta_2 = "2. Añada la restricción de supervivencia (un golpe > 150 k€ liquida la empresa): ¿qué alternativas son admisibles? ¿Por qué el EMV no es el criterio adecuado aquí?  "
pregunta_3 = "3. Entre las admisibles, elija por coste esperado y justifique la arquitectura del resultado: ¿qué parte del riesgo se retiene y cuál se transfiere, y por qué esa partición es la racional?  "
pregunta_4 = "4. ¿Cómo cambiaría la decisión si el mismo proyecto lo ejecutara una constructora con 60 proyectos al año y espaldas para absorber 500 k€? Formule la regla general: ¿de qué depende la prima máxima racional que un agente debe aceptar pagar?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
p, impacto = 0.02, 500.0
prima_completa, prima_franq, franquicia = 15.0, 12.0, 100.0
umbral_ruina = 150.0

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Coste esperado de cada alternativa (k€)"
#| label: tbl-emv
alternativas = pd.DataFrame([
    ('autoasegurar', 0.0, p * impacto, p * impacto, impacto),
    ('póliza completa', prima_completa, 0.0, prima_completa, 0.0),
    ('póliza con franquicia', prima_franq, p * franquicia, prima_franq + p * franquicia, franquicia),
], columns=['alternativa', 'prima (k€)', 'pérdida esperada retenida (k€)', 'coste esperado total (k€)', 'golpe máximo (k€)']).set_index('alternativa')
display(alternativas)

# %%
Markdown(f'''**Respuesta:** autoasegurar cuesta {p:.0%}·{impacto:.0f} = **{p * impacto:.0f} k€** esperados; la póliza completa, **{prima_completa:.0f}** ciertos; la franquicia, {prima_franq:.0f} + {p:.0%}·{franquicia:.0f} = **{prima_franq + p * franquicia:.0f}**. Por EMV gana {'**autoasegurar**' if p * impacto < min(prima_completa, prima_franq + p * franquicia) else 'otra'} — toda prima lleva dentro los gastos y el beneficio del asegurador, así que **siempre** es «cara» contra el EMV: si no lo fuera, la aseguradora quebraría. El director financiero ha hecho bien una cuenta que no es la relevante.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
alternativas['¿golpe máximo ≤ 150?'] = np.where(alternativas['golpe máximo (k€)'] <= umbral_ruina, '✓ admisible', '✗ ruina posible')
display(alternativas[['coste esperado total (k€)', 'golpe máximo (k€)', '¿golpe máximo ≤ 150?']])

# %%
Markdown(f'''**Respuesta:** autoasegurar deja un golpe posible de {impacto:.0f} k€ &gt; {umbral_ruina:.0f}: **inadmisible**; las dos pólizas acotan el golpe ({0:.0f} y {franquicia:.0f}) y son admisibles. El EMV no es el criterio porque **presupone poder promediar**: es la cuenta correcta para quien juega la apuesta muchas veces y cobra la media. Esta empresa juega el izado **una vez**, y en la rama del 2 % no hay «media» que valga: no hay empresa. Cuando una rama contiene la ruina, el proceso no es ergódico para el agente — el promedio de los mundos posibles no le sirve a quien solo vive en uno. Primero se filtra por supervivencia; el EMV ordena **después**, entre lo admisible.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
admisibles = alternativas[alternativas['golpe máximo (k€)'] <= umbral_ruina]
mejor = admisibles['coste esperado total (k€)'].idxmin()
Markdown(f'''**Respuesta:** entre las admisibles gana la **{mejor}** ({admisibles['coste esperado total (k€)'].min():.0f} k€ frente a {admisibles['coste esperado total (k€)'].max():.0f}). Y la arquitectura no es casual: la franquicia **retiene el cuerpo del riesgo** (los primeros {franquicia:.0f} k€, que la empresa puede absorber y que es caro transferir, porque es la zona donde la aseguradora carga más margen proporcional) y **transfiere la cola** (lo que mata). Es la regla general de todo programa de seguros bien hecho: *retener lo frecuente y absorbible, transferir lo raro y letal* — pagar prima solo por la parte de la distribución que uno no puede permitirse. Asegurar el cuerpo es regalar margen; retener la cola es apostarse la empresa.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
Markdown(f'''**Respuesta:** para una constructora con 60 maniobras al año y balance para absorber {impacto:.0f} k€, el golpe no cruza ningún umbral de ruina: **todas** las alternativas son admisibles y el filtro de supervivencia no muerde. Ahí sí manda el EMV — autoasegura (coste esperado {p * impacto:.0f} contra {prima_completa:.0f}), porque su cartera de maniobras es, de hecho, su propia aseguradora: la ley de los grandes números trabaja para ella y las primas ajenas le cobran por un servicio que ya se presta sola. (Es la misma lógica por la que las grandes flotas no aseguran a todo riesgo sus camiones y el Estado no asegura sus edificios.)

La regla general: la prima máxima racional = **pérdida esperada transferida + valor de evitar las ramas inadmisibles**, y ese segundo sumando depende del agente, no del riesgo: vale mucho para quien se juega la existencia ({prima_completa - p * impacto:.0f} k€ de «sobreprima» eran baratos para la ingeniería), y vale cero para quien puede promediar. Dos agentes racionales, el mismo riesgo, decisiones opuestas — por eso el seguro existe: es un comercio entre quien no puede promediar y quien sí.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Toda prima de seguro es mayor que el EMV del riesgo cubierto porque…', ['incluye los gastos y el margen del asegurador: si no, la aseguradora quebraría', 'las aseguradoras sobreestiman las probabilidades', 'el EMV no incluye el impacto', 'la ley lo exige'],
     'Comparar prima contra EMV y concluir «cara» es no entender qué se está comprando.'),
    ('El criterio del valor esperado deja de ser adecuado cuando…', ['alguna rama contiene una pérdida que el agente no puede sobrevivir', 'las probabilidades son pequeñas', 'hay más de dos alternativas', 'el riesgo está asegurado'],
     'El promedio solo sirve a quien puede repetir la apuesta; primero se filtra por supervivencia.'),
    ('La arquitectura racional de un seguro con franquicia es…', ['retener lo frecuente y absorbible, transferir lo raro y letal', 'transferir todo el riesgo posible', 'retener todo y provisionar el EMV', 'asegurar solo lo probable'],
     'Se paga prima únicamente por la parte de la distribución que no se puede permitir.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_48.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 48 — el seguro o la reserva'))
muestra_test(preguntas_test)
