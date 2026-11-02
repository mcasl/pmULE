# ---
# title: Creativo 27
# subtitle: "el piloto: opciones reales — por qué a veces conviene empezar más tarde para decidir mejor"
# coleccion: 22_creativos
# variante: opciones-reales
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
# Para climatizar su nueva planta, una empresa debe elegir tecnología:
#
# - **Tecnología A (geotermia, innovadora):** inversión de **300 k€**. Su rendimiento depende del terreno: con probabilidad **0,6** el campo de sondas rinde bien y el valor presente de los ahorros es de **480 k€**; con probabilidad **0,4** rinde mal y los ahorros valen solo **150 k€**.
# - **Tecnología B (convencional):** inversión de **220 k€** y ahorros seguros de **260 k€** en valor presente.
#
# Existe una tercera vía: un **piloto geotérmico** (perforar y ensayar dos sondas) que cuesta **25 k€**, dura un trimestre y revela con certeza cómo rendirá A. Decidir después del piloto retrasa la inversión elegida un trimestre, lo que (por actualización de los ahorros) resta **10 k€** de valor presente a cualquiera de las dos tecnologías. Todos los valores están ya en euros de hoy.

# %%
pregunta_1 = "1. Sin piloto: calcule el VAN esperado de desplegar A directamente y el de B. ¿Qué haría un decisor por valor esperado?  "
pregunta_2 = "2. Con piloto: dibuje el árbol de decisión (piloto → resultado → elegir A, B o abandonar) y calcule su VAN esperado.  "
pregunta_3 = "3. Calcule el **valor de la opción** que crea el piloto y el precio máximo que valdría la pena pagar por él. ¿De dónde sale exactamente ese valor?  "
pregunta_4 = "4. ¿Qué pasa con el valor del piloto si, una vez perforadas las sondas del piloto, la empresa quedara comprometida a desplegar A pase lo que pase (por contrato con el perforista)? Calcule y extraiga la regla: ¿qué convierte información en valor?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
p_bien = 0.6
inv_A, ahorro_bien, ahorro_mal = 300, 480, 150
inv_B, ahorro_B = 220, 260
coste_piloto, retraso_vp = 25, 10

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
van_A = p_bien * (ahorro_bien - inv_A) + (1 - p_bien) * (ahorro_mal - inv_A)
van_B = ahorro_B - inv_B
Markdown(f'''- VAN(A directo) = {p_bien}·({ahorro_bien} − {inv_A}) + {1 - p_bien}·({ahorro_mal} − {inv_A}) = {p_bien}·{ahorro_bien - inv_A} + {1 - p_bien}·({ahorro_mal - inv_A}) = **{van_A:.0f} k€**.
- VAN(B) = {ahorro_B} − {inv_B} = **{van_B:.0f} k€**.

**Respuesta:** por valor esperado, sin más opciones, se despliega **A** ({van_A:.0f} &gt; {van_B:.0f}) — tragándose el 40 % de probabilidad de perder {inv_A - ahorro_mal} k€. Es la decisión correcta *si las únicas alternativas son esas dos*.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
rama_bien = max(ahorro_bien - inv_A, ahorro_B - inv_B, 0) - retraso_vp
elec_bien = ['A', 'B', 'abandonar'][int(np.argmax([ahorro_bien - inv_A, ahorro_B - inv_B, 0]))]
rama_mal = max(ahorro_mal - inv_A, ahorro_B - inv_B, 0) - retraso_vp
elec_mal = ['A', 'B', 'abandonar'][int(np.argmax([ahorro_mal - inv_A, ahorro_B - inv_B, 0]))]
van_piloto = -coste_piloto + p_bien * rama_bien + (1 - p_bien) * rama_mal

#| tbl-cap: "El árbol del piloto"
#| label: tbl-arbol
arbol = pd.DataFrame([
    ('terreno bueno', p_bien, f'A ({ahorro_bien - inv_A}), B ({van_B}), abandonar (0)', elec_bien, rama_bien),
    ('terreno malo', 1 - p_bien, f'A ({ahorro_mal - inv_A}), B ({van_B}), abandonar (0)', elec_mal, rama_mal),
], columns=['resultado del piloto', 'probabilidad', 'alternativas (VAN, antes del retraso)', 'se elige', 'valor de la rama (con −10 de retraso)']).set_index('resultado del piloto')
display(arbol)

# %%
Markdown(f'''**Respuesta:** VAN(piloto) = −{coste_piloto} + {p_bien}·{rama_bien} + {1 - p_bien}·{rama_mal} = **{van_piloto:.0f} k€**. El piloto convierte el «o A o B a ciegas» en «A cuando funciona, {elec_mal} cuando no»: la rama mala deja de costar {inv_A - ahorro_mal} k€ y pasa a valer +{rama_mal} (se instala la convencional, que nunca fue mala, solo menos brillante).''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
valor_opcion = van_piloto - max(van_A, van_B)
precio_max = coste_piloto + valor_opcion
Markdown(f'''**Respuesta:** el valor de la opción es VAN(piloto) − VAN(mejor alternativa a ciegas) = {van_piloto:.0f} − {max(van_A, van_B):.0f} = **{valor_opcion:.0f} k€**, de modo que el piloto valdría la pena hasta un precio de {coste_piloto} + {valor_opcion:.0f} = **{precio_max:.0f} k€**.

¿De dónde sale? Exactamente de **una** casilla: la rama mala, donde la información permite cambiar de caballo (de A a {elec_mal}): sin piloto esa rama vale {ahorro_mal - inv_A} y con piloto vale {rama_mal} (+{rama_mal - (ahorro_mal - inv_A)} de mejora, que ponderada por 0,4 y neta del coste y el retraso da los {valor_opcion:.0f}). En la rama buena el piloto no aporta nada (se habría elegido A igualmente) y de hecho **resta** los 10 k€ del retraso: las opciones reales se pagan con tiempo. Empezar más tarde puede crear valor cuando lo que se compra con la espera es la posibilidad de decidir distinto.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
van_piloto_atado = -coste_piloto - retraso_vp + p_bien * (ahorro_bien - inv_A) + (1 - p_bien) * (ahorro_mal - inv_A)
Markdown(f'''Si tras el piloto hay que desplegar A pase lo que pase, el árbol pierde sus decisiones: VAN = −{coste_piloto} − {retraso_vp} + {p_bien}·{ahorro_bien - inv_A} + {1 - p_bien}·({ahorro_mal - inv_A}) = **{van_piloto_atado:.0f} k€** — peor que desplegar A directamente ({van_A:.0f}), porque se paga el piloto y el retraso **sin poder usar lo aprendido**.

**Respuesta:** lo que convierte información en valor no es saberla, es la **libertad de actuar distinto** según lo sabido (la misma lección del VOI, vista desde las finanzas: una opción vale por el derecho a *no* ejercer). Corolarios de gestión: un piloto sin criterio de parada escrito —qué resultado nos haría cambiar o abandonar— es un gasto, no una opción; y toda cláusula contractual que compromete la decisión antes de conocer el resultado (el «ya que perforamos, seguimos») destruye precisamente el valor que el piloto compraba. Los proyectos no se dividen en fases para repartir el trabajo, sino para **crear puntos de decisión**.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('El valor de un piloto o prototipo procede de…', ['las ramas donde su resultado cambiaría la decisión posterior', 'la reducción de la incertidumbre en todas las ramas', 'su coste, que se recupera con lo aprendido', 'la rama favorable, que confirma la inversión'],
     'Donde se elegiría lo mismo, el piloto solo cuesta tiempo y dinero.'),
    ('Dividir un proyecto en fases con puntos de decisión («gates»)…', ['crea opciones reales: el derecho a continuar, cambiar o abandonar con lo aprendido', 'solo sirve para repartir el presupuesto', 'retrasa el proyecto sin más efecto', 'elimina el riesgo técnico'],
     'Cada gate es una opción; su valor exige poder ejercerla.'),
    ('Comprometerse por contrato a continuar antes de conocer el resultado del piloto…', ['destruye el valor de la opción: se paga la información sin poder usarla', 'es prudente: asegura el precio', 'no afecta al VAN esperado', 'duplica el valor del piloto'],
     'La opción vale por el derecho a no ejercer; atado, el piloto es solo un coste.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_27.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 27 — el piloto'))
muestra_test(preguntas_test)
