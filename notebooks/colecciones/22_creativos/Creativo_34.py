# ---
# title: Creativo 34
# subtitle: "¿de quién es la holgura? El contratista la gastó, el cliente la necesitaba: tres doctrinas, tres liquidaciones"
# coleccion: 22_creativos
# variante: propiedad-holgura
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
# Proyecto de **ampliación de un centro logístico**. Contrato: LD de **5 k€/semana** de retraso imputable al contratista; prolongación de **3 k€/semana** por retrasos imputables al cliente. El plan (duraciones en semanas):

# %%
#| tbl-cap: "Cuadro de datos del enunciado"
#| label: tbl-datosEnunciado
datos_enunciado = pd.DataFrame([
#  activity, descripcion                     , predecessor, duration
    ('A'     , 'Movimiento de tierras'        , '---'      , 3       ),
    ('B'     , 'Cimentación de la marquesina' , 'A'        , 3       ),
    ('C'     , 'Estructura de la nave'        , 'A'        , 6       ),
    ('D'     , 'Montaje de la marquesina'     , 'B'        , 3       ),
    ('E'     , 'Cerramientos de la nave'      , 'C'        , 2       ),
    ('F'     , 'Urbanización y entrega'       , 'D,E'      , 2       ),
], columns=['activity', 'descripcion', 'predecessor', 'duration']).set_index('activity')
datos_enunciado

# %% [markdown]
# El contrato **no dice nada sobre la holgura**. Y pasó esto, por este orden:
#
# 1. **Semanas 4–8:** el contratista tuvo una avería de maquinaria en la cimentación (B): B duró **5 semanas en vez de 3**. Como la cadena B–D llevaba holgura, la entrega no se movió y nadie reclamó nada.
# 2. **Después**, el cliente ordenó un **cambio en la marquesina** (refuerzo para placas solares) que añade **2 semanas a D**. Con la holgura ya consumida por la avería, el cambio movió la entrega **2 semanas**.
#
# El contratista reclama 2 semanas de prolongación (el cambio es del cliente). El cliente se niega: «si no hubieras gastado la holgura con tu avería, mi cambio no habría movido nada».

# %%
pregunta_1 = "1. Calcule el plan: duración, camino crítico y holgura de la cadena B–D.  "
pregunta_2 = "2. Reproduzca la secuencia con la red: (a) tras la avería de B; (b) tras el cambio de D. Verifique quién movió la entrega y cuándo. Calcule también el contrafactual del cliente: ¿qué habría hecho su cambio con la holgura intacta?  "
pregunta_3 = "3. Liquide la disputa bajo las tres doctrinas posibles sobre la holgura: (a) «la holgura es del proyecto» (la usa quien llega primero); (b) «la holgura es del contratista»; (c) «la holgura es del cliente». Tabla: qué paga quién en cada caso.  "
pregunta_4 = "4. Redacte la cláusula de una línea que habría evitado el pleito y calcule cuánto dinero estaba en juego entre la doctrina más favorable y la más desfavorable al contratista. ¿Qué doctrina le parece más razonable y por qué?  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
LD, prol = 5, 3
datos_proyecto = datos_enunciado.copy()
proyecto = PredecessorTable.from_dataframe_of_strings(datos_proyecto, activity='activity', predecessor='predecessor').create_project()
calendario_0 = proyecto.calendar(datos_proyecto['duration'])
dur_0 = int(proyecto.duration(datos_proyecto['duration']))

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| fig-cap: "Grafo PERT del plan"
#| label: fig-pert
proyecto.display_pert_pasos(datos_proyecto['duration'])

# %%
#| tbl-cap: "Calendario y holguras del plan"
#| label: tbl-calendario
display(calendario_0)

# %%
H_BD = int(calendario_0.loc['B', 'H_total'])
Markdown(f'''**Respuesta:** {dur_0} semanas, camino crítico **{criticas_txt(proyecto, datos_proyecto['duration'])}**; la cadena B–D lleva **{plural(H_BD, 'semana')} de holgura total** (compartida: es de la cadena, no de cada actividad).''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
d_averia = datos_proyecto['duration'].copy(); d_averia['B'] = 5
dur_averia = int(proyecto.duration(d_averia))
d_ambos = d_averia.copy(); d_ambos['D'] += 2
dur_ambos = int(proyecto.duration(d_ambos))
d_solo_cambio = datos_proyecto['duration'].copy(); d_solo_cambio['D'] += 2
dur_solo_cambio = int(proyecto.duration(d_solo_cambio))

#| tbl-cap: "La secuencia, recalculada"
#| label: tbl-secuencia
secuencia = pd.DataFrame([
    ('plan', dur_0, '—'),
    ('tras la avería de B (contratista)', dur_averia, f'la holgura de {H_BD} absorbe las 2 semanas: entrega intacta'),
    ('tras el cambio de D (cliente)', dur_ambos, f'sin holgura restante: la entrega se mueve {dur_ambos - dur_averia} semanas'),
    ('contrafactual: solo el cambio, con holgura intacta', dur_solo_cambio, 'la holgura habría absorbido el cambio: entrega intacta'),
], columns=['escenario', 'entrega (semana)', 'comentario']).set_index('escenario')
display(secuencia)

# %%
Markdown(f'''**Respuesta:** la avería del contratista no movió la entrega (consumió la holgura); el cambio del cliente la movió **{dur_ambos - dur_0} semanas**… pero su contrafactual con holgura intacta era **cero**. Cada parte tiene media razón aritmética: el último evento es el que *aparece* moviendo la fecha, pero solo porque el primero dejó la cadena sin colchón. La aritmética no puede decidir de quién era el colchón: eso es una regla jurídica, no un cálculo — y el contrato calla.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
retraso = dur_ambos - dur_0
#| tbl-cap: "Liquidación bajo cada doctrina"
#| label: tbl-doctrinas
doctrinas = pd.DataFrame([
    ('(a) la holgura es del proyecto (primero en llegar)',
     'la avería la consumió legítimamente; el cambio del cliente llegó sin colchón y movió la entrega',
     f'el cliente paga {retraso} sem × {prol} = {retraso * prol} k€ de prolongación; sin LD',
     -retraso * prol),
    ('(b) la holgura es del contratista',
     'idéntico resultado: la holgura era suya y podía gastarla en su avería',
     f'el cliente paga {retraso * prol} k€; sin LD',
     -retraso * prol),
    ('(c) la holgura es del cliente',
     'el contratista no tenía derecho a gastarla: su avería es la causa real del retraso final',
     f'el contratista paga {retraso} sem × {LD} = {retraso * LD} k€ de LD y no cobra prolongación',
     retraso * LD),
], columns=['doctrina', 'razonamiento', 'liquidación', 'saldo para el cliente (k€)']).set_index('doctrina')
display(doctrinas)

# %%
Markdown(f'''**Respuesta:** con los mismos hechos, la liquidación oscila entre **{retraso * prol} k€ a favor del contratista** (doctrinas a y b) y **{retraso * LD} k€ a favor del cliente** (doctrina c): {retraso * prol + retraso * LD} k€ de distancia según quién «fuera dueño» de {H_BD} semanas que no costaban nada… hasta que costaron. En la práctica internacional, a falta de pacto, la doctrina dominante es la (a): **la holgura es del proyecto y la consume quien llega primero de buena fe** — lo que aquí favorece al contratista, pero habría favorecido al cliente si sus cambios hubieran llegado antes que la avería.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %%
Markdown(f'''**La cláusula de una línea:** *«La holgura total del programa pertenece al proyecto y podrá ser consumida, de buena fe y por orden de ocurrencia, por cualquiera de las partes; su consumo se registrará en cada actualización mensual del programa.»* (La segunda mitad importa tanto como la primera: sin programa actualizado y registrado, ni siquiera se puede probar quién consumió qué y cuándo — el diario del cronograma es la prueba.)

**Dinero en juego:** entre la doctrina (c) y las (a)/(b) median {retraso * LD} + {retraso * prol} = **{retraso * (LD + prol)} k€** — ese es el precio de una línea que nadie escribió.

**Valoración:** la doctrina (a) es la más razonable: la holgura nace de la red, no de la aportación de ninguna parte, y la regla «primero en llegar» incentiva a ambas a actuar pronto (el cliente a ordenar sus cambios temprano, el contratista a no dormirse en lo holgado). La (b) convierte la holgura en un activo oculto del contratista y premia inflar duraciones; la (c) obliga al contratista a tratar toda actividad como crítica, lo que encarece la oferta. Como siempre en contratos: la mejor regla no es la que favorece a alguien, sino la que **alinea los incentivos antes de saber a quién le tocará invocarla**.''')

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Dos retrasos sucesivos sobre la misma cadena, uno de cada parte, con holgura para uno solo…', ['plantean un problema de propiedad de la holgura que la aritmética no puede decidir', 'se imputan siempre al último', 'se imputan siempre al primero', 'se reparten al 50 %'],
     'Quién «era dueño» del colchón es una regla contractual, no un cálculo.'),
    ('A falta de pacto, la doctrina dominante sobre la holgura es…', ['es del proyecto: la consume quien llega primero de buena fe', 'es del contratista, que hizo el programa', 'es del cliente, que paga la obra', 'se reparte proporcionalmente'],
     'First come, first served — con el programa actualizado como prueba.'),
    ('Registrar mensualmente el programa actualizado importa en las disputas de holgura porque…', ['sin registro no se puede probar quién consumió la holgura y cuándo', 'es un requisito legal', 'permite recalcular el CPI', 'congela las holguras'],
     'El diario del cronograma es la prueba; sin él, todas las doctrinas son inaplicables.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_34.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 34 — de quién es la holgura'))
muestra_test(preguntas_test)
