# ---
# title: Creativo 36
# subtitle: "la cascada de colchones: deshacer el plazo inflado nivel a nivel y compararlo con un buffer bien calculado"
# coleccion: 22_creativos
# variante: cascada-colchones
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
                   pinta_tikz, tanto_por_uno, muestra_test, display_normal_tikz,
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
# En la ingeniería donde usted acaba de entrar como director de operaciones, los plazos de los proyectos de **tramitación y legalización industrial** (cinco fases en cadena) se comprometen así desde hace años:
#
# 1. El **técnico** de cada fase da su estimación «con margen de seguridad»: el valor que cubriría el **90 %** de los casos.
# 2. El **jefe de proyecto** añade un **15 %** «por experiencia».
# 3. **Dirección comercial** añade otro **10 %** «para no quedar mal con el cliente».
#
# El último compromiso enviado a un cliente, fase a fase (días laborables), fue:

# %%
#| tbl-cap: "Plazos comprometidos al cliente (tras la cascada)"
#| label: tbl-datosEnunciado
comprometido = pd.Series({'F1 — levantamiento': 13.4, 'F2 — proyecto técnico': 9.0,
                          'F3 — tramitación administrativa': 16.7, 'F4 — adaptaciones en planta': 6.7,
                          'F5 — inspección y acta': 20.1})
comprometido.round(1).to_frame('días comprometidos').T

# %% [markdown]
# Los archivos del departamento técnico conservan, además, la **variabilidad histórica** de cada fase (desviación típica de su duración, en días): F1: 2,0; F2: 1,5; F3: 2,5; F4: 1,0; F5: 3,0. Las fases son razonablemente independientes entre sí y sus duraciones, aproximadamente normales.

# %%
sigmas = pd.Series({'F1 — levantamiento': 2.0, 'F2 — proyecto técnico': 1.5, 'F3 — tramitación administrativa': 2.5,
                    'F4 — adaptaciones en planta': 1.0, 'F5 — inspección y acta': 3.0})

# %%
pregunta_1 = "1. Deshaga la cascada: a partir de los plazos comprometidos, recupere la estimación del técnico (su percentil 90) y, con las desviaciones típicas, la **duración media** de cada fase. ¿Cuánto suman las medias?  "
pregunta_2 = "2. Cuantifique el colchón acumulado por niveles: ¿cuántos días añade cada escalón de la cascada (seguridad del técnico, 15 % del jefe, 10 % de comercial) y qué plazo total resulta frente a la suma de medias?  "
pregunta_3 = "3. Calcule el plazo que cubriría el 90 % de los proyectos protegiendo la **cadena completa** con un único buffer (suma de medias + z₉₀·raíz de la suma de varianzas). Compárelo con la suma de percentiles 90 individuales y con el compromiso de la cascada. ¿Cuántos días de plazo «de aire» vende la empresa hoy?  "
pregunta_4 = "4. Si los colchones individuales son tan grandes, ¿por qué la empresa aun así llega tarde a veces? Explique los dos mecanismos que consumen la seguridad repartida (Parkinson y síndrome del estudiante) y por qué el buffer común escapa de ellos. Proponga la nueva política de compromisos en tres líneas.  "

for item in sorted(dir()):
    if item.startswith('pregunta_'):
        display(Markdown(eval(item)))

# %% [markdown]
# # Resolución

# %%
z90 = float(norm.ppf(0.90))
f_jefe, f_comercial = 1.15, 1.10

# %% [markdown]
# ## Apartado 1

# %%
display(Markdown(pregunta_1))

# %%
#| tbl-cap: "Deshaciendo la cascada, fase a fase"
#| label: tbl-deshacer
p90_tecnico = comprometido / (f_jefe * f_comercial)
medias = p90_tecnico - z90 * sigmas
tabla_1 = pd.DataFrame({'comprometido': comprometido.round(1),
                        '÷1,15 ÷1,10 → P90 del técnico': p90_tecnico.round(1),
                        'σ histórica': sigmas,
                        '− z₉₀·σ → media': medias.round(1)})
display(tabla_1)

suma_medias = float(medias.sum())
suma_p90 = float(p90_tecnico.sum())
total_comprometido = float(comprometido.sum())

# %%
Markdown(f'''**Respuesta:** el P90 del técnico se recupera dividiendo por los recargos (1,15 × 1,10 = {f_jefe * f_comercial:.3f}), y la media restando su seguridad: media = P90 − z₉₀·σ, con z₉₀ = Φ⁻¹(0,90) = {z90:.4f}. Las medias son {lista_y([f'{m:.1f}' for m in medias])} días: **suman {suma_medias:.1f} días** — frente a los {total_comprometido:.1f} comprometidos.''')

# %% [markdown]
# ## Apartado 2

# %%
display(Markdown(pregunta_2))

# %%
colchon_tecnico = suma_p90 - suma_medias
colchon_jefe = suma_p90 * (f_jefe - 1)
colchon_comercial = suma_p90 * f_jefe * (f_comercial - 1)

#| tbl-cap: "El plazo, capa a capa"
#| label: tbl-capas
capas = pd.DataFrame([
    ('trabajo esperado (suma de medias)', suma_medias, '—'),
    ('+ seguridad individual de los técnicos (al P90 cada fase)', colchon_tecnico, f'+{colchon_tecnico / suma_medias * 100:.0f} %'),
    ('+ 15 % del jefe de proyecto', colchon_jefe, ''),
    ('+ 10 % de dirección comercial', colchon_comercial, ''),
    ('= compromiso al cliente', total_comprometido, f'+{(total_comprometido - suma_medias) / suma_medias * 100:.0f} % sobre el trabajo esperado'),
], columns=['capa', 'días', 'nota'])
capas['días'] = capas['días'].round(1)
display(capas.set_index('capa'))

# %%
Markdown(f'''**Respuesta:** sobre {suma_medias:.1f} días de trabajo esperado, la cascada apila {colchon_tecnico:.1f} días de seguridades individuales, {colchon_jefe:.1f} del jefe y {colchon_comercial:.1f} de comercial: **{total_comprometido - suma_medias:.1f} días de colchón** ({pct((total_comprometido - suma_medias) / suma_medias)} del trabajo). Cada capa es individualmente razonable («un 15 % no es nada»); el problema es que se **multiplican entre sí y se aplican sobre valores ya protegidos** — nadie en la cadena ve el colchón total, porque está repartido.''')

# %% [markdown]
# ## Apartado 3

# %%
display(Markdown(pregunta_3))

# %%
sigma_cadena = float(np.sqrt((sigmas ** 2).sum()))
plazo_buffer = suma_medias + z90 * sigma_cadena
buffer_comun = plazo_buffer - suma_medias

# %%
#| fig-cap: "Distribución del plazo de la cadena completa y su percentil 90"
#| label: fig-normal
display_normal_tikz(suma_medias, sigma_cadena, percentil=0.90)

# %%
#| tbl-cap: "Tres maneras de proteger el mismo 90 %"
#| label: tbl-proteccion
display(pd.DataFrame([
    ('buffer común sobre la cadena (estadístico)', round(plazo_buffer, 1)),
    ('percentiles 90 individuales sumados', round(suma_p90, 1)),
    ('compromiso actual (cascada completa)', round(total_comprometido, 1)),
], columns=['política', 'plazo (días)']).set_index('política'))

# %%
Markdown(f'''**Respuesta:** la cadena entera queda protegida al 90 % con {suma_medias:.1f} + {z90:.3f}·√({' + '.join(f'{s}²' for s in sigmas)}) = {suma_medias:.1f} + {z90:.3f}·{sigma_cadena:.2f} = **{plazo_buffer:.1f} días** ({buffer_comun:.1f} de buffer común). Sumar percentiles individuales da {suma_p90:.1f} ({suma_p90 - plazo_buffer:.1f} de más: las desviaciones **no** se suman, se suman las varianzas — proteger fase a fase es pagar el seguro cinco veces), y la cascada da {total_comprometido:.1f}. La empresa vende hoy **{total_comprometido - plazo_buffer:.1f} días de aire** con la misma protección estadística — plazo que la competencia puede ofrecer sin asumir más riesgo que nosotros.''')

# %% [markdown]
# ## Apartado 4

# %%
display(Markdown(pregunta_4))

# %% [markdown]
# **Respuesta:** la seguridad repartida se evapora por dos mecanismos conocidos:
#
# - **Parkinson:** el trabajo se expande hasta llenar el plazo concedido. La fase que iba a durar su media descubre refinamientos, esperas y «ya que estamos» hasta consumir su P90: el colchón individual no se ahorra, se gasta, porque terminar pronto no se nota (y a veces se castiga: «la próxima vez, menos plazo»).
# - **Síndrome del estudiante:** sabiendo que hay margen, la fase empieza tarde; cuando el imprevisto llega —que para eso era el colchón—, el colchón ya se ha gastado en espera. La protección estaba, pero delante del riesgo, no detrás.
#
# El **buffer común** escapa de ambos porque es **visible y de nadie**: cada fase se compromete a su media (plazo sin premio por estirar), y el margen vive al final de la cadena, administrado por el director, que ve cuánto queda y quién lo consume — la mecánica de la cadena crítica.
#
# **Nueva política en tres líneas:** (1) los técnicos estiman **medias**, y se les agradece fallar la mitad de las veces por poco, que es lo que una media hace; (2) la protección es **un único buffer** = z·√Σσ² al percentil que el cliente pague, visible en el contrato interno; (3) prohibido recargar porcentajes aguas arriba: quien quiera más seguridad, que la pida **en el buffer**, donde se ve y se gestiona.

# %% [markdown]
# ## Test

# %%
preguntas_test = [
    ('Para proteger una cadena de fases independientes al 90 %, se agregan…', ['las varianzas: plazo = Σmedias + z₉₀·√Σσ²', 'los percentiles 90 de cada fase', 'las desviaciones típicas', 'los recargos porcentuales de cada nivel'],
     'El seguro conjunto es más barato que cinco seguros: las σ no se suman.'),
    ('El síndrome del estudiante consume los colchones individuales porque…', ['el margen se gasta en empezar tarde, antes de que llegue el imprevisto que debía cubrir', 'los imprevistos crecen con el plazo', 'los técnicos estiman mal', 'el 15 % del jefe es insuficiente'],
     'La protección queda delante del riesgo en vez de detrás.'),
    ('Un buffer común al final de la cadena resiste a Parkinson porque…', ['no pertenece a ninguna fase: nadie puede llenarlo con trabajo expandido', 'es más grande que los colchones individuales', 'se recalcula cada semana', 'está oculto al equipo'],
     'Visible y de nadie: las fases comprometen medias y el margen se administra centralmente.'),
]
os.makedirs(os.path.expanduser('~/temp'), exist_ok=True)
with open(os.path.expanduser('~/temp/cuestionario_creativo_36.gift'), 'w', encoding='utf8') as f:
    f.write(a_gift(preguntas_test, 'Creativo 36 — la cascada de colchones'))
muestra_test(preguntas_test)
