# Sistema general de examen en hoja cuadriculada (generación + corrección) — diseño

Fecha: 2026-12-16 · Repo: pmULE (GitHub) · Estado: aprobado por Manolo en conversación ("diséñalo tú… adelante")

## Intención

Hoy el examen `aero_2026` se generó y se corrigió con scripts hechos a medida: `genera_hoja_aero_2026*.py` y
`hoja_respuestas_aero_2026.py` (repo de la asignatura, sin remoto), `corrige.py`/`puntua.py`/`base.py` (solo en una
carpeta de Drive) y un motor (`hoja_examen*.py`) **sin versionar** en pmULE, con rutas fijas a `/Users/mcasl/...`.
Quien clone GitHub no puede regenerar nada, y el siguiente examen exigiría copiar y retocar todo.

Objetivo: que un examen nuevo sea **un cuaderno más una ficha**, y que la generación de los PDF y su corrección
salgan de una herramienta general de pmULE, versionada en GitHub y sin nada propio del aero_2026 en el código.

## Metas, no metas, antimetas

Metas
- Un solo comando por fase: generar (enunciado, solución, hoja de respuestas) y corregir (círculos, puntuación, notas).
- Una única descripción de la hoja de respuestas (la ficha) de la que salen las tablas impresas, la geometría de las
  casillas, los valores esperados y las reglas de puntuación. Se acaba duplicar coordenadas entre `hoja_respuestas` y `corrige`.
- Reproducibilidad: el aero_2026 regenerado desde GitHub da las mismas tablas y las mismas notas que las de diciembre.
- Sin rutas absolutas en el código: todo relativo a la ficha, a una carpeta de trabajo y a la raíz del repo.

No metas (esta versión)
- Plantillas Oxford y reMarkable: siguen locales, fuera de GitHub (se añaden a `.gitignore`).
- Envío de correos, giro/compresión de los PDF individuales y carga a Moodle más allá del CSV de notas: quedan como
  procedimientos manuales.
- Generadores de preguntas Moodle (GIFT/XML) del aero_2026: no se tocan; la ficha solo deja el sitio para unirlos más adelante.
- Lectura automática de la letra manuscrita: la transcripción de las casillas sigue siendo un paso externo (a mano o con
  Claude) con un contrato de fichero fijo (ver más abajo).

Antimetas (fracaso aunque funcione)
- Datos de alumnos (escaneos, nombres, notas) dentro del repo o de GitHub.
- Una API que obligue a reescribir los cuadernos existentes: compatibilidad con cuadernos y exámenes antes que limpieza (regla de `CLAUDE.md`).
- Cambiar sin querer el aspecto del examen aero_2026 ya impreso.

## Restricciones

- Python 3.12 con `uv`; `make test` antes de cada commit; sin `push --force` (`CLAUDE.md` de pmULE).
- Solo plantilla `aero` (A4, rejilla de 0,5 cm). La base `.lyx` se copia al repo desde Drive (`plantillas_examen/aero/`).
- El código vive en `src/` (los tests se lanzan desde `src/`); nada del paper ni de los experimentos entra aquí.
- Los datos de cada convocatoria viven fuera del repo, en una carpeta de trabajo que se pasa por parámetro.

## Enfoques considerados

1. **Quedarse con un script por examen y publicar los actuales.** Rápido, pero el próximo examen vuelve a copiar y pegar.
   Descartado: es justo lo que se quiere evitar.
2. **Paquete con los módulos de examen y la hoja de respuestas como código Python parametrizado.**
   Más general, pero cada examen nuevo sigue escribiendo código para describir tablas y reglas.
3. **(Elegido) Paquete `pmule_examen` dirigido por una ficha declarativa (TOML).** El examen aporta datos, no código.
   Coste: diseñar bien el formato de la ficha, y una regresión contra aero_2026 que lo valide.

## Diseño

### Estructura en el repo

```
src/pmule_examen/            paquete (nuevo)
  __main__.py                 CLI:  python -m pmule_examen <orden> ...
  ficha.py                    carga y valida la ficha TOML
  motor/                      los actuales hoja_examen.py, hoja_examen_flujo.py, hoja_examen_nb.py (movidos, con sus tests)
  hoja_respuestas.py          ficha -> tablas TikZ (vacías o rellenas) + geometria.json de casillas
  generar.py                  cuaderno(s) + ficha -> enunciado.lyx/pdf, solucion.lyx/pdf (hoja de respuestas al final)
  escaneo.py                  registro plantilla -> escaneo (homografía, afinado local por grupo)
  corregir.py                 estados + escaneo -> círculos rojos en las casillas mal
  puntuar.py                  estados + reglas de la ficha -> puntuaciones, notas, mini tabla sobre el escaneo
  informes.py                 notas.tsv, CSV de carga de Moodle, rúbrica pública (markdown)
plantillas_examen/aero/       base .lyx de la hoja A4 + logo (única plantilla en GitHub)
notebooks/examenes/<id>/      <id>_enunciado.py, <id>_solucion.py, ficha.toml     (aero_2026 migrado aquí como ejemplo)
```

### La ficha (`ficha.toml`), lo único propio de cada examen

Tres bloques:

- `[examen]`: id, título, fecha, asignatura, número de hojas, campos de cabecera (DNI/Pasaporte…), perfil `aero`.
- `[[tabla]]`: cada tabla de la hoja de respuestas con su posición en celdas de 0,5 cm, columnas, filas y, por casilla,
  `id` (p. ej. `r1.A.1`), valor esperado (fijo o referenciado a la solución), alternativas aceptadas (`427/527`) y
  casillas `libres` que no puntúan (`ignorada`). La misma tabla sirve para imprimirla vacía, rellenarla en la solución y
  dar la geometría al corrector.
- `[[pregunta]]`: reglas de puntuación sobre grupos de casillas. Reglas disponibles: `por_casilla` (pts por acierto),
  `escala_errores` (lista de puntos según nº de errores: `[1, 0.5, 0]`), `todo_o_nada`. Cada pregunta tiene máximo.
  Y `[nota]`: escala, máximo, redondeo (`mitad_arriba`, un decimal).

El caso del aero_2026 se escribe entero con estas piezas (rúbrica de P1–P6 en `criterios_rubrica.md`); lo que no
quepa se anota como una limitación y se resuelve en la implementación, sin ampliar el formato más de lo necesario.

### Contratos de ficheros (los datos viven fuera del repo)

Carpeta de trabajo `T/` (pasada con `--trabajo`): `escaneos/N-APELLIDOS NOMBRE.png` (página de la hoja de respuestas),
`respuestas.tsv`, `ajustes_manuales.tsv`. Salidas: `corregidas/`, `puntuadas/`, `puntuaciones.tsv`, `notas.tsv`,
`carga_moodle.csv`, `rubrica_publica.md`.

`respuestas.tsv` (el contrato de la transcripción): `alumno_n  alumno  casilla  respuesta  esperado  estado` con
estado ∈ `ok`, `mal`, `ignorada`, `duda`. Una orden `evaluar` rellena `esperado` y `estado` a partir de la
transcripción y de las reglas de comparación de la ficha (tolerancia numérica, coma decimal, alternativas); una orden
`exporta-celdas` prepara recortes de casillas para revisar la transcripción. Quien transcribe (a mano o con Claude)
solo aporta `respuesta`.

### Órdenes

```
python -m pmule_examen generar  notebooks/examenes/<id>/ficha.toml --salida T/ [--lyx]
python -m pmule_examen evaluar  ficha.toml --trabajo T/            # estados desde la transcripción
python -m pmule_examen corregir ficha.toml --trabajo T/ [N ...]    # círculos rojos
python -m pmule_examen puntuar  ficha.toml --trabajo T/ [PREG ...] # puntuaciones + notas + mini tablas
python -m pmule_examen informes ficha.toml --trabajo T/            # notas.tsv, CSV Moodle, rúbrica pública
```

Los scripts actuales de `Direccion_de_Proyectos/practicas/plantillas_examen/aero_2026/` pasan a ser una llamada de una
línea (o se retiran) y no contienen lógica.

## Verificación

El aero_2026 sirve de regresión, en una carpeta de pruebas sin datos personales reales:
- la hoja de respuestas vacía y la rellena regeneradas desde la ficha dan las mismas tablas que las actuales
  (comparación de casillas y de geometría, no de píxeles de LyX);
- con un `respuestas.tsv` sintético de 3–4 alumnos que cubra cada regla (`por_casilla`, `escala_errores`, ajustes
  manuales, dudas, redondeo de mitades), `puntuar` da las mismas notas que `puntua.py`;
- una comprobación hecha a mano una vez contra el `puntuaciones.tsv` real de diciembre: deben coincidir las 56 filas.
Además se aplican los tests existentes del motor (`test_hoja_examen*.py`) tras moverlos, y `make test` completo.

## Decisiones tomadas por mí (para revisar)

- Formato de la ficha: TOML (`tomllib` está en la biblioteca estándar).
- Nombre del paquete: `pmule_examen`, separado de `pmule.py`, que sigue siendo un único módulo.
- Reglas de comparación (tolerancia 0,05, coma decimal, alternativas con `/`): se fijan al reproducir los resultados de diciembre.
- Los datos de convocatoria no se versionan nunca: `.gitignore` bloquea `escaneos/`, `respuestas*.tsv`, `puntuaciones*.tsv`, `notas*.tsv`, `carga_moodle*.csv`.
- Se sube a GitHub solo lo que se commitee en esta tarea; el `push` lo decide Manolo.

## Lo que queda al implementador

Nombres exactos del esquema TOML; cómo se referencian desde la ficha los valores de la solución (hoy los da
`aero_2026_moodle_q.json`); y si el afinado local del registro de escaneo necesita parámetros por grupo en la ficha.
