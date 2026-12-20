# Sistema general de examen (pmule_examen) — plan de implementación

> **Para quien lo ejecute:** usar superpowers:subagent-driven-development o superpowers:executing-plans, tarea a tarea. Los pasos llevan casillas `- [ ]`.

**Meta:** una herramienta de pmULE, en GitHub, que genere (enunciado, solución, hoja de respuestas) y corrija (círculos, puntuación, notas) cualquier examen en hoja cuadriculada a partir de un cuaderno y una ficha, sin código propio del aero_2026.

**Arquitectura:** paquete `src/pmule_examen/` dirigido por una ficha TOML. El motor de maquetación actual (`src/hoja_examen*.py`) se queda donde está y se versiona; `pmule_examen` lo importa. La geometría de las casillas, los valores esperados y las reglas de puntuación salen de la misma ficha.

**Tecnología:** Python 3.12 (`uv`, `tomllib`), numpy + OpenCV + Pillow (como `base.py`/`corrige.py`/`puntua.py` actuales), pytest, LyX/pdflatex/pdftoppm ya instalados en el Mac.

**Diseño:** `diseno/examen-general/diseno.md` (commit 1cc0d62). Nota: el repo ignora `docs/` entera (es la salida de render de los cuadernos), por eso diseño y plan viven en `diseno/`. Desviación respecto al diseño: el motor **no** se mueve a `pmule_examen/motor/`; se versiona en su sitio (`src/hoja_examen*.py`) para no romper imports de tests y cuadernos.

## Restricciones globales

- Python 3.12; antes de cada commit `make test-fast`, y `make test` al cerrar (`CLAUDE.md` de pmULE). Los tests se lanzan desde `src/`.
- Sin rutas absolutas `/Users/...` en código nuevo ni en el motor tocado; la raíz del repo se deduce de `__file__`.
- Datos de convocatoria (escaneos, `respuestas*.tsv`, `puntuaciones*.tsv`, `notas*.tsv`, `carga_moodle*.csv`) nunca en git.
- Solo plantilla `EIIIA` en GitHub; `oxford`/`remarkable` quedan locales e ignorados.
- No `push --force`; **no se hace `push`**: lo decide Manolo.
- Aritmética de notas con `Decimal`, redondeo mitad hacia arriba, un decimal (8,25 → 8,3).
- Comparación de casillas: se normalizan `.` y `,`; en blanco donde hay valor esperado = error; lo escrito donde la solución va en blanco se ignora; `?` = duda.

## Enfoque de revisión (casos que ningún apartado del diseño cubre)

Cada línea tiene su test en la tarea que se indica.
1. Respuesta `9.4`, `9,4`, ` 9,4 ` y `9,40` frente a esperado `9,4` → `ok` (Tarea 3).
2. `427/527` como esperado acepta 427 y 527 y rechaza 477 (Tarea 3).
3. Ficha con `id` de casilla duplicado, o pregunta que cita una casilla que no existe → error claro al cargar (Tarea 2).
4. Escaneo de otro tamaño, girado o que no se registra (correlación baja) → la orden falla con un mensaje y no pinta círculos mal (Tarea 8).
5. Alumno con escaneo pero sin filas en `respuestas.tsv` (o al revés) → aviso y continúa con el resto (Tarea 8).
6. Dudas que cambian la nota → la puntuación sale marcada como dudosa; si no cambian, no (Tarea 4).
7. Fichero de datos de alumnos en el repo → `.gitignore` lo bloquea (Tarea 1).

## Estructura de ficheros

- Crear `src/pmule_examen/{__init__,__main__,ficha,comparar,puntuar,hoja_respuestas,generar,escaneo,corregir,informes}.py`.
- Crear `src/test_pmule_examen_*.py` (uno por módulo) y `src/tests_examen/` con fixtures sintéticas.
- Versionar sin cambios de lógica: `src/hoja_examen.py`, `src/hoja_examen_flujo.py`, `src/hoja_examen_nb.py`, `src/anchos_cmr10.json`, `src/test_hoja_examen*.py`, `scripts/hoja_examen_lote.py`.
- Crear `plantillas_examen/EIIIA/hoja_examen_EIIIA.lyx` (copia de la plantilla del Drive `examen_DP_ej14_prueba.lyx`).
- Crear `notebooks/examenes/aero_2026/ficha.toml`.
- Modificar `.gitignore`, `CLAUDE.md` (sección de exámenes), `makefile` (`test-examen`).

---

### Tarea 1: versionar el motor y blindar los datos

**Archivos:** los de "versionar sin cambios", `plantillas_examen/EIIIA/`, `.gitignore`, `scripts/hoja_examen_lote.py`.

**Interfaces:** Produce: `scripts/hoja_examen_lote.py` con `POR_PERFIL = {"EIIIA": (PLANTILLA, [])}` y `PLANTILLA` relativa al repo (`plantillas_examen/EIIIA/hoja_examen_EIIIA.lyx`).

- [ ] **Paso 1: test** `src/test_pmule_examen_repo.py::test_gitignore_bloquea_datos`: ejecuta `git check-ignore` sobre `escaneos/1-X.png`, `respuestas.tsv`, `puntuaciones.tsv`, `notas.tsv`, `carga_moodle.csv`, `plantillas_examen/oxfordA4.sty`, `plantillas_examen/remarkable_Oxford_azul.pdf`, `plantillas_examen/hoja_de_examen_DP_oxfordA4.lyx`, `plantillas_examen/hoja_de_examen_DP_oxford_rm.lyx`; todos ignorados. Y `test_motor_sin_rutas_absolutas`: ninguna de las líneas de `hoja_examen*.py` y `hoja_examen_lote.py` contiene `/Users/`.
- [ ] **Paso 2:** ejecutar: debe fallar.
- [ ] **Paso 3:** añadir las reglas a `.gitignore`; copiar la plantilla `.lyx` del Drive a `plantillas_examen/EIIIA/`; en `hoja_examen_lote.py` quitar los perfiles `oxford`/`remarkable` y la ruta de Drive (`PLANTILLA` relativa a `RAIZ`).
- [ ] **Paso 4:** `make test-fast`: todos verdes, incluidos `test_hoja_examen*.py`.
- [ ] **Paso 5: verificación en clon limpio.** Tras el commit, `git clone ~/repos/pmULE /tmp/pmule_limpio && cd /tmp/pmule_limpio && uv sync --group dev && make test-fast`; debe pasar. Borrar `/tmp/pmule_limpio`.
- [ ] **Paso 6: commit** solo de esas rutas (`git add -- <rutas>`; `git commit -m "Versiona el motor de hoja de examen y la plantilla aero; ignora datos de alumnos" -- <rutas>`). El resto de cambios locales de Manolo (rama `rust-aceleracion`: cuadernos aero_2026 en el índice, `google_colab.txt`, `hpprime/`…) no entra.

### Tarea 2: ficha (formato TOML y validación)

**Archivos:** `src/pmule_examen/ficha.py`, `src/test_pmule_examen_ficha.py`.

**Interfaces:** Produce:
- `Casilla(id: str, caja_cm: tuple[float, float, float, float], esperado: str | None, alternativas: tuple[str, ...], grupo: str, puntua: bool)` (dataclass congelada; `esperado=None` = casilla que va en blanco).
- `Regla(tipo: str, pts: tuple[float, ...], casillas: tuple[str, ...], columnas: tuple[tuple[str, ...], ...] | None)`; `Pregunta(id: str, maximo: float, reglas: tuple[Regla, ...])`.
- `ReglaNota(escala: int, maximo: float, decimales: int)`.
- `Ficha(examen: dict, casillas: dict[str, Casilla], preguntas: tuple[Pregunta, ...], nota: ReglaNota)`.
- `carga_ficha(ruta: Path) -> Ficha`; lanza `FichaInvalida(ValueError)`.

Esquema TOML (decisión mía, el implementador fija los nombres exactos si choca algo):
`[examen]` (id, titulo, fecha, hojas, campos), `[nota]`, `[[tabla]]` (nombre, `origen_cm`, `ancho_cols_cm`, `alto_filas_cm`, `filas`, `columnas`, `esperado` como matriz o ruta `fichero.json#clave`, `libres`), `[[pregunta]]` (id, maximo, `[[pregunta.regla]]` con `tipo` ∈ `todo_o_nada`, `por_casilla`, `escala_errores`, `escala_columnas`, `pts`, `casillas` y, para `escala_columnas`, `columnas`).

- [ ] **Paso 1: tests** (fixture TOML mínima de 1 tabla 2×2 y 1 pregunta): `test_carga_basica` (2×2 → 4 casillas con ids `t.A.1`…, cajas en cm calculadas del origen y anchos), `test_id_duplicado_falla`, `test_regla_cita_casilla_inexistente_falla`, `test_maximo_menor_que_reglas_falla`.
- [ ] **Paso 2:** ver fallar. **Paso 3:** implementar `carga_ficha` con `tomllib`. **Paso 4:** ver pasar. **Paso 5: commit.**

### Tarea 3: comparar una casilla con la solución

**Archivos:** `src/pmule_examen/comparar.py`, `src/test_pmule_examen_comparar.py`.

**Interfaces:** Consume `Casilla`. Produce `estado_casilla(respuesta: str, casilla: Casilla) -> str` con resultado ∈ `ok`, `mal`, `ignorada`, `duda`, y `normaliza(texto: str) -> str`.

- [ ] **Tests:** `test_coma_y_punto` (`9.4`, `9,4`, ` 9,4 `, `9,40` → `ok`), `test_en_blanco_con_valor_es_mal` (`""` y `_` frente a `"9,4"` → `mal`), `test_alternativas` (esperado `"527"`, alternativa `"427"`: 427 y 527 → `ok`, 477 → `mal`), `test_solucion_en_blanco_se_ignora` (esperado `None`, respuesta `"12"` → `ignorada`), `test_signo_de_duda` (`"?"` → `duda`).
- [ ] Ver fallar → implementar (comparación numérica con `Decimal`, igual a texto si no es número) → ver pasar → commit.

### Tarea 4: reglas de puntuación y nota

**Archivos:** `src/pmule_examen/puntuar.py`, `src/test_pmule_examen_puntuar.py`.

**Interfaces:** Consume `Ficha`, estados (`dict[str, str]` casilla → estado). Produce:
- `puntua_pregunta(p: Pregunta, estados: dict[str, str], dudas_como: str = "ok") -> float`.
- `puntua_alumno(ficha: Ficha, estados: dict[str, str], ajustes: dict[str, float] | None = None) -> Resultado` con `puntos: dict[str, float]`, `dudosas: set[str]`, `total: float`, `nota: Decimal`.
- `redondea_nota(total: float, maximo: float, escala: int, decimales: int) -> Decimal`.

Las reglas replican `criterios_rubrica.md` de aero_2026: `todo_o_nada` (todo correcto = `pts[0]`), `por_casilla` (suma `pts[0]` por casilla correcta), `escala_errores` (`pts[nº errores]`, último valor para más), `escala_columnas` (P1: 0 errores → `pts[0]`; 1 error → `pts[1]`; ≥2 errores y ninguna columna con ≥2 → `pts[2]`; alguna columna con ≥2 → `pts[3]`).

- [ ] **Tests:** `test_p1_escala_columnas` (con `pts=[2,1.5,1,0]`: 0 errores → 2; 1 → 1,5; dos en columnas distintas → 1; dos en la misma columna → 0), `test_p5_escala_errores` (`[0.9, 0.5, 0]`: 1 error → 0,5), `test_por_casilla_suma`, `test_duda_cuenta_como_ok_y_como_mal` (devuelve `dudosas` solo si cambia el resultado), `test_ajuste_manual_manda`, `test_ignorada_no_cuenta`, `test_redondeo_mitad_arriba` (9,9/12·10 = 8,25 → `Decimal("8.3")`; 10/12·10 = 8,33 → 8,3).
- [ ] Ver fallar → implementar (todo con `Decimal`) → ver pasar → commit.

### Tarea 5: hoja de respuestas desde la ficha

**Archivos:** `src/pmule_examen/hoja_respuestas.py`, `src/test_pmule_examen_hoja.py`.

**Interfaces:** Consume `Ficha`. Produce `tablas_tikz(ficha: Ficha, solucion: bool = False, cuadricula: bool = True) -> str` (fragmento TikZ con las tablas vacías o rellenas, mismo sistema de coordenadas de la Tabla 2 del motor) y `geometria(ficha: Ficha) -> dict[str, tuple[float, float, float, float]]` (id → caja en cm).

- [ ] **Tests:** `test_vacia_no_contiene_esperados`, `test_solucion_contiene_todos_los_esperados` (cada `esperado` no nulo aparece), `test_geometria_coincide_con_ficha`.
- [ ] Ver fallar → implementar portando `_caja`/`_titulo`/`hoja_respuestas` de `Direccion_de_Proyectos/practicas/plantillas_examen/aero_2026/hoja_respuestas_aero_2026.py` (sin leer JSON de Moodle desde código) → ver pasar → commit.

### Tarea 6: ficha del aero_2026 y regresión de geometría

**Archivos:** `notebooks/examenes/aero_2026/ficha.toml`, `src/tests_examen/aero_2026_celdas.json`, `src/test_pmule_examen_aero2026.py`.

- [ ] **Paso 1:** generar una vez el golden de geometría con el código actual: en `herramientas/` de la carpeta de correcciones (Drive), `python -c "import json, corrige; json.dump(corrige.celdas(), open('aero_2026_celdas.json','w'))"`; copiarlo a `src/tests_examen/` (solo ids y cajas, sin datos personales).
- [ ] **Paso 2: tests:** `test_ids_y_cajas_coinciden_con_corrige` (mismo conjunto de ids; cajas iguales con tolerancia 1e-6 cm), `test_reglas_p1_a_p6` (preguntas `p1`…`p6` con máximos 2 y nota sobre 12 → escala 10).
- [ ] **Paso 3:** escribir `ficha.toml` (tablas `r1`, `r3`, `cons`, `nf`, `s1`, `ini`, `med`, `cam`, `s2`; preguntas P1–P6 según `criterios_rubrica.md`; `esperado` desde `aero_2026_moodle_q.json`). Si alguna regla no cabe en los cuatro tipos, añadir un tipo nuevo en `puntuar.py` con su test, sin hacks en la ficha.
- [ ] **Paso 4:** ver pasar → commit.

### Tarea 7: generar enunciado, solución y hoja

**Archivos:** `src/pmule_examen/generar.py`, `src/test_pmule_examen_generar.py`, `src/pmule_examen/__main__.py` (orden `generar`).

**Interfaces:** Consume `Ficha`, el motor (`hoja_examen_lote.escribe_lyx`, `hoja_examen_flujo.genera_ejercicio`) y `tablas_tikz`. Produce `genera_examen(ficha_ruta: Path, salida: Path, lyx: bool = False) -> dict` con claves `enunciado`, `solucion` (rutas de los `.lyx`/`.pdf`) y `avisos`.

- [ ] **Tests:** `test_cabecera_con_fecha_y_campos` (el `.tex` generado contiene la fecha de la ficha y los campos `DNI/Pasaporte`), `test_numero_de_hojas` (`k de n` correcto), `test_hoja_al_final` (el fragmento final del enunciado contiene las tablas vacías; el de la solución, las rellenas).
- [ ] Portar `rellena_cabecera` y la lógica de `genera_hoja_aero_2026*.py` leyendo todo de la ficha; ver pasar.
- [ ] **Verificación manual (una vez):** `python -m pmule_examen generar notebooks/examenes/aero_2026/ficha.toml --salida /tmp/aero_prueba --lyx` y comparar por pantalla el PDF con `aero_2026.pdf` y `aero_2026_solucion.pdf` actuales (mismas tablas, misma cabecera). Commit.

### Tarea 8: escaneo y círculos rojos

**Archivos:** `src/pmule_examen/escaneo.py`, `src/pmule_examen/corregir.py`, `src/test_pmule_examen_corregir.py`.

**Interfaces:** `registra(esc: np.ndarray, plantilla: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]` (homografía, correlación, líneas), `refina(...)`, `corrige_alumno(escaneo: Path, estados: dict[str, str], ficha: Ficha, plantilla: np.ndarray) -> tuple[np.ndarray, list[str]]`. La plantilla (la hoja de respuestas vacía) se rasteriza a 300 dpi con `pdftoppm` desde el PDF generado en la Tarea 7, sin `/tmp` fijo.

- [ ] **Tests con imagen sintética** (rejilla dibujada con OpenCV, desplazada y girada 1°): `test_registro_recupera_desplazamiento` (error < 0,5 mm en las esquinas), `test_circulo_dentro_de_casilla_mal` (el centro del círculo cae en la caja de la casilla), `test_no_pinta_en_casilla_ok`, `test_registro_flojo_falla_con_mensaje` (correlación < umbral → `RegistroFallido` y no hay imagen de salida), `test_alumno_sin_filas_avisa_y_sigue`.
- [ ] Portar `base.py` y `corrige.py` quitando `DIR`, `PDF` y `/tmp/aero_plantilla-3.png`; la geometría sale de `geometria(ficha)`. Ver pasar → commit.

### Tarea 9: puntuar, mini tabla e informes

**Archivos:** ampliar `puntuar.py`; `src/pmule_examen/informes.py`; tests.

**Interfaces:** `dibuja_puntuacion(imagen: np.ndarray, resultado: Resultado, ficha: Ficha) -> np.ndarray` (mini tabla P1–P6 en rojo, en naranja si dudosa; nota en la casilla CALIFICACIÓN), `escribe_puntuaciones(ruta: Path, filas) -> None`, `escribe_notas(...)`, `escribe_carga_moodle(...)`, `escribe_rubrica_publica(ficha, ruta)`.

- [ ] **Tests:** `test_puntuaciones_tsv_columnas` (`n alumno p1..p6 nota`), `test_carga_moodle_csv_cabecera` (misma cabecera que `carga_notas_examen_2026-12-14.csv`; el implementador la copia del fichero real), `test_rubrica_publica_menciona_cada_pregunta`, `test_naranja_solo_si_cambia`.
- [ ] Portar `puntua.py` (dibujo) y las funciones de salida; ver pasar → commit.

### Tarea 10: CLI completo, evaluar y documentación

**Archivos:** `src/pmule_examen/__main__.py`, `makefile`, `CLAUDE.md`, `diseno/examen-general/LEEME.md`.

- [ ] **Tests:** `test_cli_ordenes` (`--help` lista `generar`, `evaluar`, `corregir`, `puntuar`, `informes`), `test_evaluar_rellena_estados` (de `respuesta` a `esperado`+`estado` en un TSV de ejemplo de 3 alumnos).
- [ ] Implementar las órdenes uniendo los módulos; `make test-examen` = `cd src && ../.venv/bin/python -m pytest test_pmule_examen_*.py -q`.
- [ ] Documentar en `CLAUDE.md` una sección «Exámenes en hoja cuadriculada» (órdenes y contratos de ficheros) y en `LEEME.md` un ejemplo con `ejemplo_parcial`.
- [ ] `make test` completo → commit.

### Tarea 11: regresión con los datos reales de diciembre (fuera del repo)

- [ ] En la carpeta de trabajo real (Mac, no se versiona): `python -m pmule_examen evaluar … && python -m pmule_examen puntuar …` con `respuestas_alumnos.tsv` y `ajustes_manuales.tsv` reales; comparar el `puntuaciones.tsv` nuevo con el de diciembre: **las 56 filas deben coincidir** (p1–p6 y nota). Cualquier diferencia se analiza antes de seguir.
- [ ] Regenerar círculos de 3 alumnos y comprobar a ojo contra `corregidas/`.
- [ ] En `Direccion_de_Proyectos/practicas/plantillas_examen/aero_2026/`, sustituir los scripts por una llamada de una línea a `pmule_examen` (decisión de Manolo; no se toca el repo de la asignatura sin su visto bueno).
- [ ] Parar antes de `push`: pedir a Manolo que revise `git log` y decida.

---

## Autorrevisión

- **Cobertura del diseño:** generar (T7), ficha (T2, T6), hoja de respuestas (T5), corrección (T8), puntuación e informes (T9), CLI y documentación (T10), versionado y datos (T1), regresión (T6, T11). Moodle GIFT/XML, correos y PDF individuales quedan fuera, como en el diseño.
- **Consistencia de tipos:** `Casilla`, `Pregunta`, `Regla`, `Ficha`, `Resultado`, `estado_casilla`, `puntua_alumno` y `geometria` se usan con los mismos nombres en todas las tareas.
- **Riesgo principal:** que alguna regla de la rúbrica real no encaje en los cuatro tipos; la Tarea 6 obliga a detectarlo antes de portar el resto.
