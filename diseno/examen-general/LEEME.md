# Exámenes en hoja cuadriculada: cómo usarlo

Paquete `src/pmule_examen/`. Un examen = dos cuadernos (`<id>_enunciado.py`, `<id>_solucion.py`) + una ficha `ficha.toml`.
El ejemplo completo es `notebooks/examenes/aero_2026/`.

## 1. La ficha

```toml
[examen]
id = "mi_examen"
fecha = "14 / 12 / 2026"
enunciado = "mi_examen_enunciado.py"      # relativos a la carpeta de la ficha
solucion = "mi_examen_solucion.py"
origen_hoja_cm = [0.245, 0.34]            # donde empieza la rejilla del fondo
titulo_hoja = "HOJA DE RESPUESTAS: ..."
# titulo_tabla_girada = "..."   # solo si el cuaderno produce una tabla de muestras que va girada en página aparte (aero_2026)
titulacion = "EIIIA"          # logo de la cabecera: plantillas_examen/EIIIA/logos/<titulacion>.png|.pdf|.tikz (por omisión EIIIA; "aero" = Aeroespacial)
# cuadricula_hoja_respuestas = false   # opcional: la hoja de respuestas sin la cuadrícula de fondo (por omisión la lleva)
# titulacion_texto = ["Grado en Ingeniería", "Informática"]   # opcional: nombre del grado en dos líneas; sin él, "aero" lleva el suyo y las demás dejan el hueco
mini_tabla_cm = [9.945, 5.49, 1.1, 1.25, 0.4, 0.65]   # x, y, ancho, paso, alto cabecera, alto valor
zona_mini_tabla_cm = [8.4, 4.4, 12.4, 13.6]           # zona para el ajuste local del dibujo: debe incluir líneas de alguna tabla, si no el ajuste se descoloca
caja_nota_cm = [17.24, 3.09, 20.24, 4.08]             # casilla CALIFICACIÓN
zona_nota_cm = [16.0, 2.2, 20.7, 4.7]

[nota]            # nota = total x escala / maximo, redondeada (mitades hacia arriba)
escala = 10
maximo = 12
decimales = 1

[[tabla]]         # una por tabla de la hoja de respuestas
nombre = "r1"
titulo = "Apartado 1 · ..."
origen_cm = [0.5, 5.0]
esquina = "Actividad"
ancho_cols_cm = [1.5, 1.5, 1.5]            # incluye la columna de etiquetas si etiquetas_filas (por omisión sí)
alto_filas_cm = [1.0, 1.0, 1.0]            # incluye la fila de cabecera si cabecera (por omisión sí)
filas = ["A", "B"]
columnas = ["1", "2"]
esperado = [["0", "3"], ["1", ""]]         # "" = la casilla va en blanco en la solución (se ignora al corregir)
alternativas = { "B.1" = ["7", ""] }       # otros valores aceptados; "" acepta el blanco
# opcionales: cabecera_textos, etiquetas_texto, id_plantilla ("{nombre}.{fila}.{col}"), grupo, distintas = true

[[pregunta]]
id = "p1"
maximo = 2
[[pregunta.regla]]
tipo = "escala_columnas"                   # todo_o_nada | por_casilla | escala_errores | escala_columnas
pts = [2, 1.5, 1, 0]
casillas = ["r1.*.*"]                      # ids o patrones (fnmatch)
agrupar_por = "ultimo"
```

La carga valida dimensiones, ids duplicados, patrones sin casillas y que las reglas no sumen más que el máximo de la pregunta.

## 2. Flujo

```bash
cd src
python -m pmule_examen generar ../notebooks/examenes/aero_2026/ficha.toml --salida /tmp/aero --lyx
# (imprimir, examen, escanear a 300 dpi como N-APELLIDOS.png, transcribir a leido.tsv: alumno_n alumno casilla respuesta)
python -m pmule_examen evaluar FICHA leido.tsv --salida respuestas.tsv
python -m pmule_examen corregir FICHA respuestas.tsv --pdf /tmp/aero/aero_2026.pdf --escaneos escaneos/ --salida corregidas/
python -m pmule_examen puntuar FICHA respuestas.tsv --ajustes ajustes_manuales.tsv --salida . --dibujar \
    --pdf /tmp/aero/aero_2026.pdf --escaneos escaneos/ --corregidas corregidas/
python -m pmule_examen informes FICHA --puntuaciones puntuaciones.tsv --alumnos alumnos.csv --salida .
```

Un «?» en la transcripción es una casilla ilegible: puntúa como correcta y, si cambiara la nota con el valor contrario, la puntuación sale en naranja.
Un `ajustes_manuales.tsv` (`n pregunta valor motivo`) manda sobre el criterio de esa pregunta.

### Marcas de calibración y código de hoja

La plantilla EIIIA imprime cuatro cuadrados negros de 0,3 cm dentro de las esquinas del marco y, en la cabecera
(entre el logo y el cajetín), un código QR con `<id del examen>|<n.º de hoja>` (`generar` pone el `id` de la ficha).

- `escaneo.registra` parte de las cuatro marcas (`detecta_marcas`, homografía) y afina por contenido; si falta alguna,
  o así no correlaciona, vuelve al registro solo por contenido, de modo que los escaneos antiguos (sin marcas) se corrigen igual.
- `corregir` lee el QR (`identifica_hoja`); si es de otro examen lanza `RegistroFallido`. Un QR ilegible o ausente no es error.
- Las marcas están a 0,55 cm del borde de la hoja: el escáner no debe recortar ni desplazar más de ~1 cm.
- Si se mueven las marcas en la plantilla, hay que cambiar `MARCAS_CM` (y `ZONA_CODIGO_CM` para el QR) en `escaneo.py`.
- El `id` de la ficha no puede llevar `|`.

## 3. Datos de alumnos

No entran nunca en el repo: trabaja en una carpeta fuera de él (`~/examen_<id>/`). `.gitignore` bloquea `escaneos/`, `respuestas*.tsv`,
`puntuaciones*.tsv`, `notas*.tsv` y `carga_moodle*.csv`.

## 4. Tests

`make test-examen` (solo este paquete) o `make test-fast` (todo). Los tests de corrección usan imágenes sintéticas; los de `aero_2026`
comprueban que la ficha reproduce las 111 casillas y cajas del examen real (`src/tests_examen/aero_2026_celdas.json`).
