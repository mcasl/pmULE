# pmule_rs — diseño del núcleo Rust

Objetivo: acelerar lo esencial de pmULE (todo salvo TikZ y la visualización) sin NetworkX/pandas en el camino caliente.
Python sigue siendo la referencia (oráculo de los tests) y el respaldo cuando `pmule_rs` no está instalado.

## Estructuras de datos
| Qué | Python hoy | Rust |
|---|---|---|
| Actividades | nombres `str` en dict/set | índice `u32`; los nombres sólo viven en la frontera (`Project`) |
| Grafo | `nx.DiGraph` (flechas, ficticias) | `Dag` de actividades (AoN) en orden topológico; predecesoras y sucesoras en CSR (`u32`) |
| Predecesoras distantes | dict de `set[str]` | `BitMat` n×⌈n/64⌉ de `u64`; cierre = un OR por arista; reducción = `fila & !OR(filas de las predecesoras)` |
| Duraciones | `pd.Series` | `&[f64]` o `&[i64]` (hipótesis de duraciones enteras: CPM exacto) |
| Réplicas | matriz (réplicas×actividades) y R | matriz (actividades×réplicas) por bloques de columnas; no se construye R |
| Rutas | matriz R (exponencial en nº de rutas) | contadores de rutas por DP (f64); enumeración sólo bajo petición y con tope |

## Algoritmos
- Orden topológico determinista (Kahn con montículo por nombre). Ciclo → `ValueError` con el ciclo.
- CPM genérico `Num` (f64 / i64): ES, EF, LS, LF, holgura total y libre, τ. Críticas: holgura ≈ 0.
- Lotes: EF/LS/máscara fusionados por bloques de columnas, paralelos con rayon (sin copiar T: se lee por `orig[i]`).
- τ, sensibilidad ∂τ/∂tᵢ y camino crítico **sin enumerar rutas**: nº de rutas críticas por nodo = ca·cb sobre el subgrafo de arcos «ajustados».
- Criticidad blanda: logsumexp por DP, columnas = valores de β, paralelo.
- Planificación en paralelo con recursos (réplica de `_planificar_paralelo`) y versión por lotes para Monte Carlo con recursos.
- **Nodos `start`/`finish` explícitos** (`Project.nodes()`, `edges()`, `sources()`, `sinks()`): el DAG interno de actividades no los almacena (cada uno sería una fila más
  de bitsets y de contadores para nada), pero la vista pública sí los tiene, como en la teoría. Nombres configurables y error si chocan con una actividad.
- **CPM con desfases** (`cpm_lags`, `lags.rs`): arcos start→i (disponibilidad), j→finish (plazo de entrega) y precedencias con desfase;
  τ = ‖R′·t + R_prec·ℓ‖∞ por DP, y fracción de rutas críticas por nudo y por arco (∂τ/∂tᵢ y ∂τ/∂ℓ) sin enumerar rutas.
- Expuesto en Python: `ProjectGraph.tau(d, lags=)`, `tau_sensitivity(d, lags=)`, `lag_sensitivity(d, lags)` y `edges_roy()` (claves `("start", a)`, `(a, b)`, `(a, "finish")`). Con pocas rutas (o `PMULE_RS=0`) se calcula enumerando las cadenas de R′ en Python; con muchas rutas (o `force`) con `cpm_lags` en Rust. Tests: `src/test_lags.py`.
- **Fondahl** (`fondahl_rs.rs`, `fondahl`): construcción directa del grafo de flechas, mismas listas de arcos que `fondahl_construct`.
- **Simplificación de ficticias** (`simplify.rs`, `simplify_ops`): el motor de decisiones de `_simplify_local` (conjuntos A(n) como bitsets,
  contraer/eliminar en orden alfabético de ficticias). Devuelve la lista de operaciones aceptadas y Python las reproduce con las mismas llamadas
  de networkx, de modo que el grafo final (nudos, arcos y su orden) es idéntico; se comprueba con grafos aleatorios.

## Fuera de alcance de esta fase
El dibujo (PERT/Roy, TikZ, Gantt) y la capa de tablas de pandas siguen en Python/NetworkX.
Empates en coma flotante: Python y Rust usan la misma tolerancia relativa 1e-9 (sobre la longitud de ruta en Python, sobre la holgura en Rust).

## Estado y resultados (2-nov-2026, Mac Intel 4 núcleos / 8 hilos)
Implementado y verificado contra `pmule.py` (`tests/test_oracle.py`: 190 pasan, 8 se saltan por exceso de rutas para el oráculo basado en R):
`Project` (tabla → orden topológico, ciclos, cierre transitivo por bitsets, predecesoras inmediatas/distantes), CPM entero y real,
lotes (`batch_tau`, `batch_critical_mask`, `batch_sensitivity`), criticidad blanda, conteo/enumeración de rutas y rutas críticas,
planificación con recursos (una instancia y lote). Benchmark: `tests/bench_core.py`.

| Operación | Python | Rust |
|---|---|---|
| Tabla → inmediatas + distantes, n = 3 000 / 5 000 | 0,88 s / 2,36 s | 13 ms / 23 ms (n = 20 000: 163 ms) |
| CPM de una instancia, n = 3 000 | 12,6 ms | 0,2 ms |
| Planificación con recursos, n = 100 | 13,3 ms | 0,11 ms (lote: 25 µs/réplica) |
| Sensibilidad Monte Carlo, n = 3 000 | exige R (exponencial) | 34 µs/réplica, sin R |

## Diferencias conocidas con pmULE
- Resueltas (2-nov-2026): `path_matrix(dummies=False)` es ya la R′ canónica (cadenas maximales del Roy reducido, sin atajos) y los empates en coma flotante usan en Python la misma tolerancia relativa 1e-9 que Rust. No quedan casos en que el acelerador deba ceder a Python por diferencias de resultado.

## Integración en pmule.py (hecha)
`import pmule_rs` es opcional: sin la extensión todo sigue en Python. `PMULE_RS=0` (sólo Python), `force` (Rust siempre que se pueda; **por defecto desde el 3-nov**) o `auto` (sólo donde Python es costoso). `pmule.motor()` dice qué motor hay activo.
- `ProjectGraph.tau`, `tau_sensitivity`, `monte_carlo`: en modo auto usan Rust sólo con más de 2 000 rutas (`_UMBRAL_RUTAS`), donde la
  matriz R es costosa; con pocas rutas se conserva el cálculo clásico (resultados idénticos a las versiones anteriores).
- `_planificar_paralelo` (y con él `asignar_multi`, `monte_carlo_recursos`, `crashing_recursos`...): Rust siempre (umbral 0);
  mismas decisiones, mismo orden de los diccionarios, misma traza y misma carga.
- Siguen en Python: `critical_path` (los nombres «Ruta_k» dependen de enumerar todas las rutas), criticidad blanda (ya es DP en numpy
  y su orden de salida lo fija `RoyDAG`), el relabel y la creación del `nx.DiGraph` (~0,2 s con 3 000 actividades).
- Construcción del grafo de flechas: `fondahl_construct` (Rust siempre, `_UMBRAL_ACTIVIDADES_FONDAHL = 0`) y `_simplify_local` (Rust siempre, `_UMBRAL_ARCOS_SIMPLIFY = 0`). Las dos
  dan exactamente lo mismo que Python (listas de arcos y grafo final idénticos; tests con 200 y 150 casos aleatorios). Además `create_project_fondahl` ya no copia
  tres veces el `nx.DiGraph` (`ProjectGraph._adopta`), y Python ordena las predecesoras por nombre al emitir ficticias (antes dependía del orden de un `frozenset`).
  `create_project` (`rust/tests/bench_crear.py`), n = 3 000: 1,46 s → 0,65 s (sólo Python) → 0,25 s (Rust); n = 5 000: 3,42 → 1,43 → 0,47 s.
- `ProjectGraph.ackoff`: `pmule_rs.ackoff` (`rust/src/ackoff.rs`) calcula todos los cortes del procedimiento (rutas críticas por paso y corte de menor
  coste). Es una búsqueda ramificada con cota que devuelve exactamente el corte que `min` sobre `product(*filas)` (el primero en el orden del
  producto entre los de igual coste, `inf` incluido). Sólo con duraciones, periodos y costes enteros (si no, Python); umbral 0 (`_UMBRAL_RUTAS_ACKOFF`). Python conserva la tabla con estilo y los `report`. `rust/tests/bench_ackoff.py`: 264 rutas, 10 pasos,
  3,07 → 0,43 s (lo que queda es pandas).
- **Umbrales (3-nov).** `rust/tests/bench_umbrales.py` mide el cruce Python/Rust en frío (caché de `Project` vacía). Mac y legio2 coinciden: Rust gana ya con
  el tamaño más pequeño probado (planificador 1,6-12×, Fondahl 1,4-1,7×, simplificación 1,2-1,9×, Ackoff 2,4-7,9×), así que los cuatro umbrales valen 0 (se
  conservan las constantes). Siguen con umbral `_UMBRAL_RUTAS = 2 000` `tau`, `tau_sensitivity` y `monte_carlo`: con duraciones reales difieren en el último dígito del cálculo por R.
- Tests: `src/test_rust_acelerador.py` (compara motores); `rust/tests/run_modos.sh` pasa la batería rápida con `PMULE_RS=0|auto|force`
  (980 pruebas + 370 subpruebas en cada modo; no incluye `tests_ejercicios`, los cuadernos).
- Con duraciones reales, τ y la sensibilidad de Monte Carlo coinciden con el cálculo por R salvo el redondeo del último dígito.

## Pendiente
Construir el `nx.DiGraph` final sin pasar por networkx (relabel topológico), 
`crashing_recursos` (usa el planificador, ya en Rust) y `_ruta_crashing` (llama a `ackoff` con r = 1, 2, … y cada vez recomienza desde el paso 0),
caché de R en `ProjectGraph`, CI (la rueda manylinux2014 ya se compila en legio2 con `rust/legio2/rueda_apptainer.sh`).
