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

## Fuera de alcance de esta fase
Fondahl + `_simplify_local` (grafo de flechas con ficticias, necesario para dibujar PERT/Roy) y el resto de la capa de dibujo siguen en Python/NetworkX.
Las diferencias con numpy: empates casi exactos en coma flotante (`np.isclose` sobre rutas vs. tolerancia relativa sobre la holgura); con duraciones enteras coinciden.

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
- **Rutas «atajo».** `path_matrix` enumera rutas del grafo de flechas simplificado, que puede contener rutas que se saltan una actividad
  (p. ej. T003→T005→T009→T012 con T005→T009 sólo transitiva). `Project.routes()` da las cadenas del DAG de actividades. Con
  duraciones > 0 un atajo nunca empata con la ruta completa, así que τ, rutas críticas y sensibilidad coinciden; con actividades de
  duración nula puede cambiar el reparto de la sensibilidad (empate con el atajo).
- **Empates en coma flotante.** `np.isclose` sobre longitudes de ruta (rtol 1e-5) frente a holgura relativa 1e-9: con duraciones
  enteras coinciden; con reales se han visto diferencias ~1e-5 en la sensibilidad media de Monte Carlo.

## Integración en pmule.py (hecha)
`import pmule_rs` es opcional: sin la extensión todo sigue en Python. `PMULE_RS=0` (sólo Python), `force` (Rust siempre; sirve para
comparar motores) o `auto` (por defecto). `pmule.motor()` dice qué motor hay activo.
- `ProjectGraph.tau`, `tau_sensitivity`, `monte_carlo`: en modo auto usan Rust sólo con más de 2 000 rutas (`_UMBRAL_RUTAS`), donde la
  matriz R es costosa; con pocas rutas se conserva el cálculo clásico (resultados idénticos a las versiones anteriores).
- `_planificar_paralelo` (y con él `asignar_multi`, `monte_carlo_recursos`, `crashing_recursos`...): Rust con 150 o más actividades;
  mismas decisiones, mismo orden de los diccionarios, misma traza y misma carga.
- Siguen en Python: `critical_path` (los nombres «Ruta_k» dependen de enumerar todas las rutas), criticidad blanda (ya es DP en numpy
  y su orden de salida lo fija `RoyDAG`), construcción del grafo de flechas (Fondahl + `_simplify_local`).
- Tests: `src/test_rust_acelerador.py` (compara motores); `rust/tests/run_modos.sh` pasa la batería rápida con `PMULE_RS=0|auto|force`
  (980 pruebas + 370 subpruebas en cada modo; no incluye `tests_ejercicios`, los cuadernos).
- Con duraciones reales, τ y la sensibilidad de Monte Carlo coinciden con el cálculo por R salvo el redondeo del último dígito y los empates
  casi exactos (ver «Diferencias»).

## Pendiente
Fondahl + `_simplify_local` en Rust (mismo orden de nodos y de ficticias que NetworkX), crashing/Ackoff (corte mínimo), caché de R en
`ProjectGraph`, wheel manylinux x86_64 para legio2 y CI, ejecutar `tests_ejercicios` (cuadernos) en los tres modos.
