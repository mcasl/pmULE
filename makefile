.PHONY: sync dev lsp lab kernel clean test test-fast test-examen golden test-colecciones colecciones lecciones rapido
sync:
	uv sync --frozen

dev:
	uv sync --group dev --group examen

lsp:
	uv sync --group lsp

kernel: dev
	uv run python -m ipykernel install --user --name=pmule --display-name="pmULE"

lab: sync dev lsp
	uv run jupyter lab

clean:
	rm -rf .venv
	uv cache clean


# Suite completa: unitarios (src/test_*.py) + regresión de cuadernos (src/tests_ejercicios)
test: dev
	cd src && ../.venv/bin/python -m pytest . -q -p no:cacheprovider

# Solo unitarios (segundos); omite la ejecución de los 24 cuadernos
test-fast: dev
	cd src && ../.venv/bin/python -m pytest . -q -p no:cacheprovider --ignore=tests_ejercicios

# Solo el paquete de exámenes (pmule_examen)
test-examen: dev
	cd src && ../.venv/bin/python -m pytest test_pmule_examen_*.py -q -p no:cacheprovider

# Regenera los golden de los cuadernos (tras un cambio deliberado de comportamiento)
golden: dev
	cd src && ../.venv/bin/python -m tests_ejercicios.make_golden --all

# Ejecución rápida de cuadernos sin LaTeX ni graphviz (segundos): comprueba que no fallan y muestra en texto
# lo que vería el alumno. Uso: make rapido CUADERNOS="notebooks/colecciones/05_holguras/*.py" [OPCIONES=--solo-errores]
rapido:
	.venv/bin/python -m scripts.colecciones.ejecuta_rapido $(OPCIONES) $(CUADERNOS)

# Colecciones de ejercicios cortos (scripts/colecciones): comprobación de todas las variantes (sin ejecutar cuadernos)
test-colecciones: dev
	.venv/bin/python -m pytest scripts/colecciones/test_plantillas.py -q -p no:cacheprovider

colecciones: dev
	.venv/bin/python -m scripts.colecciones.generador

# Lecciones (teoría de cada colección): notebooks/colecciones/lecciones/*.qmd -> docs/colecciones/lecciones/
lecciones:
	./render_lecciones.sh
