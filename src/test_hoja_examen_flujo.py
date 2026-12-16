"""Tests de hoja_examen_flujo y hoja_examen_nb: Markdown → LaTeX, espaciado del flujo, tablas partidas, fórmulas."""
import base64

import numpy as np
import pandas as pd
import pytest

from hoja_examen import formula_celdas
from hoja_examen_flujo import Flujo, esc, inline, md_a_items
from hoja_examen_nb import _ids_de, lee_celdas


class TestMarkdown:
    def test_negrita_cursiva_codigo_y_formulas(self):
        t = inline("**a** y *b* con `x_1` y $x_1 \\ge 2$ 50 %")
        assert r"\textbf{a}" in t and r"\emph{b}" in t and r"\texttt{x\_1}" in t
        assert r"$x_1 \ge 2$" in t and r"50 \%" in t

    def test_simbolos_unicode(self):
        assert r"$\times$" in esc("3 × 4") and r"$\le$" in esc("a ≤ b")
        assert "−" not in inline("$a − b$")

    def test_elementos(self):
        md = "## Título\n\nUna línea\nsigue.\n\n- uno\n- dos\n  continúa\n\n$$ x = \\frac{1}{2} $$\n\n{{< pagebreak >}}\n"
        tipos = [t for t, _ in md_a_items(md)]
        assert tipos == ["titulo", "par", "vineta", "vineta", "formula", "salto"]
        items = md_a_items(md)
        assert items[1][1] == "Una línea sigue."
        assert items[3][1] == "dos continúa"

    def test_tabla_markdown(self):
        items = md_a_items("| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n")
        assert items[0][0] == "tabla" and list(items[0][1].columns) == ["a", "b"] and len(items[0][1]) == 2

    def test_html_suelto_se_ignora(self):
        assert md_a_items("<style>.x{}</style>\n\ntexto") == [("par", "texto")]


class TestFlujo:
    def texto(self, f):
        return "".join(f.partes)

    def test_linea_de_aire_entre_texto_y_bloque_y_titulo(self, tmp_path):
        f = Flujo(tmp_path)
        f.titulo("T")
        f.par("a")
        f.par("b")                                     # texto seguido: sin aire
        f.tabla(pd.DataFrame({"x": [1, 2]}), "t")
        f.par("c")
        f.titulo("U")
        t = self.texto(f)
        assert t.count("\\vskip\\baselineskip") == 3   # antes de la tabla, después y antes del 2.º título
        assert t.index("\\noindent\\textbf") < t.index("\\noindent a")
        assert "\\noindent a\\par\n\\noindent b" in t

    def test_sin_aire_al_principio_ni_tras_el_titulo(self, tmp_path):
        f = Flujo(tmp_path)
        f.titulo("T")
        f.tabla(pd.DataFrame({"x": [1]}), "t")
        assert "\\vskip" not in self.texto(f)

    def test_salto_reinicia(self, tmp_path):
        f = Flujo(tmp_path)
        f.par("a")
        f.salto()
        f.tabla(pd.DataFrame({"x": [1]}), "t")
        assert "\\vskip" not in self.texto(f)

    def test_tabla_ancha_va_apaisada(self, tmp_path):
        df = pd.DataFrame({f"columna larga {i}": ["valor bastante largo"] for i in range(6)})
        f = Flujo(tmp_path)
        f.par("antes")
        f.tabla(df, "t")
        t = self.texto(f)
        assert t.count("\\input{") == 1 and t.count("\\newpage") == 2        # hoja propia, antes y después
        assert "rotate=90" in (tmp_path / "t.tex").read_text(encoding="utf-8")

    def test_tabla_mas_ancha_que_la_hoja_apaisada_se_reparte_en_columnas(self, tmp_path):
        df = pd.DataFrame({f"columna larga {i}": ["valor bastante largo"] for i in range(12)})
        f = Flujo(tmp_path)
        f.tabla(df, "t")
        assert self.texto(f).count("\\input{") >= 2

    def test_tabla_con_infinito(self, tmp_path):
        f = Flujo(tmp_path)
        f.tabla(pd.DataFrame({"x": [1.5, np.inf, -np.inf]}), "t")
        tex = (tmp_path / "t.tex").read_text(encoding="utf-8")
        assert "\\infty" in tex


class TestMatrices:
    def test_casillas_de_una_celda_con_marcas(self, tmp_path):
        cols = list("ABCDE")
        m = pd.DataFrame(np.eye(5, dtype=bool), index=cols, columns=cols)
        Flujo(tmp_path).tabla(m, "m")
        tex = (tmp_path / "m.tex").read_text(encoding="utf-8")
        assert "rectangle (3,-3.15)" in tex or "rectangle (3," in tex      # índice + 5 columnas = 6 celdas = 3 cm
        assert tex.count("{×}") == 5 or tex.count("\\times") == 5

    def test_matriz_de_rutas_con_unos(self, tmp_path):
        r = pd.DataFrame([[1, 0, 1], [0, 1, 1]], index=["Ruta_1", "Ruta_2"], columns=list("HIJ"))
        Flujo(tmp_path).tabla(r, "r")
        tex = (tmp_path / "r.tex").read_text(encoding="utf-8")
        assert tex.count("{1}") == 4


class TestFormula:
    def test_lineas_enteras(self):
        b = formula_celdas(r"\frac{a}{b}")
        assert b.n_filas == 2
        assert formula_celdas("a+b").n_filas == 1
        assert formula_celdas(r"a \\ b").n_filas == 2          # dos filas, sin fracciones
        assert "array" in formula_celdas(r"a \\ b").latex()
        assert formula_celdas(r"\frac12 \\ \frac13").n_filas == 4


class TestCuaderno:
    def test_ids_en_base64(self):
        tok = base64.b64encode(b'<svg data-tikz="7"/>').decode()
        html = f'<img src="data:image/svg+xml;base64,{tok}"> y <svg data-tikz="3"/>'
        assert sorted(_ids_de(html)) == [3, 7]

    def test_lee_celdas(self, tmp_path):
        p = tmp_path / "n.py"
        p.write_text("# ---\n# title: x\n# ---\n\n# %% [markdown]\n# ## Hola\n# texto\n\n# %%\nx = 1\n\n# %%\n# solo comentario\n")
        assert lee_celdas(p) == [("md", "## Hola\ntexto\n"), ("code", "x = 1\n")]


def test_tabla_enorme_se_trunca():
    import numpy as np
    import pandas as pd
    from hoja_examen_flujo import _trozos_de_tabla, MAX_FILAS_TABLA
    df = pd.DataFrame(np.random.rand(5000, 3).round(2), columns=list("ABC"))
    trozos = list(_trozos_de_tabla(df, {}))
    assert len(trozos) == 1
    assert "..." in "".join(str(t.textos) for t in trozos)


def test_numerica_ignora_puntos_suspensivos_y_alinea_operaciones():
    import pandas as pd
    from hoja_examen_flujo import _numerica
    assert _numerica(pd.Series(["14.90", "...", "15.90"]))
    assert _numerica(pd.Series(["(2 + 4×3)/6 = 3", "(1 + 4×2)/6 = 2"]))
    assert not _numerica(pd.Series(["D.C", "A.D.C", "—"]))


def test_encabezado_viaja_a_la_hoja_apaisada(tmp_path):
    import pandas as pd
    from hoja_examen_flujo import Flujo
    f = Flujo(tmp_path)
    f.par("Texto previo.")
    f.titulo("Gantt del proyecto")
    f.par("Dibuje el diagrama.")
    from hoja_examen import Bloque
    f.bloque(Bloque(n_filas=10, ancho_celdas=44, apaisado=True), "t")
    txt = "".join(f.partes)
    assert "Gantt del proyecto" not in txt              # ya no queda en la hoja anterior
    assert "Texto previo" in txt
    assert "Gantt del proyecto" in (tmp_path / "t.tex").read_text()
