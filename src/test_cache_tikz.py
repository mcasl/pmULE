"""Caché de fotogramas TikZ en un único fichero SQLite (y su fusión), sin LaTeX: la compilación se simula."""
import gzip
import importlib.util
import os
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pmule

_RUTA_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "cluster" / "fusiona_cache_tikz.py"
_spec = importlib.util.spec_from_file_location("fusiona_cache_tikz", _RUTA_SCRIPT)
fusiona_cache_tikz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fusiona_cache_tikz)

CODS = [rf"\begin{{tikzpicture}}\node {{{i}}};\end{{tikzpicture}}" for i in range(5)]


class CacheTikzSqlite(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.llamadas = []

        def falso(codigos, librerias="calc,arrows.meta", guardar=None, plano=False):
            self.llamadas.append(list(codigos))
            return [f"<svg>{c}</svg>" for c in codigos]

        for p in (mock.patch.object(pmule, "_compila_tikz", falso),
                  mock.patch.object(pmule, "_version_latex", lambda: "latex-falso"),
                  mock.patch("shutil.which", lambda exe: "/usr/bin/" + exe)):
            p.start()
            self.addCleanup(p.stop)

    def _con(self, **env):
        base = {"PMULE_TIKZ_JOBS": "1"}
        base.update(env)
        return mock.patch.dict(os.environ, base)

    def _quita_nuevas(self):
        os.environ.pop("PMULE_TIKZ_NUEVAS", None)

    def test_un_fichero_sqlite_actua_de_cache(self):
        db = self.dir / "tikz.sqlite"
        with self._con(PMULE_TIKZ_CACHE=str(db)):
            self._quita_nuevas()
            a = pmule._svgs_de_tikz(CODS)
            self.assertEqual(len(self.llamadas), 1)
            self.assertEqual(pmule._svgs_de_tikz(CODS), a)         # desde la caché
            self.assertEqual(len(self.llamadas), 1)
            self.assertEqual(pmule._svgs_de_tikz(CODS + [r"\begin{tikzpicture}\node {z};\end{tikzpicture}"])[:5], a)
            self.assertEqual(len(self.llamadas[-1]), 1)             # sólo compila el nuevo
        self.assertTrue(db.exists())
        self.assertEqual(sum(1 for _ in self.dir.glob("*.svg.gz")), 0)   # no deja ficheros sueltos

    def test_con_nuevas_no_se_toca_el_principal_y_la_fusion_lo_actualiza(self):
        principal = self.dir / "tikz.sqlite"
        nuevas = self.dir / "nuevas"
        with self._con(PMULE_TIKZ_CACHE=str(principal), PMULE_TIKZ_NUEVAS=str(nuevas / "7_1.sqlite")):
            a = pmule._svgs_de_tikz(CODS)
        self.assertFalse(principal.exists())                       # las tareas sólo escriben su fichero
        self.assertTrue((nuevas / "7_1.sqlite").exists())
        # otra tarea con su propio fichero repite los mismos fotogramas y alguno más
        with self._con(PMULE_TIKZ_CACHE=str(principal), PMULE_TIKZ_NUEVAS=str(nuevas / "7_2.sqlite")):
            pmule._svgs_de_tikz(CODS[:2] + [r"\begin{tikzpicture}\node {extra};\end{tikzpicture}"])
        n = fusiona_cache_tikz.fusiona(principal, nuevas)
        self.assertEqual(n, 6)                                     # 5 + 1 extra; los repetidos no cuentan
        self.assertEqual(list(nuevas.glob("*.sqlite")), [])        # se borran al fusionar
        self.llamadas.clear()
        with self._con(PMULE_TIKZ_CACHE=str(principal)):
            self._quita_nuevas()
            self.assertEqual(pmule._svgs_de_tikz(CODS), a)
        self.assertEqual(self.llamadas, [])                        # todo desde el principal

    def test_las_lecturas_de_una_tarea_ven_el_principal_y_lo_propio(self):
        principal = self.dir / "tikz.sqlite"
        with self._con(PMULE_TIKZ_CACHE=str(principal)):
            self._quita_nuevas()
            pmule._svgs_de_tikz(CODS[:3])
        self.llamadas.clear()
        with self._con(PMULE_TIKZ_CACHE=str(principal), PMULE_TIKZ_NUEVAS=str(self.dir / "n.sqlite")):
            pmule._svgs_de_tikz(CODS)                              # 3 del principal, 2 se compilan
            self.assertEqual([len(x) for x in self.llamadas], [2])
            pmule._svgs_de_tikz(CODS)                              # los 2 nuevos salen del fichero de la tarea
            self.assertEqual([len(x) for x in self.llamadas], [2])

    def test_importa_una_carpeta_de_svg_gz(self):
        carpeta = self.dir / "vieja"
        carpeta.mkdir()
        with self._con(PMULE_TIKZ_CACHE=str(carpeta)):
            self._quita_nuevas()
            a = pmule._svgs_de_tikz(CODS)                          # caché por carpeta (formato antiguo)
        self.assertEqual(len(list(carpeta.glob("*.svg.gz"))), 5)
        db = self.dir / "tikz.sqlite"
        self.assertEqual(fusiona_cache_tikz.importa(db, carpeta), 5)
        self.assertEqual(fusiona_cache_tikz.importa(db, carpeta), 0)   # repetir no añade nada
        self.llamadas.clear()
        with self._con(PMULE_TIKZ_CACHE=str(db)):
            self._quita_nuevas()
            self.assertEqual(pmule._svgs_de_tikz(CODS), a)
        self.assertEqual(self.llamadas, [])

    def test_una_fila_corrupta_se_recompila(self):
        db = self.dir / "tikz.sqlite"
        with self._con(PMULE_TIKZ_CACHE=str(db)):
            self._quita_nuevas()
            a = pmule._svgs_de_tikz(CODS)
        con = sqlite3.connect(db)
        con.execute("UPDATE fotogramas SET svg = ?", (b"no es gzip",))
        con.commit()
        con.close()
        self.llamadas.clear()
        with self._con(PMULE_TIKZ_CACHE=str(db)):
            self._quita_nuevas()
            self.assertEqual(pmule._svgs_de_tikz(CODS), a)
        self.assertEqual(len(self.llamadas), 1)

    def test_el_contenido_se_guarda_comprimido(self):
        db = self.dir / "tikz.sqlite"
        with self._con(PMULE_TIKZ_CACHE=str(db)):
            self._quita_nuevas()
            pmule._svgs_de_tikz(CODS[:1])
        con = sqlite3.connect(db)
        (blob,) = con.execute("SELECT svg FROM fotogramas").fetchone()
        con.close()
        self.assertEqual(gzip.decompress(blob).decode("utf-8"), f"<svg>{CODS[0]}</svg>")

    def test_fusiona_sin_novedades_no_crea_nada(self):
        self.assertEqual(fusiona_cache_tikz.fusiona(self.dir / "tikz.sqlite", self.dir / "no_existe"), 0)
        self.assertFalse((self.dir / "tikz.sqlite").exists())


if __name__ == "__main__":
    unittest.main()
