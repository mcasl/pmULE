"""Marca para los tests que compilan LaTeX (pdflatex): se saltan si el ordenador no lo tiene (p. ej. el clúster legio2).

Uso (vale con unittest y con pytest):
    from requiere_latex import requiere_pdflatex

    @requiere_pdflatex
    def test_algo(self): ...
"""
import shutil
import unittest

requiere_pdflatex = unittest.skipUnless(shutil.which("pdflatex") is not None,
                                        "hace falta pdflatex (LaTeX) para este test")
