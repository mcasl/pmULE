"""El repo no debe llevar datos de alumnos ni rutas absolutas en el motor de hoja de examen."""
import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

IGNORADOS = [
    "escaneos/1-X.png", "respuestas.tsv", "respuestas_alumnos.tsv", "puntuaciones.tsv", "notas.tsv",
    "carga_moodle.csv",
    "plantillas_examen/oxfordA4.sty", "plantillas_examen/remarkable_Oxford_azul.pdf",
    "plantillas_examen/hoja_de_examen_DP_oxfordA4.lyx", "plantillas_examen/hoja_de_examen_DP_oxford_rm.lyx",
]


def test_gitignore_bloquea_datos():
    for ruta in IGNORADOS:
        r = subprocess.run(["git", "check-ignore", "-q", ruta], cwd=RAIZ)
        assert r.returncode == 0, f"{ruta} debería estar ignorado por git"


def test_motor_sin_rutas_absolutas():
    ficheros = [RAIZ / "src/hoja_examen.py", RAIZ / "src/hoja_examen_flujo.py", RAIZ / "src/hoja_examen_nb.py",
                RAIZ / "scripts/hoja_examen_lote.py"]
    for f in ficheros:
        assert "/Users/" not in f.read_text(encoding="utf-8"), f"{f.name} lleva una ruta absoluta"


def test_lote_solo_perfil_EIIIA():
    txt = (RAIZ / "scripts/hoja_examen_lote.py").read_text(encoding="utf-8")
    assert "oxford" not in txt and "remarkable" not in txt
    assert (RAIZ / "plantillas_examen/EIIIA/hoja_examen_EIIIA.lyx").exists()
