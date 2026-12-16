"""Registro del escaneo con la plantilla y círculos rojos, con imágenes sintéticas."""
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np                                                    # noqa: E402

from pmule_examen.corregir import corrige_alumno, corrige_lote        # noqa: E402
from pmule_examen.escaneo import RegistroFallido, registra            # noqa: E402
from pmule_examen.ficha import carga_ficha                            # noqa: E402

PX = 300 / 2.54
ANCHO, ALTO = 2480, 3508

FICHA = """
[examen]
id = "sint"
origen_hoja_cm = [0.0, 0.0]

[nota]
escala = 10
maximo = 2
decimales = 1

[[tabla]]
nombre = "t"
origen_cm = [2.0, 5.0]
ancho_cols_cm = [2.0, 3.0, 3.0]
alto_filas_cm = [1.0, 1.5, 1.5]
filas = ["A", "B"]
columnas = ["1", "2"]
esperado = [["5", "6"], ["7", "8"]]

[[pregunta]]
id = "p1"
maximo = 2
[[pregunta.regla]]
tipo = "por_casilla"
pts = [0.5]
casillas = ["t.*"]
"""


def plantilla_sintetica(ficha):
    img = np.full((ALTO, ANCHO), 255, np.uint8)
    for k in range(int(ANCHO / (0.5 * PX)) + 1):                       # rejilla cada 0,5 cm
        x = int(round(k * 0.5 * PX))
        cv2.line(img, (x, 0), (x, ALTO - 1), 150, 2)
    for k in range(int(ALTO / (0.5 * PX)) + 1):
        y = int(round(k * 0.5 * PX))
        cv2.line(img, (0, y), (ANCHO - 1, y), 150, 2)
    cv2.rectangle(img, (int(1.0 * PX), int(1.0 * PX)), (int(19.0 * PX), int(26.0 * PX)), 0, 7)   # marco asimétrico
    cv2.line(img, (int(1.0 * PX), int(14.0 * PX)), (int(9.0 * PX), int(14.0 * PX)), 0, 7)
    cv2.line(img, (int(12.0 * PX), int(8.0 * PX)), (int(12.0 * PX), int(20.0 * PX)), 0, 7)
    for c in ficha.casillas.values():
        x0, y0, x1, y1 = (int(v * PX) for v in c.caja_cm)
        cv2.rectangle(img, (x0, y0), (x1, y1), 0, 5)
    return img


def escaneo_de(plantilla, dx=9, dy=-6, grados=1.0, tinta=()):
    """Plantilla girada y desplazada, con tinta (texto) en los puntos de plantilla indicados (cm)."""
    M = cv2.getRotationMatrix2D((ANCHO / 2, ALTO / 2), grados, 1.0)
    M[:, 2] += (dx, dy)
    img = plantilla.copy()
    for (xcm, tcm, txt) in tinta:
        cv2.putText(img, txt, (int(xcm * PX), int(tcm * PX)), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 6)
    return cv2.warpAffine(img, M, (ANCHO, ALTO), borderValue=255), M


@pytest.fixture(scope="module")
def mundo(tmp_path_factory):
    d = tmp_path_factory.mktemp("sint")
    (d / "f.toml").write_text(FICHA, encoding="utf-8")
    ficha = carga_ficha(d / "f.toml")
    pl = plantilla_sintetica(ficha)
    return d, ficha, pl


def rojo(img):
    return (img[..., 2].astype(int) > 150) & (img[..., 1] < 110) & (img[..., 0] < 110)


def test_registro_recupera_desplazamiento(mundo):
    _, _, pl = mundo
    esc, M = escaneo_de(pl)
    H, cc, _ = registra(esc, pl)
    esquinas = np.array([[0.5 * PX, 0.5 * PX, 1], [18 * PX, 2 * PX, 1], [2 * PX, 25 * PX, 1], [18 * PX, 25 * PX, 1]]).T
    real = M @ esquinas
    est = H @ esquinas
    est = est[:2] / est[2]
    err_mm = np.abs(est - real).max() / PX * 10
    assert cc > 0.5 and err_mm < 0.5


def test_circulo_dentro_de_casilla_mal(mundo):
    d, ficha, pl = mundo
    x0, y0, x1, y1 = ficha.casillas["t.A.1"].caja_cm
    esc, M = escaneo_de(pl, tinta=[(x0 + 0.5, y1 - 0.4, "7")])
    cv2.imwrite(str(d / "1-X.png"), esc)
    estados = {i: "ok" for i in ficha.casillas} | {"t.A.1": "mal"}
    img, fallos = corrige_alumno(d / "1-X.png", estados, ficha, pl)
    ys, xs = np.nonzero(rojo(img))
    assert len(xs) > 300
    p = np.array([(x0 + x1) / 2 * PX, (y0 + y1) / 2 * PX, 1.0])
    cx, cy = M @ p
    assert abs(xs.mean() - cx) < 1.0 * PX and abs(ys.mean() - cy) < 1.0 * PX
    assert not fallos


def test_no_pinta_en_casilla_ok(mundo):
    d, ficha, pl = mundo
    esc, _ = escaneo_de(pl)
    cv2.imwrite(str(d / "2-X.png"), esc)
    img, _ = corrige_alumno(d / "2-X.png", {i: "ok" for i in ficha.casillas}, ficha, pl)
    assert rojo(img).sum() == 0


def test_registro_flojo_falla_con_mensaje(mundo):
    d, ficha, pl = mundo
    ruido = np.random.default_rng(0).integers(0, 255, (ALTO, ANCHO), dtype=np.uint8)
    cv2.imwrite(str(d / "3-X.png"), ruido)
    with pytest.raises(RegistroFallido, match="correlación"):
        corrige_alumno(d / "3-X.png", {i: "mal" for i in ficha.casillas}, ficha, pl)


def test_alumno_sin_filas_avisa_y_sigue(mundo, tmp_path):
    d, ficha, pl = mundo
    esc, _ = escaneo_de(pl)
    esc_dir = tmp_path / "esc"
    esc_dir.mkdir()
    cv2.imwrite(str(esc_dir / "1-UNO.png"), esc)               # con filas
    cv2.imwrite(str(esc_dir / "2-DOS.png"), esc)               # sin filas en el TSV
    tsv = tmp_path / "respuestas.tsv"
    filas = ["alumno_n\talumno\tcasilla\trespuesta\tesperado\testado"]
    filas += [f"1\tUNO\t{i}\t0\t0\t{'mal' if i == 't.A.1' else 'ok'}" for i in ficha.casillas]
    filas += ["9\tFANTASMA\tt.A.1\t0\t0\tmal"]                  # sin escaneo
    tsv.write_text("\n".join(filas) + "\n", encoding="utf-8")
    avisos = corrige_lote(ficha, pl, esc_dir, tsv, tmp_path / "corregidas")
    assert (tmp_path / "corregidas/1-UNO.png").exists() and not (tmp_path / "corregidas/2-DOS.png").exists()
    assert any("2" in a and "sin filas" in a for a in avisos)
    assert any("9" in a and "sin escaneo" in a for a in avisos)
