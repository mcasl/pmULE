"""Marcas de calibración en las esquinas y código de hoja: detección, registro y comprobación del examen (imágenes sintéticas)."""
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np                                                    # noqa: E402

from pmule_examen.corregir import corrige_alumno                      # noqa: E402
from pmule_examen.escaneo import (CMPX, MARCA_CM, MARCAS_CM, RegistroFallido,  # noqa: E402
                                   detecta_marcas, identifica_hoja, registra)
from pmule_examen.ficha import carga_ficha                            # noqa: E402
from test_pmule_examen_corregir import ALTO, ANCHO, FICHA             # noqa: E402


def plantilla_con_marcas():
    img = np.full((ALTO, ANCHO), 255, np.uint8)
    for k in range(int(ANCHO / (0.5 * CMPX)) + 1):
        cv2.line(img, (int(k * 0.5 * CMPX), 0), (int(k * 0.5 * CMPX), ALTO - 1), 190, 2)
    for k in range(int(ALTO / (0.5 * CMPX)) + 1):
        cv2.line(img, (0, int(k * 0.5 * CMPX)), (ANCHO - 1, int(k * 0.5 * CMPX)), 190, 2)
    cv2.rectangle(img, (int(0.245 * CMPX), int(4.34 * CMPX)), (int(20.745 * CMPX), int(29.34 * CMPX)), 0, 4)
    cv2.line(img, (int(0.245 * CMPX), int(14 * CMPX)), (int(9 * CMPX), int(14 * CMPX)), 0, 6)
    lado = MARCA_CM * CMPX
    for cx, cy in MARCAS_CM:
        cv2.rectangle(img, (int(cx * CMPX - lado / 2), int(cy * CMPX - lado / 2)),
                      (int(cx * CMPX + lado / 2), int(cy * CMPX + lado / 2)), 0, -1)
    return img


def gira(img, grados, dx, dy):
    M = cv2.getRotationMatrix2D((ANCHO / 2, ALTO / 2), grados, 1.0)
    M[:, 2] += (dx, dy)
    return cv2.warpAffine(img, M, (ANCHO, ALTO), borderValue=255), M


def error_px(H, M):
    pts = np.array([[1 * CMPX, 5 * CMPX, 1], [19 * CMPX, 6 * CMPX, 1], [3 * CMPX, 20 * CMPX, 1], [18 * CMPX, 28 * CMPX, 1]]).T
    est = H @ pts
    return np.abs(est[:2] / est[2] - M @ pts).max()


def test_detecta_marcas_recupera_la_transformacion():
    esc, M = gira(plantilla_con_marcas(), 0.6, -8, 6)
    H = detecta_marcas(esc)
    assert H is not None and error_px(H, M) < 1.5


def test_sin_una_marca_no_hay_homografia():
    pl = plantilla_con_marcas()
    cx, cy = MARCAS_CM[2]
    cv2.rectangle(pl, (int((cx - 0.4) * CMPX), int((cy - 0.4) * CMPX)), (int((cx + 0.4) * CMPX), int((cy + 0.4) * CMPX)), 255, -1)
    assert detecta_marcas(pl) is None


def test_tinta_junto_a_una_marca_no_la_confunde():
    pl = plantilla_con_marcas()
    cx, cy = MARCAS_CM[0]
    cv2.putText(pl, "7", (int((cx + 0.6) * CMPX), int((cy + 0.3) * CMPX)), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 0, 12)
    esc, M = gira(pl, 0.5, -6, 5)
    assert error_px(detecta_marcas(esc), M) < 1.5


def test_registro_con_marcas_aguanta_un_giro_grande():
    pl = plantilla_con_marcas()
    esc, M = gira(pl, 0.8, -15, 10)
    H, cc, _ = registra(esc, pl)
    assert cc > 0.5 and error_px(H, M) < 3.0


def test_sin_marcas_sigue_funcionando_el_registro_por_contenido():
    pl = plantilla_con_marcas()
    lado = MARCA_CM * CMPX
    for cx, cy in MARCAS_CM:                                          # escaneos antiguos: sin marcas
        cv2.rectangle(pl, (int(cx * CMPX - lado), int(cy * CMPX - lado)), (int(cx * CMPX + lado), int(cy * CMPX + lado)), 255, -1)
    esc, M = gira(pl, 0.5, -9, 6)
    H, cc, _ = registra(esc, pl)
    assert cc > 0.5 and error_px(H, M) < 3.0


def con_codigo(img, texto):
    q = cv2.QRCodeEncoder.create().encode(texto)
    q = cv2.copyMakeBorder(cv2.resize(q, None, fx=7, fy=7, interpolation=cv2.INTER_NEAREST), 28, 28, 28, 28, cv2.BORDER_CONSTANT, value=255)
    x, y = int(6.5 * CMPX), int(0.45 * CMPX)
    img = img.copy()
    img[y:y + q.shape[0], x:x + q.shape[1]] = q
    return img


def test_identifica_hoja_lee_examen_y_numero():
    esc, _ = gira(con_codigo(plantilla_con_marcas(), "sint|2"), 0.5, -8, 6)
    assert identifica_hoja(esc) == ("sint", 2)


def test_sin_codigo_no_identifica():
    assert identifica_hoja(plantilla_con_marcas()) is None


def test_hoja_de_otro_examen_se_rechaza(tmp_path):
    (tmp_path / "f.toml").write_text(FICHA, encoding="utf-8")
    ficha = carga_ficha(tmp_path / "f.toml")
    pl = plantilla_con_marcas()
    cv2.imwrite(str(tmp_path / "1-X.png"), con_codigo(pl, "otro_examen|2"))
    with pytest.raises(RegistroFallido, match="otro examen"):
        corrige_alumno(tmp_path / "1-X.png", {i: "ok" for i in ficha.casillas}, ficha, pl)
    cv2.imwrite(str(tmp_path / "2-X.png"), con_codigo(pl, "sint|2"))
    img, _ = corrige_alumno(tmp_path / "2-X.png", {i: "ok" for i in ficha.casillas}, ficha, pl)
    assert img.shape[:2] == pl.shape


PLANTILLA = Path(__file__).resolve().parents[1] / "plantillas_examen" / "EIIIA" / "hoja_examen_EIIIA.lyx"


def test_plantilla_dibuja_marcas_y_codigo():
    lyx = PLANTILLA.read_text(encoding="utf-8")
    assert r"\usepackage{qrcode}" in lyx and r"\qrcode[" in lyx and r"\codigohoja\thepage" in lyx
    assert lyx.count(r"\def\codigohoja{sin-id|}") == 1
    assert "marcas de calibración" in lyx


def test_aplica_codigo_pone_el_id_del_examen():
    from pmule_examen.generar import aplica_codigo
    lyx = PLANTILLA.read_text(encoding="utf-8")
    assert r"\def\codigohoja{aero_2026|}" in aplica_codigo(lyx, "aero_2026")
    with pytest.raises(ValueError, match="id"):
        aplica_codigo(lyx, "mal|id")
