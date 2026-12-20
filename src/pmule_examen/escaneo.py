"""Registro de un escaneo con la plantilla (la hoja de respuestas vacía) a 300 dpi. Requiere OpenCV (grupo ``examen``)."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

DPI = 300
CMPX = DPI / 2.54                      # píxeles por cm
MINIMO_REGISTRO = 0.5                  # correlación ECC global por debajo de la cual no se fía del registro

# Marcas de calibración de la plantilla EIIIA: cuatro cuadrados negros de 0,3 cm dentro de las esquinas del marco
# (centros en cm sobre la hoja) y un código QR «<id del examen>|<número de hoja>» en la cabecera.
MARCA_CM = 0.3
MARCAS_CM = ((0.545, 4.64), (20.445, 4.64), (0.545, 29.04), (20.445, 29.04))      # arriba-izq., arriba-der., abajo-izq., abajo-der.
ZONA_CODIGO_CM = (6.0, 0.0, 8.4, 3.0)


class RegistroFallido(RuntimeError):
    """El escaneo no se pudo alinear con la plantilla."""


def _cv2():
    import cv2                                           # import perezoso: solo la corrección lo necesita
    return cv2


def ultima_pagina(pdf: Path) -> int:
    salida = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(next(l for l in salida.splitlines() if l.startswith("Pages:")).split()[1])


def rasteriza_plantilla(pdf: Path, pagina: int | None = None):
    """Página del PDF (por omisión la última, la hoja de respuestas) como imagen en grises a 300 dpi."""
    cv2 = _cv2()
    pagina = pagina or ultima_pagina(pdf)
    with tempfile.TemporaryDirectory(prefix="plantilla_") as d:
        subprocess.run(["pdftoppm", "-r", str(DPI), "-f", str(pagina), "-l", str(pagina), "-png", str(pdf), f"{d}/pl"], check=True)
        img = cv2.imread(str(next(Path(d).glob("pl-*.png"))), cv2.IMREAD_GRAYSCALE)
    return img


def lineas(img):
    """Mapa suavizado de las líneas horizontales y verticales largas de la imagen."""
    cv2, np = _cv2(), __import__("numpy")
    b = (img < 160).astype(np.uint8) * 255
    h = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (90, 1)))
    v = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 90)))
    return cv2.GaussianBlur(cv2.bitwise_or(h, v), (0, 0), 3)


def _a_forma(esc, forma):
    cv2 = _cv2()
    if forma is not None and esc.shape != tuple(forma):
        esc = cv2.resize(esc, (forma[1], forma[0]))
    return esc


def detecta_marcas(esc, forma=None):
    """Homografía plantilla -> escaneo (300 dpi) a partir de las cuatro marcas de las esquinas, o None si falta alguna."""
    cv2, np = _cv2(), __import__("numpy")
    esc = _a_forma(esc, forma)
    lado, radio = MARCA_CM * CMPX, int(2.2 * CMPX)
    oscuro = (esc < 110).astype(np.uint8)
    hallados = []
    for cx, cy in MARCAS_CM:
        px, py = int(cx * CMPX), int(cy * CMPX)
        x0, y0 = max(px - radio, 0), max(py - radio, 0)
        n, _, st, cen = cv2.connectedComponentsWithStats(oscuro[y0:py + radio, x0:px + radio], connectivity=8)
        mejor = None
        for k in range(1, n):
            x, y, w, h, area = st[k]
            if not (0.6 * lado <= w <= 1.5 * lado and 0.6 * lado <= h <= 1.5 * lado) or area < 0.8 * w * h:
                continue
            gx, gy = cen[k][0] + x0, cen[k][1] + y0
            d = ((gx - px) ** 2 + (gy - py) ** 2) ** 0.5
            if mejor is None or d < mejor[0]:
                mejor = (d, gx, gy)
        if mejor is None:
            return None
        hallados.append(mejor[1:])
    origen = np.array([(cx * CMPX - 0.5, cy * CMPX - 0.5) for cx, cy in MARCAS_CM], np.float32)
    H, _ = cv2.findHomography(origen, np.array(hallados, np.float32), 0)
    return None if H is None else H.astype(np.float32)


def identifica_hoja(esc, forma=None):
    """(id del examen, número de hoja) leídos del código QR de la cabecera, o None si no hay código legible."""
    cv2 = _cv2()
    esc = _a_forma(esc, forma)
    x0, y0, x1, y1 = (int(v * CMPX) for v in ZONA_CODIGO_CM)
    texto = cv2.QRCodeDetector().detectAndDecode(esc[y0:y1, x0:x1])[0]
    ident, _, pagina = texto.rpartition("|")
    if not ident or not pagina.isdigit():
        return None
    return ident, int(pagina)


def _ecc(lp, ls, H, escalas):
    cv2, np = _cv2(), __import__("numpy")
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 400, 1e-7)
    cc = 0.0
    for s in escalas:
        S = np.diag([s, s, 1.0])
        Si = np.diag([1 / s, 1 / s, 1.0])
        a = cv2.resize(lp, None, fx=s, fy=s).astype(np.float32) / 255
        b = cv2.resize(ls, None, fx=s, fy=s).astype(np.float32) / 255
        warp = (S @ H @ Si).astype(np.float32)
        cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
        H = (Si @ warp @ S).astype(np.float32)
    return H, float(cc)


def _correlacion(lp, ls, H):
    cv2, np = _cv2(), __import__("numpy")
    w = cv2.warpPerspective(ls, H, lp.shape[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    a, b = (cv2.resize(m, None, fx=0.25, fy=0.25).astype(np.float32).ravel() for m in (lp, w))
    return float(np.corrcoef(a, b)[0, 1])


def registra(esc, plantilla):
    """Homografía plantilla -> escaneo (coordenadas a 300 dpi), correlación y mapa de líneas del escaneo.

    Si el escaneo trae las cuatro marcas de las esquinas, parte de ellas y afina por contenido; si no, o si así no
    correlaciona, registra solo por contenido (como los escaneos sin marcas).
    """
    cv2, np = _cv2(), __import__("numpy")
    esc = _a_forma(esc, plantilla.shape)
    lp, ls = lineas(plantilla), lineas(esc)
    mejor = None
    Hm = detecta_marcas(esc)
    if Hm is not None:
        try:
            mejor = _ecc(lp, ls, Hm, (0.5,))
        except cv2.error:
            mejor = (Hm, _correlacion(lp, ls, Hm))
    if mejor is None or mejor[1] < MINIMO_REGISTRO:
        try:
            solo_contenido = _ecc(lp, ls, np.eye(3, dtype=np.float32), (0.25, 0.5))
        except cv2.error as e:
            if mejor is None:
                raise RegistroFallido(f"correlación nula: el ajuste no converge ({str(e).splitlines()[-1][:80]})") from e
        else:
            if mejor is None or solo_contenido[1] > mejor[1]:
                mejor = solo_contenido
    return mejor[0], mejor[1], ls


def refina(H, Lw, caja_cm, plantilla):
    """Corrección local de H para la zona ``caja_cm`` (x0, y0, x1, y1 en cm). Lw = líneas del escaneo en coordenadas de plantilla."""
    cv2, np = _cv2(), __import__("numpy")
    lp = lineas(plantilla)
    X0, Y0, X1, Y1 = (int(v * CMPX) for v in caja_cm)
    X0, Y0 = max(X0, 0), max(Y0, 0)
    X1, Y1 = min(X1, lp.shape[1]), min(Y1, lp.shape[0])
    s = 0.5
    a = cv2.resize(lp[Y0:Y1, X0:X1], None, fx=s, fy=s).astype(np.float32) / 255
    b = cv2.resize(Lw[Y0:Y1, X0:X1], None, fx=s, fy=s).astype(np.float32) / 255
    warp = np.eye(3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_HOMOGRAPHY,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 5)
    except cv2.error:
        return H, 0.0
    Sm = np.diag([s, s, 1.0])
    T = np.array([[1, 0, X0], [0, 1, Y0], [0, 0, 1]], np.float64)
    Hl = T @ np.linalg.inv(Sm) @ warp @ Sm @ np.linalg.inv(T)
    if cc < 0.5:
        return H, float(cc)
    return (H @ Hl).astype(np.float32), float(cc)
