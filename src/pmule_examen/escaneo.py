"""Registro de un escaneo con la plantilla (la hoja de respuestas vacía) a 300 dpi. Requiere OpenCV (grupo ``examen``)."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

DPI = 300
CMPX = DPI / 2.54                      # píxeles por cm
MINIMO_REGISTRO = 0.5                  # correlación ECC global por debajo de la cual no se fía del registro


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


def registra(esc, plantilla):
    """Homografía plantilla -> escaneo (coordenadas a 300 dpi), correlación y mapa de líneas del escaneo."""
    cv2, np = _cv2(), __import__("numpy")
    if esc.shape != plantilla.shape:
        esc = cv2.resize(esc, (plantilla.shape[1], plantilla.shape[0]))
    lp, ls = lineas(plantilla), lineas(esc)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 400, 1e-7)
    H = np.eye(3, dtype=np.float32)
    cc = 0.0
    try:
        for s in (0.25, 0.5):
            S = np.diag([s, s, 1.0])
            Si = np.diag([1 / s, 1 / s, 1.0])
            a = cv2.resize(lp, None, fx=s, fy=s).astype(np.float32) / 255
            b = cv2.resize(ls, None, fx=s, fy=s).astype(np.float32) / 255
            warp = (S @ H @ Si).astype(np.float32)
            cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
            H = (Si @ warp @ S).astype(np.float32)
    except cv2.error as e:
        raise RegistroFallido(f"correlación nula: el ajuste no converge ({str(e).splitlines()[-1][:80]})") from e
    return H, float(cc), ls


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
