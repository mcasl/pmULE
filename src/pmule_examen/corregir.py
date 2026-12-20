"""Círculos rojos sobre el escaneo original en las casillas con estado «mal». Requiere OpenCV (grupo ``examen``).

Contrato de ``respuestas.tsv``: ``alumno_n  alumno  casilla  respuesta  esperado  estado`` (estado ok/mal/ignorada/duda).
Los escaneos se llaman ``<alumno_n>-<texto>.png`` y no se modifican; las copias corregidas se escriben aparte.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from .escaneo import CMPX, MINIMO_REGISTRO, RegistroFallido, identifica_hoja, refina, registra
from .ficha import Ficha


def lee_estados(tsv: Path) -> tuple[dict[int, dict[str, str]], dict[int, str]]:
    """(estados[n][casilla], nombres[n]) leídos de respuestas.tsv."""
    est: dict[int, dict[str, str]] = defaultdict(dict)
    nombres: dict[int, str] = {}
    with open(tsv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            n = int(r["alumno_n"])
            est[n][r["casilla"]] = r["estado"]
            nombres[n] = r["alumno"]
    return dict(est), nombres


def corrige_alumno(escaneo: Path, estados: dict[str, str], ficha: Ficha, plantilla):
    """Devuelve (imagen BGR con los círculos, lista de avisos). Lanza RegistroFallido si el escaneo no se alinea."""
    import cv2
    import numpy as np

    cajas = {i: c.caja_cm for i, c in ficha.casillas.items()}
    img = cv2.imread(str(escaneo))
    if img is None:
        raise RegistroFallido(f"no se pudo leer {escaneo}")
    h, w = img.shape[:2]
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    codigo = identifica_hoja(gris, plantilla.shape)          # los escaneos sin código (antiguos) se corrigen igual
    if codigo and codigo[0] != ficha.examen["id"]:
        raise RegistroFallido(f"la hoja es de otro examen ({codigo[0]}), no de {ficha.examen['id']}")
    H, cc, ls = registra(gris, plantilla)
    if cc < MINIMO_REGISTRO:
        raise RegistroFallido(f"correlación {cc:.2f} < {MINIMO_REGISTRO}: el escaneo no se alinea con la plantilla")
    lw = cv2.warpPerspective(ls, H, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    res = img.astype(np.float32)
    fallos: list[str] = []
    m = int(0.12 * CMPX)
    grupos: dict[str, list[str]] = defaultdict(list)
    for i, c in ficha.casillas.items():
        grupos[c.grupo].append(i)
    for g in sorted(grupos):
        ids = grupos[g]
        mal = [i for i in ids if estados.get(i) == "mal"]
        if not mal:
            continue
        box = (min(cajas[i][0] for i in ids) - 0.8, min(cajas[i][1] for i in ids) - 0.8,
               max(cajas[i][2] for i in ids) + 0.8, max(cajas[i][3] for i in ids) + 0.8)
        hg, ccg = refina(H, lw, box, plantilla)
        if ccg < 0.6:
            fallos.append(f"grupo {g}: ajuste local débil {ccg:.2f}")
        warped = cv2.warpPerspective(img, hg, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        gw = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        rojo = (warped[..., 2].astype(int) > 130) & (warped[..., 1] < 110) & (warped[..., 0] < 110)
        bn = (gw < 160).astype(np.uint8) * 255
        ln = cv2.bitwise_or(cv2.morphologyEx(bn, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (110, 1))),
                            cv2.morphologyEx(bn, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 110))))
        tinta = (gw < 140) & ~rojo & ~(cv2.dilate(ln, np.ones((9, 9), np.uint8)) > 0)
        ov = np.zeros((h, w), np.uint8)
        for i in mal:
            x0, y0, x1, y1 = (int(round(v * CMPX)) for v in cajas[i])
            sub = tinta[y0 + m:y1 - m, x0 + m:x1 - m]
            ys, xs = np.nonzero(sub)
            cw, ch = (x1 - x0) / 2, (y1 - y0) / 2
            if len(xs) > 40:
                bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
                cx = x0 + m + (bx0 + bx1) / 2
                cy = y0 + m + (by0 + by1) / 2
                ax = (bx1 - bx0) / 2 * 1.25 + 0.22 * CMPX
                ay = (by1 - by0) / 2 * 1.3 + 0.18 * CMPX
                ax = min(max(ax, 0.55 * CMPX), cw + 0.02 * CMPX)
                ay = min(max(ay, 0.38 * CMPX), ch + 0.1 * CMPX)
            else:
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                ax, ay = min(cw, 0.6 * CMPX), min(ch, 0.4 * CMPX)
            cv2.ellipse(ov, (int(cx), int(cy)), (int(ax), int(ay)), -3, 0, 360, 255, 9, cv2.LINE_AA)
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                fallos.append(f"{i}: centro del círculo fuera de la casilla")
        mask = cv2.warpPerspective(ov, hg, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        mask = np.clip(mask * 1.5, 0, 1)[..., None]
        res = res * (1 - mask) + np.array([0, 0, 255], np.float32) * mask
    return np.clip(res, 0, 255).astype(np.uint8), fallos


def corrige_lote(ficha: Ficha, plantilla, carpeta_escaneos: Path, respuestas_tsv: Path, salida: Path,
                 alumnos: list[int] | None = None) -> list[str]:
    """Corrige los escaneos de ``carpeta_escaneos`` y escribe las copias en ``salida``. Devuelve los avisos (no se detiene por ellos)."""
    import cv2

    estados, nombres = lee_estados(respuestas_tsv)
    escaneos = {int(p.name.split("-", 1)[0]): p for p in sorted(Path(carpeta_escaneos).glob("*.png"))
                if p.name.split("-", 1)[0].isdigit()}
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    avisos: list[str] = []
    for n in sorted(set(escaneos) | set(estados)):
        if alumnos and n not in alumnos:
            continue
        if n not in estados:
            avisos.append(f"alumno {n}: escaneo sin filas en {Path(respuestas_tsv).name}; se omite")
            continue
        if n not in escaneos:
            avisos.append(f"alumno {n} ({nombres[n]}): hay filas pero sin escaneo; se omite")
            continue
        try:
            img, fallos = corrige_alumno(escaneos[n], estados[n], ficha, plantilla)
        except RegistroFallido as e:
            avisos.append(f"alumno {n} ({nombres[n]}): {e}; no se escribe")
            continue
        cv2.imwrite(str(salida / escaneos[n].name), img)
        avisos += [f"alumno {n}: {f}" for f in fallos]
    return avisos
