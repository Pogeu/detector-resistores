"""Desenho do resultado: poligono orientado + rotulo (valor, tolerancia, status) + contagem."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STATUS_COLOR = {"ok": (46, 160, 67), "revisar": (230, 140, 20), "ilegivel": (200, 40, 40)}


def _font(size: int, bold: bool = True):
    import matplotlib
    base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    for name in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "DejaVuSans.ttf"):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def annotate(img_rgb: np.ndarray, readings, show_header: bool = True, scale: float | None = None) -> np.ndarray:
    """Retorna copia anotada. ``scale`` ajusta espessura/fonte (padrao: proporcional ao lado maior)."""
    h, w = img_rgb.shape[:2]
    s = scale or max(0.6, max(h, w) / 1400.0)
    im = Image.fromarray(img_rgb).convert("RGB")
    dr = ImageDraw.Draw(im, "RGBA")
    f = _font(int(15 * s))
    lw = max(2, int(round(2 * s)))
    for r in readings:
        col = STATUS_COLOR.get(r.status, (200, 40, 40))
        if r.polygon:
            pts = [tuple(p) for p in r.polygon]
            dr.line(pts + [pts[0]], fill=col, width=lw)
        else:
            x1, y1, x2, y2 = r.box
            dr.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        txt = r.label if r.status != "ilegivel" else "ilegivel"
        if r.status == "revisar":
            txt += " ?"
        x1, y1, x2, y2 = r.box
        tb = dr.textbbox((0, 0), txt, font=f)
        tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 6
        tx = min(max(0, x1), max(0, w - tw))
        ty = y1 - th - 2
        if ty < 0:
            ty = min(h - th, y2 + 2)
        dr.rectangle([tx, ty, tx + tw, ty + th], fill=col + (225,))
        dr.text((tx + 4, ty + 2), txt, fill=(255, 255, 255), font=f)
    if show_header:
        n_ok = sum(r.status == "ok" for r in readings)
        n_rev = sum(r.status == "revisar" for r in readings)
        head = f"{len(readings)} resistores  |  {n_ok} ok, {n_rev} p/ revisar"
        fh = _font(int(20 * s))
        tb = dr.textbbox((0, 0), head, font=fh)
        dr.rectangle([0, 0, tb[2] + 18, tb[3] + 14], fill=(15, 40, 90, 215))
        dr.text((9, 6), head, fill=(255, 255, 255), font=fh)
    return np.asarray(im)
