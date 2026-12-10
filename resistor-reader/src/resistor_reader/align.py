"""Geometria: eixo do resistor, recorte rotacionado e retorno ao quadro original."""
from __future__ import annotations

import cv2
import numpy as np


def principal_axis(points: np.ndarray, weights: np.ndarray | None = None):
    """PCA 2-D. Retorna (centro, eixo_unitario[x,y], razao_de_aspecto = sqrt(l1/l2))."""
    pts = points.astype(np.float64)
    if weights is None:
        w = np.ones(len(pts))
    else:
        w = weights.astype(np.float64)
    w = w / (w.sum() + 1e-12)
    c = (pts * w[:, None]).sum(0)
    d = pts - c
    cov = (d * w[:, None]).T @ d
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, 1]
    ratio = float(np.sqrt(max(vals[1], 1e-9) / max(vals[0], 1e-9)))
    if axis[0] < 0 or (abs(axis[0]) < 1e-9 and axis[1] < 0):
        axis = -axis
    return c, axis, ratio


def axis_angle_deg(axis: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(axis[1], axis[0])))


def rotate_to_horizontal(img: np.ndarray, center: tuple[float, float], angle_deg: float,
                         out_size: tuple[int, int] | None = None, interp=cv2.INTER_LINEAR,
                         border=cv2.BORDER_CONSTANT, fill=(114, 114, 114)):
    """Rotaciona ``img`` em torno de ``center`` de modo que o eixo (``angle_deg``) fique horizontal
    e leva ``center`` ao centro da imagem de saida.

    ``out_size`` = (largura, altura); por padrao, a diagonal (nada e cortado).
    Retorna (imagem_rotacionada, M) onde ``M`` (2x3) leva coordenadas originais -> rotacionadas.
    """
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    if out_size is None:
        diag = int(np.ceil(np.hypot(h, w)))
        out_size = (diag, diag)
    M[0, 2] += out_size[0] / 2 - center[0]
    M[1, 2] += out_size[1] / 2 - center[1]
    bv = fill if img.ndim == 3 else 0
    out = cv2.warpAffine(img, M, (int(out_size[0]), int(out_size[1])), flags=interp,
                         borderMode=border, borderValue=bv)
    return out, M


def apply_affine(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return pts @ M[:, :2].T + M[:, 2]


def invert_affine(M: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(M)


def letterbox(img: np.ndarray, size: int, fill=0, interp=cv2.INTER_AREA):
    """Redimensiona mantendo proporcao e centraliza em ``size``x``size``.

    Retorna (img_saida, escala, (offx, offy)) para mapear de volta: x_orig = (x_out-off)/escala.
    """
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    if s > 1 and interp == cv2.INTER_AREA:
        interp = cv2.INTER_CUBIC
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    if img.ndim == 3:
        out = np.full((size, size, img.shape[2]), fill, dtype=img.dtype)
    else:
        out = np.full((size, size), fill, dtype=img.dtype)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = r
    return out, s, (ox, oy)


def crop_with_margin(img: np.ndarray, box_xyxy, margin: float = 0.1):
    """Recorta ``box`` com margem relativa; retorna (crop, (x0, y0))."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw, bh = x2 - x1, y2 - y1
    m = margin * max(bw, bh)
    x0, y0 = max(0, int(np.floor(x1 - m))), max(0, int(np.floor(y1 - m)))
    xe, ye = min(w, int(np.ceil(x2 + m))), min(h, int(np.ceil(y2 + m)))
    return img[y0:ye, x0:xe], (x0, y0)
