"""Baseline classico (sem rede neural de segmentacao): OpenCV + cor + morfologia.

Pre-processamento (balanco de branco gray-world, CLAHE no canal L, filtro bilateral) ->
localizacao por cor do corpo (HSV) + morfologia + razao de aspecto -> eixo por PCA -> perfil de cor
ao longo do eixo em CIELAB -> classificacao de cada faixa por um classificador de cor treinado
nos pixels das mascaras (RGB+HSV+CIELAB) -> mesmo decodificador probabilistico do metodo principal.
"""
from __future__ import annotations

import cv2
import numpy as np

from .align import rotate_to_horizontal
from .bands import Band
from .codes import COLORS
from .decode import DecodeCfg, decode
from .reader import Reading

# ------------------------------------------------------------------------------------------
# pre-processamento
# ------------------------------------------------------------------------------------------


def gray_world(img_rgb: np.ndarray) -> np.ndarray:
    f = img_rgb.astype(np.float32)
    m = f.reshape(-1, 3).mean(0)
    f *= m.mean() / np.maximum(m, 1e-3)
    return np.clip(f, 0, 255).astype(np.uint8)


def clahe_l(img_rgb: np.ndarray, clip: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(img_rgb: np.ndarray, wb: bool = True, clahe: bool = True, denoise: bool = True) -> np.ndarray:
    out = img_rgb
    if denoise:
        out = cv2.bilateralFilter(out, 5, 25, 5)
    if wb:
        out = gray_world(out)
    if clahe:
        out = clahe_l(out)
    return out


# ------------------------------------------------------------------------------------------
# localizacao por cor do corpo (corpos bege/ocre) + morfologia
# ------------------------------------------------------------------------------------------


def locate(img_rgb: np.ndarray, min_area: int = 120, aspect=(1.4, 6.0)) -> list[tuple[float, float, float, float]]:
    """Caixas de corpos de resistor bege (HSV) com razao de aspecto compativel."""
    h, w = img_rgb.shape[:2]
    s = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(img_rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_rgb
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    # bege/ocre: matiz 8-35, saturacao moderada, brilho medio-alto
    m = cv2.inRange(hsv, (8, 25, 110), (35, 190, 255))
    k = max(3, int(round(min(small.shape[:2]) / 220)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3 * k, 2 * k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < min_area * s * s:
            continue
        pts = np.column_stack(np.nonzero(lab == i)[::-1]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        asp = max(rw, rh) / max(min(rw, rh), 1.0)
        if not (aspect[0] <= asp <= aspect[1]):
            continue
        fill = a / max(rw * rh, 1.0)
        if fill < 0.45:
            continue
        pad = 0.12 * max(bw, bh)
        boxes.append(((x - pad) / s, (y - pad) / s, (x + bw + pad) / s, (y + bh + pad) / s))
    return boxes


# ------------------------------------------------------------------------------------------
# leitura classica de uma caixa
# ------------------------------------------------------------------------------------------
class ClassicalReader:
    def __init__(self, color_model: str, decode_cfg: DecodeCfg | None = None, ok_thr: float = 0.8, review_thr: float = 0.35,
                 delta_e: float = 14.0, space: str = "all"):
        import joblib
        d = joblib.load(color_model)
        self.clf, self.cols, self.cfg = d["model"], d["cols"], decode_cfg or DecodeCfg()
        self.ok_thr, self.review_thr, self.delta_e = ok_thr, review_thr, delta_e

    def _feat(self, patch_rgb: np.ndarray) -> np.ndarray:
        bgr = np.ascontiguousarray(patch_rgb[..., ::-1]).reshape(-1, 1, 3)
        rgb = np.median(bgr[:, 0, ::-1], 0)
        hsv = np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3), 0)
        lab = np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3), 0)
        sl = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].std()
        return np.concatenate([rgb, hsv, lab, [sl]]).astype(np.float32)

    def read_box(self, img_rgb: np.ndarray, box, det_conf: float = 1.0) -> Reading:
        x1, y1, x2, y2 = [float(v) for v in box]
        base = Reading((x1, y1, x2, y2), det_conf, None, None, None, [], 0.0, "ilegivel")
        H, W = img_rgb.shape[:2]
        mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        ox, oy = max(0, int(x1 - mx)), max(0, int(y1 - my))
        crop = img_rgb[oy:min(H, int(y2 + my)), ox:min(W, int(x2 + mx))]
        if min(crop.shape[:2]) < 16:
            return base
        pp = preprocess(crop)
        lab = cv2.cvtColor(pp, cv2.COLOR_RGB2LAB).astype(np.float32)
        # corpo: cor mediana da regiao central; primeiro plano = pixels de cor "diferente do fundo" conectados
        ch, cw = lab.shape[:2]
        body = np.median(lab[ch // 3: 2 * ch // 3, cw // 3: 2 * cw // 3].reshape(-1, 3), 0)
        bg = np.median(np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3),
                                       lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)]), 0)
        d_bg = np.linalg.norm(lab - bg, axis=2)
        fg = (d_bg > 18).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lb, st, _ = cv2.connectedComponentsWithStats(fg, 8)
        if n < 2:
            return base
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        ys, xs = np.nonzero(lb == k)
        if len(xs) < 80:
            return base
        pts = np.stack([xs, ys], 1).astype(np.float64)
        c = pts.mean(0)
        w_, v_ = np.linalg.eigh(np.cov((pts - c).T))
        ax = v_[:, 1]
        angle = float(np.degrees(np.arctan2(ax[1], ax[0])))
        u = (pts - c) @ ax
        L = float(np.percentile(u, 98) - np.percentile(u, 2))
        osz = (int(1.6 * L) + 16, int(0.9 * L) + 16)
        rotp, M = rotate_to_horizontal(pp, (float(c[0]), float(c[1])), angle, osz)          # pre-processada (segmentacao)
        rot, _ = rotate_to_horizontal(crop, (float(c[0]), float(c[1])), angle, osz)          # cores originais (classificador)
        rl = cv2.cvtColor(rotp, cv2.COLOR_RGB2LAB).astype(np.float32)
        mk, _ = rotate_to_horizontal((lb == k).astype(np.uint8) * 255, (float(c[0]), float(c[1])), angle,
                                     (int(1.6 * L) + 16, int(0.9 * L) + 16), fill=(0, 0, 0))
        mk = mk[..., 0] > 127 if mk.ndim == 3 else mk > 127
        rows = np.nonzero(mk.sum(1) > 0.3 * mk.sum(1).max())[0]
        if len(rows) < 4:
            return base
        r0, r1 = int(rows.min() + 0.2 * len(rows)), int(rows.max() - 0.2 * len(rows))
        prof = np.median(rl[r0:r1 + 1], 0)                     # (W,3) perfil por coluna na faixa central
        colmask = mk[r0:r1 + 1].mean(0) > 0.6
        if colmask.sum() < 10:
            return base
        xs_ok = np.nonzero(colmask)[0]
        body_c = np.median(prof[xs_ok], 0)
        dev = np.linalg.norm(prof - body_c, axis=1)
        dev[~colmask] = 0
        is_band = dev > self.delta_e
        # segmentos contiguos
        bands: list[Band] = []
        x = xs_ok.min()
        xe = xs_ok.max()
        while x <= xe:
            if is_band[x]:
                s = x
                while x <= xe and is_band[x]:
                    x += 1
                if x - s >= 2:
                    patch = rot[r0:r1 + 1, s:x]
                    p = self.clf.predict_proba(self._feat(patch)[None, self.cols])[0]
                    pr = np.zeros(12)
                    pr[np.asarray(self.clf.classes_, int)] = p
                    pr = 0.97 * pr + 0.03 / 12
                    bands.append(Band(float(s), float(x), pr / pr.sum(), float((x - s) * (r1 - r0 + 1)), float(r1 - r0 + 1), 1.0))
            else:
                x += 1
        if len(bands) < 3:
            return base
        # o corpo comeca/termina com a cor do fundo dos terminais: descarta segmentos nas pontas do primeiro plano
        res = decode(bands, self.cfg)
        if res.best is None:
            return base
        b = res.best
        base.ohms, base.tol, base.nbands, base.colors, base.confidence = b.ohms, b.tol, b.nbands, b.colors, b.prob
        base.status = "ok" if b.prob >= self.ok_thr else "revisar" if b.prob >= self.review_thr else "ilegivel"
        base.alternatives = [dict(ohms=a.ohms, tol=a.tol, bands=a.nbands, prob=round(a.prob, 4)) for a in res.alts[:3]]
        return base
