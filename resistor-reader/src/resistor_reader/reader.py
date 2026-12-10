"""Leitura de um resistor a partir de uma caixa: 2 passadas de segmentacao + decodificacao."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .align import apply_affine, crop_with_margin, invert_affine, rotate_to_horizontal
from .bands import Band, estimate_axis, extract_bands
from .codes import format_ohms
from .decode import DecodeCfg, DecodeResult, decode


@dataclass
class ReaderCfg:
    margin: float = 0.15            # margem do recorte da 1a passada (fracao do lado maior)
    tta1: bool = False              # 1a passada so estima o eixo
    tta2: bool = True
    passes: int = 2                 # 1 = sem realinhamento (equivale ao HiRes)
    refine_axis: bool = True        # reestima o eixo na 2a passada (3a passada se o desvio > 4 graus)
    ok_thr: float = 0.80
    review_thr: float = 0.35
    min_crop: int = 12
    win_axis: float = 1.9           # janela da 2a passada = win_axis * extensao das faixas (+16 px)
    win_perp: float = 2.2
    border: str = "const"           # preenchimento fora da imagem: const (cinza) | replicate | mean
    rescue: bool = False            # se a 2a passada ficar abaixo de ``rescue_below``, tenta 1 passada e fica com a mais confiante
    rescue_below: float = 0.35      # confianca da 2a passada abaixo da qual a leitura de 1 passada e tentada
    decode: DecodeCfg = field(default_factory=DecodeCfg)


@dataclass
class Reading:
    box: tuple[float, float, float, float]
    det_conf: float
    ohms: float | None
    tol: float | None
    nbands: int | None
    colors: list[str]
    confidence: float
    status: str                                   # ok | revisar | ilegivel
    alternatives: list[dict] = field(default_factory=list)
    polygon: list[list[float]] | None = None       # retangulo orientado (original)
    angle: float | None = None
    n_segments: int = 0
    band_boxes: list[list[float]] = field(default_factory=list)   # poligonos das faixas no original

    @property
    def label(self) -> str:
        if self.ohms is None:
            return "ilegivel"
        return f"{format_ohms(self.ohms)} ±{self.tol:g}%"

    def to_dict(self) -> dict:
        return dict(box=[round(float(v), 1) for v in self.box], det_conf=round(float(self.det_conf), 4),
                    ohms=self.ohms, tolerance_pct=self.tol, bands=self.nbands, colors=self.colors,
                    label=self.label, confidence=round(float(self.confidence), 4), status=self.status,
                    alternatives=self.alternatives, angle_deg=self.angle, polygon=self.polygon)


class ResistorReader:
    def __init__(self, segmenter, cfg: ReaderCfg | None = None):
        self.seg = segmenter
        self.cfg = cfg or ReaderCfg()

    # ----------------------------------------------------------------------------------
    def _aligned_view(self, img: np.ndarray, center_full, angle, ext_axis, ext_perp, scale_up=1.0):
        out_w = int(max(48, self.cfg.win_axis * ext_axis + 16))
        out_h = int(max(32, self.cfg.win_perp * ext_perp + 12))
        # limita a resolucao de trabalho (a rede opera em 384 px; evita warps gigantes)
        import cv2
        s = min(1.0, 900.0 / max(out_w, out_h))
        kw = {}
        if self.cfg.border == "replicate":
            kw["border"] = cv2.BORDER_REPLICATE
        elif self.cfg.border == "mean":
            kw["fill"] = tuple(int(v) for v in np.median(img[::8, ::8].reshape(-1, 3), axis=0))
        rot, M = rotate_to_horizontal(img, center_full, angle, (out_w, out_h), **kw)
        if s < 1.0:
            rot = cv2.resize(rot, (max(8, int(out_w * s)), max(8, int(out_h * s))), interpolation=cv2.INTER_AREA)
            M = np.vstack([M, [0, 0, 1]])
            S = np.diag([s, s, 1.0])
            M = (S @ M)[:2]
        return rot, M

    def read_box(self, img_rgb: np.ndarray, box, det_conf: float = 1.0) -> Reading:
        cfg = self.cfg
        x1, y1, x2, y2 = [float(v) for v in box]
        crop, (ox, oy) = crop_with_margin(img_rgb, (x1, y1, x2, y2), cfg.margin)
        base = Reading((x1, y1, x2, y2), det_conf, None, None, None, [], 0.0, "ilegivel")
        if min(crop.shape[:2]) < cfg.min_crop:
            return base
        # ---- 1a passada --------------------------------------------------------------
        p1 = self.seg.predict(crop, tta=cfg.tta1)
        ax = estimate_axis(p1)
        if ax is None:
            return base
        angle, (cx, cy), _ = ax
        center_full = (cx + ox, cy + oy)
        if cfg.passes <= 1:
            return self._read_single_pass(base, crop, p1, angle, (cx, cy))
        angle0 = angle
        # extensoes das faixas ao longo / perpendicular ao eixo
        pb = (1.0 - p1[0]) > 0.5
        ys, xs = np.nonzero(pb)
        a = np.radians(angle)
        u = (xs - cx) * np.cos(a) + (ys - cy) * np.sin(a)
        v = -(xs - cx) * np.sin(a) + (ys - cy) * np.cos(a)
        ext_axis = float(np.percentile(u, 98) - np.percentile(u, 2)) + 4
        ext_perp = float(np.percentile(v, 98) - np.percentile(v, 2)) + 4
        # centro: ponto medio das extensoes (nao a media ponderada)
        du = 0.5 * (np.percentile(u, 98) + np.percentile(u, 2))
        dv = 0.5 * (np.percentile(v, 98) + np.percentile(v, 2))
        center_full = (cx + ox + du * np.cos(a) - dv * np.sin(a), cy + oy + du * np.sin(a) + dv * np.cos(a))
        # ---- 2a passada (alinhada) ----------------------------------------------------
        rot, M = self._aligned_view(img_rgb, center_full, angle, ext_axis, ext_perp)
        p2 = self.seg.predict(rot, tta=cfg.tta2)
        if cfg.refine_axis:
            ax2 = estimate_axis(p2)
            if ax2 is not None and abs(ax2[0]) > 4.0 and abs(ax2[0]) < 60:
                angle2 = angle + ax2[0]
                rot, M = self._aligned_view(img_rgb, center_full, angle2, ext_axis, ext_perp)
                p2 = self.seg.predict(rot, tta=cfg.tta2)
                angle = angle2
        bands = extract_bands(p2)
        self.last = dict(rot=rot, probs=p2, bands=bands, M=M, angle=angle)   # p/ ferramentas de adaptacao/depuracao
        res = decode(bands, cfg.decode)
        out = self._finish(base, res, M, angle, rot.shape[:2], bands)
        if cfg.rescue and out.confidence < cfg.rescue_below:
            alt = self._read_single_pass(Reading(out.box, det_conf, None, None, None, [], 0.0, "ilegivel"),
                                         crop, p1, angle0, (cx, cy))
            if alt.confidence > out.confidence:
                return alt
        return out

    # ----------------------------------------------------------------------------------
    def _read_single_pass(self, base: Reading, crop, p1, angle, center) -> Reading:
        """Leitura de 1 passada (estilo HiRes): segmenta o recorte e projeta as faixas no eixo estimado."""
        probs = self.seg.predict(crop, tta=self.cfg.tta2) if self.cfg.tta2 else p1
        bands = self._bands_unaligned(probs, angle, center)
        return self._finish(base, decode(bands, self.cfg.decode), None, angle, None)

    def _bands_unaligned(self, probs, angle, center):
        """Modo ``passes=1``: roda direto no recorte do detector e projeta no eixo (estilo HiRes)."""
        import cv2
        h, w = probs.shape[1:]
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        diag = int(np.ceil(np.hypot(h, w)))
        M[0, 2] += diag / 2 - center[0]
        M[1, 2] += diag / 2 - center[1]
        rot = np.stack([cv2.warpAffine(probs[c], M, (diag, diag), flags=cv2.INTER_LINEAR) for c in range(probs.shape[0])])
        rot[0] = np.where(rot.sum(0) < 1e-3, 1.0, rot[0])
        return extract_bands(rot)

    def _finish(self, base: Reading, res: DecodeResult, M, angle, shape, bands=None) -> Reading:
        cfg = self.cfg
        base.n_segments = res.n_segments
        base.angle = angle
        if res.best is None:
            return base
        b = res.best
        base.ohms, base.tol, base.nbands, base.colors = b.ohms, b.tol, b.nbands, b.colors
        base.confidence = b.prob
        base.status = "ok" if b.prob >= cfg.ok_thr else "revisar" if b.prob >= cfg.review_thr else "ilegivel"
        base.alternatives = [dict(ohms=c.ohms, tol=c.tol, bands=c.nbands, prob=round(c.prob, 4)) for c in res.alts[:3]]
        if M is not None and shape is not None and b.bands:
            Mi = invert_affine(M)
            H, W = shape
            xs = [bb.x0 for bb in b.bands] + [bb.x1 for bb in b.bands]
            x0, x1 = min(xs), max(xs)
            band_polys = []
            for bb in b.bands:
                quad = np.array([[bb.x0, 0], [bb.x1, 0], [bb.x1, H], [bb.x0, H]], dtype=np.float64)
                band_polys.append(apply_affine(Mi, quad).round(1).tolist())
            base.band_boxes = band_polys
            pad = 0.15 * (x1 - x0)
            rect = np.array([[x0 - pad, 0.15 * H], [x1 + pad, 0.15 * H], [x1 + pad, 0.85 * H], [x0 - pad, 0.85 * H]])
            base.polygon = apply_affine(Mi, rect).round(1).tolist()
        return base
