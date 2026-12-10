"""Pipeline completo: imagem -> contagem + valor/tolerancia de cada resistor."""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .codes import format_ohms
from .decode import DecodeCfg
from .detect import Detector
from .reader import Reading, ReaderCfg, ResistorReader
from .segment import BandSegmenter

WEIGHTS_ENV = "RESISTOR_READER_WEIGHTS"


def default_weights_dir() -> str:
    if os.environ.get(WEIGHTS_ENV):
        return os.environ[WEIGHTS_ENV]
    return os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "weights"))


@dataclass
class PipelineResult:
    path: str | None
    width: int
    height: int
    readings: list[Reading]
    seconds: float = 0.0

    @property
    def count(self) -> int:
        return len(self.readings)

    def to_dict(self) -> dict:
        return dict(image=self.path, width=self.width, height=self.height, count=self.count,
                    n_ok=sum(r.status == "ok" for r in self.readings),
                    n_review=sum(r.status == "revisar" for r in self.readings),
                    seconds=round(self.seconds, 3), resistors=[r.to_dict() for r in self.readings])


class ResistorPipeline:
    """Detector (YOLO, com blocos para imagens grandes) + leitor de faixas em duas passadas."""

    def __init__(self, seg_weights: str | None = None, det_weights: str | None = None,
                 det_conf: float = 0.20, imgsz: int = 960, tile: int | None = 1024,
                 reader_cfg: ReaderCfg | None = None, device: str | None = None,
                 auto_scale: float | None = None, auto_target: float = 300.0):
        wd = default_weights_dir()
        seg_weights = seg_weights or os.path.join(wd, "band_segmenter.pt")
        det_weights = det_weights or os.path.join(wd, "resistor_detector.pt")
        self.seg = BandSegmenter(seg_weights, device=device)
        self.reader = ResistorReader(self.seg, reader_cfg or ReaderCfg())
        # auto_scale: se o lado maior mediano das caixas passar desse valor (px), reduz a imagem para que ele
        # fique em ``auto_target`` e le tudo na imagem reduzida (fotos macro / catalogo, fora da escala de treino).
        self.auto_scale = auto_scale
        self.auto_target = auto_target
        self.det = Detector(det_weights, conf=det_conf, imgsz=imgsz, tile=tile, device=device) \
            if det_weights and os.path.exists(det_weights) else None

    def run(self, img_rgb: np.ndarray, path: str | None = None) -> PipelineResult:
        t0 = time.time()
        h, w = img_rgb.shape[:2]
        if self.det is None:
            dets = [type("D", (), dict(box=(0, 0, w, h), conf=1.0))()]
        else:
            dets = self.det(img_rgb)
            if self.auto_scale and dets:
                med = float(np.median([max(d.box[2] - d.box[0], d.box[3] - d.box[1]) for d in dets]))
                if med > self.auto_scale:
                    s = self.auto_target / med
                    small = cv2.resize(img_rgb, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
                    res = self.run_scaled(small, path)
                    return self._upscale(res, 1.0 / s, w, h, t0)
        readings = [self.reader.read_box(img_rgb, d.box, d.conf) for d in dets]
        readings.sort(key=lambda r: (round(r.box[1] / max(h / 12, 1)), r.box[0]))   # ordem de leitura
        return PipelineResult(path, w, h, readings, time.time() - t0)

    def run_scaled(self, img_rgb: np.ndarray, path: str | None) -> PipelineResult:
        """Roda detector e leitor sem nova checagem de escala."""
        keep, self.auto_scale = self.auto_scale, None
        try:
            return self.run(img_rgb, path)
        finally:
            self.auto_scale = keep

    @staticmethod
    def _upscale(res: PipelineResult, k: float, w: int, h: int, t0: float) -> PipelineResult:
        for r in res.readings:
            r.box = tuple(float(v) * k for v in r.box)
            if r.polygon:
                r.polygon = [[x * k, y * k] for x, y in r.polygon]
            r.band_boxes = [[[x * k, y * k] for x, y in poly] for poly in r.band_boxes]
        return PipelineResult(res.path, w, h, res.readings, time.time() - t0)

    def run_file(self, path: str) -> PipelineResult:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        return self.run(bgr[..., ::-1].copy(), path)


def write_outputs(res: PipelineResult, out_dir: str, img_rgb: np.ndarray | None = None, annotate_img: bool = True):
    from .viz import annotate
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(res.path or "imagem"))[0]
    with open(os.path.join(out_dir, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(res.to_dict(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, stem + ".csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["n", "valor_ohms", "valor", "tolerancia_pct", "faixas", "cores", "confianca", "status", "x1", "y1", "x2", "y2"])
        for i, r in enumerate(res.readings, 1):
            wr.writerow([i, r.ohms if r.ohms is not None else "", format_ohms(r.ohms) if r.ohms else "",
                         r.tol if r.tol is not None else "", r.nbands or "", "-".join(r.colors),
                         f"{r.confidence:.3f}", r.status, *[round(v, 1) for v in r.box]])
    if annotate_img and img_rgb is not None:
        cv2.imwrite(os.path.join(out_dir, stem + "_anotada.jpg"), annotate(img_rgb, res.readings)[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
