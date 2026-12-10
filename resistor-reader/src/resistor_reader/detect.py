"""Localizacao de resistores com YOLO (+ inferencia por blocos para imagens grandes)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Det:
    box: tuple[float, float, float, float]
    conf: float


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5, ioa_thr: float = 0.8) -> list[int]:
    """NMS por IoU + supressao de caixas quase totalmente contidas em outra de maior confianca."""
    order = np.argsort(-scores)
    keep: list[int] = []
    for i in order:
        ok = True
        for j in keep:
            xa, ya = max(boxes[i, 0], boxes[j, 0]), max(boxes[i, 1], boxes[j, 1])
            xb, yb = min(boxes[i, 2], boxes[j, 2]), min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, xb - xa) * max(0.0, yb - ya)
            if inter <= 0:
                continue
            ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            aj = (boxes[j, 2] - boxes[j, 0]) * (boxes[j, 3] - boxes[j, 1])
            if inter / (ai + aj - inter + 1e-9) > iou_thr or inter / (min(ai, aj) + 1e-9) > ioa_thr:
                ok = False
                break
        if ok:
            keep.append(int(i))
    return keep


class Detector:
    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.5, imgsz: int = 960,
                 device: str | int | None = None, classes: list[int] | None = None,
                 tile: int | None = 1024, tile_overlap: float = 0.25, tile_trigger: float = 1.5,
                 min_side: int = 6):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        import torch
        self.device = (0 if torch.cuda.is_available() else "cpu") if device is None else device
        self.classes = classes
        self.tile, self.overlap, self.trigger = tile, tile_overlap, tile_trigger
        self.min_side = min_side

    def _run(self, img: np.ndarray, imgsz: int):
        r = self.model.predict(img[..., ::-1], imgsz=imgsz, conf=self.conf, iou=self.iou, device=self.device,
                               classes=self.classes, verbose=False, max_det=300)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def __call__(self, img_rgb: np.ndarray) -> list[Det]:
        h, w = img_rgb.shape[:2]
        B, S = [], []
        b, s = self._run(img_rgb, self.imgsz)
        B.append(b)
        S.append(s)
        if self.tile and max(h, w) > self.trigger * self.imgsz:
            step = int(self.tile * (1 - self.overlap))
            for y0 in range(0, max(1, h - int(self.tile * self.overlap)), step):
                for x0 in range(0, max(1, w - int(self.tile * self.overlap)), step):
                    x1, y1 = min(w, x0 + self.tile), min(h, y0 + self.tile)
                    xs, ys = max(0, x1 - self.tile), max(0, y1 - self.tile)
                    patch = img_rgb[ys:y1, xs:x1]
                    b, s = self._run(patch, min(self.tile, self.imgsz * 2 if self.imgsz * 2 < self.tile else self.tile))
                    if len(b):
                        # descarta caixas cortadas pela borda do bloco (exceto bordas da imagem)
                        m = 3
                        keep = np.ones(len(b), bool)
                        if xs > 0:
                            keep &= b[:, 0] > m
                        if ys > 0:
                            keep &= b[:, 1] > m
                        if x1 < w:
                            keep &= b[:, 2] < (x1 - xs) - m
                        if y1 < h:
                            keep &= b[:, 3] < (y1 - ys) - m
                        b, s = b[keep], s[keep]
                        b = b + np.array([xs, ys, xs, ys])
                        B.append(b)
                        S.append(s)
        boxes = np.concatenate(B) if B else np.zeros((0, 4))
        scores = np.concatenate(S) if S else np.zeros(0)
        if len(boxes) == 0:
            return []
        wh = np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1)
        ok = wh.max(1) >= self.min_side
        boxes, scores = boxes[ok], scores[ok]
        keep = nms(boxes, scores, self.iou)
        return [Det(tuple(map(float, boxes[i])), float(scores[i])) for i in keep]
