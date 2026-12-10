"""Extensao para video: rastreamento dos resistores entre quadros e fusao temporal das leituras.

Cada quadro passa pelo pipeline normal; as deteccoes sao associadas por distancia (hungaro com
limiar) a trilhas. Em cada trilha acumulam-se as log-probabilidades dos candidatos (valor, tolerancia)
com media geometrica ponderada pela confianca do detector -- um quadro desfocado, com leitura incerta,
pesa pouco e a leitura estavel domina. Ao final cada trilha tem valor, confianca fundida e status.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .codes import format_ohms


@dataclass
class Track:
    tid: int
    box: tuple[float, float, float, float]
    last_frame: int
    hits: int = 1
    evidence: dict = field(default_factory=dict)      # (ohms, tol) -> soma ponderada de log p
    weight: float = 0.0
    history: list = field(default_factory=list)

    def center(self):
        return 0.5 * (self.box[0] + self.box[2]), 0.5 * (self.box[1] + self.box[3])

    def size(self):
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])

    def add(self, reading, eps: float = 0.02):
        cands = []
        if reading.ohms is not None:
            cands.append(((reading.ohms, reading.tol), reading.confidence))
            cands += [((a["ohms"], a["tol"]), a["prob"]) for a in reading.alternatives]
        if not cands:
            return
        w = max(reading.det_conf, 0.05) * (0.3 + reading.confidence)
        seen = {k for k, _ in cands}
        for k in set(self.evidence) | seen:
            p = dict(cands).get(k, 0.0)
            self.evidence[k] = self.evidence.get(k, 0.0) + w * math.log(p + eps)
        self.weight += w
        self.history.append((reading.ohms, reading.tol, round(reading.confidence, 3)))

    def fused(self):
        """(ohms, tol, confianca fundida, status)."""
        if not self.evidence or self.weight <= 0:
            return None, None, 0.0, "ilegivel"
        keys = list(self.evidence)
        s = np.array([self.evidence[k] / self.weight for k in keys])
        p = np.exp(s - s.max())
        p /= p.sum()
        i = int(p.argmax())
        conf = float(p[i]) * min(1.0, 0.4 + 0.15 * self.hits)        # poucos quadros -> menos confianca
        st = "ok" if conf >= 0.8 else "revisar" if conf >= 0.35 else "ilegivel"
        return keys[i][0], keys[i][1], conf, st


class VideoReader:
    def __init__(self, pipeline, max_dist: float = 1.2, max_age: int = 8, min_hits: int = 3):
        self.pipe, self.max_dist, self.max_age, self.min_hits = pipeline, max_dist, max_age, min_hits
        self.tracks: list[Track] = []
        self._next = 1
        self.frame_idx = 0

    def step(self, frame_rgb: np.ndarray):
        res = self.pipe.run(frame_rgb)
        rd = res.readings
        T = [t for t in self.tracks if self.frame_idx - t.last_frame <= self.max_age]
        matched_r, matched_t = set(), set()
        if T and rd:
            C = np.zeros((len(T), len(rd)))
            for i, t in enumerate(T):
                tc = t.center()
                for j, r in enumerate(rd):
                    rc = (0.5 * (r.box[0] + r.box[2]), 0.5 * (r.box[1] + r.box[3]))
                    C[i, j] = math.hypot(tc[0] - rc[0], tc[1] - rc[1]) / max(t.size(), 1.0)
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] <= self.max_dist:
                    t = T[i]
                    t.box, t.last_frame, t.hits = rd[j].box, self.frame_idx, t.hits + 1
                    t.add(rd[j])
                    matched_t.add(i); matched_r.add(j)
        for j, r in enumerate(rd):
            if j not in matched_r:
                t = Track(self._next, r.box, self.frame_idx)
                t.add(r)
                self._next += 1
                self.tracks.append(t)
        self.frame_idx += 1
        return [t for t in self.tracks if t.last_frame == self.frame_idx - 1 and t.hits >= 1]

    def summary(self):
        out = []
        for t in self.tracks:
            if t.hits < self.min_hits:
                continue
            o, tol, c, st = t.fused()
            out.append(dict(id=t.tid, frames=t.hits, ohms=o, tolerance_pct=tol, label=(f"{format_ohms(o)} ±{tol:g}%" if o else "ilegivel"),
                            confidence=round(c, 4), status=st, last_box=[round(v, 1) for v in t.box]))
        return out


def process_video(pipe, src: str, dst: str | None = None, stride: int = 1, max_frames: int = 0, min_hits: int = 3):
    from .viz import _font, STATUS_COLOR
    from PIL import Image, ImageDraw
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    vr = VideoReader(pipe, min_hits=min_hits)
    writer = None
    n = 0
    while True:
        ok, bgr = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        if n % stride == 0:
            rgb = bgr[..., ::-1].copy()
            active = vr.step(rgb)
            if dst:
                im = Image.fromarray(rgb); dr = ImageDraw.Draw(im); f = _font(max(12, rgb.shape[1] // 90))
                for t in active:
                    o, tol, c, st = t.fused()
                    col = STATUS_COLOR[st]
                    x1, y1, x2, y2 = t.box
                    dr.rectangle([x1, y1, x2, y2], outline=col, width=3)
                    dr.text((x1, max(0, y1 - f.size - 4)), f"#{t.tid} " + (f"{format_ohms(o)} ±{tol:g}%" if o else "?"), fill=col, font=f)
                frame_out = np.asarray(im)[..., ::-1]
                if writer is None:
                    h, w = frame_out.shape[:2]
                    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
                writer.write(np.ascontiguousarray(frame_out))
        n += 1
    cap.release()
    if writer:
        writer.release()
    return vr.summary()
