"""Dataset de segmentacao de faixas (treino) com aumentos fisicamente plausiveis.

O recorte de treino imita o que o detector entrega em producao: uma caixa com margem
variavel em torno do resistor, em orientacao arbitraria (modo 1a passada) ou ja
alinhada ao eixo (modo 2a passada).
"""
from __future__ import annotations

import random

import albumentations as A
import cv2
import numpy as np
from torch.utils.data import Dataset

from .align import axis_angle_deg, letterbox, principal_axis, rotate_to_horizontal

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NUM_CLASSES = 13


def normalize(img_rgb_uint8: np.ndarray) -> np.ndarray:
    x = img_rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)


def _photometric(strength: float = 1.0) -> A.Compose:
    """Iluminacao, balanco de branco, desfoque, ruido e JPEG. Sem alteracao de matiz global."""
    return A.Compose([
        A.RandomBrightnessContrast(0.30 * strength, 0.30 * strength, p=0.9),
        A.RandomGamma((70, 140), p=0.5),
        A.RGBShift(14, 14, 14, p=0.5),                       # deslocamento de balanco de branco
        A.OneOf([A.GaussianBlur((3, 7)), A.MotionBlur((3, 9)), A.Defocus((2, 5))], p=0.35),
        A.OneOf([A.GaussNoise(std_range=(0.02, 0.12)), A.ISONoise()], p=0.35),
        A.ImageCompression(quality_range=(35, 95), p=0.4),
        A.CLAHE(clip_limit=3.0, p=0.15),
    ])


def _light_gradient(img: np.ndarray, p: float = 0.4) -> np.ndarray:
    """Gradiente de iluminacao linear suave (0.6-1.15x) em direcao aleatoria."""
    if random.random() > p:
        return img
    h, w = img.shape[:2]
    th = random.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = ((xx - w / 2) * np.cos(th) + (yy - h / 2) * np.sin(th)) / (0.5 * np.hypot(h, w))
    g = 1.0 + random.uniform(0.1, 0.45) * t * random.choice([-1, 1])
    return np.clip(img.astype(np.float32) * np.clip(g, 0.5, 1.3)[..., None], 0, 255).astype(np.uint8)


class SegDataset(Dataset):
    def __init__(self, items: list[dict], size: int = 384, train: bool = True,
                 p_aligned: float = 0.5, margin_range=(0.15, 0.9)):
        self.items, self.size, self.train = items, size, train
        self.p_aligned = p_aligned
        self.margin_range = margin_range
        self.photo = _photometric()
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self):
        return len(self.items)

    def _load(self, i):
        it = self.items[i]
        img = cv2.cvtColor(cv2.imread(it["image"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        m = cv2.imread(it["mask"], cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[..., 0]
        return img, m.astype(np.uint8)

    def sample_weights(self):
        """Peso inverso a frequencia da classe mais rara presente (balanceamento de cores raras)."""
        from collections import Counter
        sets, cnt = [], Counter()
        for i in range(len(self)):
            _, m = self._load(i)
            s = {int(c) for c in np.unique(m) if c != 0}
            sets.append(s)
            cnt.update(s)
        inv = {c: 1.0 / n for c, n in cnt.items()}
        w = np.array([max((inv[c] for c in s), default=min(inv.values())) for s in sets])
        return (w / w.mean()).tolist()

    def __getitem__(self, i):
        img, m = self._load(i)
        if self.train:
            img, m = self._train_view(img, m)
            img = self.photo(image=img)["image"]
            img = _light_gradient(img)
        else:
            img, m = self._eval_view(img, m)
        return normalize(img), m.astype(np.int64)

    # ---- vistas -----------------------------------------------------------------
    def _band_points(self, m):
        ys, xs = np.nonzero(m)
        if len(xs) < 20:
            return None
        return np.stack([xs, ys], 1)

    def _train_view(self, img, m):
        pts = self._band_points(m)
        h, w = m.shape
        if pts is not None and random.random() < self.p_aligned:
            c, ax, _ = principal_axis(pts)
            ang = axis_angle_deg(ax) + random.uniform(-8, 8)
            if random.random() < 0.5:
                ang += 180
        else:
            ang = random.uniform(0, 360)
            c = pts.mean(0) if pts is not None else np.array([w / 2, h / 2])
        img_r, M = rotate_to_horizontal(img, tuple(c), ang)
        m_r = cv2.warpAffine(m, M, img_r.shape[1::-1], flags=cv2.INTER_NEAREST, borderValue=0)
        if random.random() < 0.5:                                   # espelhamento vertical
            img_r, m_r = img_r[::-1], m_r[::-1]
        # recorte em torno do conteudo com margem aleatoria
        ys, xs = np.nonzero(m_r)
        if len(xs) > 0:
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            side = max(x1 - x0, y1 - y0, 8)
            mg = random.uniform(*self.margin_range) * side
            # recorte retangular: ao alinhar, a largura domina
            cx0, cx1 = int(x0 - mg), int(x1 + mg)
            cy0, cy1 = int(y0 - mg), int(y1 + mg)
            H, W = m_r.shape
            cx0, cy0, cx1, cy1 = max(0, cx0), max(0, cy0), min(W, cx1), min(H, cy1)
            img_r, m_r = img_r[cy0:cy1, cx0:cx1], m_r[cy0:cy1, cx0:cx1]
        # escala aleatoria + letterbox
        s = random.uniform(0.75, 1.25)
        hh, ww = m_r.shape
        img_r = cv2.resize(img_r, (max(8, int(ww * s)), max(8, int(hh * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        m_r = cv2.resize(m_r, (img_r.shape[1], img_r.shape[0]), interpolation=cv2.INTER_NEAREST)
        img_l, _, _ = letterbox(np.ascontiguousarray(img_r), self.size, fill=0)
        m_l, _, _ = letterbox(np.ascontiguousarray(m_r), self.size, fill=0, interp=cv2.INTER_NEAREST)
        return img_l, m_l

    def _eval_view(self, img, m):
        """Avaliacao: eixo alinhado pelas proprias bandas (equivale a 2a passada ideal)."""
        pts = self._band_points(m)
        h, w = m.shape
        if pts is not None:
            c, ax, _ = principal_axis(pts)
            img_r, M = rotate_to_horizontal(img, tuple(c), axis_angle_deg(ax))
            m_r = cv2.warpAffine(m, M, img_r.shape[1::-1], flags=cv2.INTER_NEAREST, borderValue=0)
            ys, xs = np.nonzero(m_r)
            side = max(xs.max() - xs.min(), ys.max() - ys.min(), 8)
            mg = 0.5 * side
            H, W = m_r.shape
            cx0, cx1 = max(0, int(xs.min() - mg)), min(W, int(xs.max() + mg))
            cy0, cy1 = max(0, int(ys.min() - mg)), min(H, int(ys.max() + mg))
            img, m = img_r[cy0:cy1, cx0:cx1], m_r[cy0:cy1, cx0:cx1]
        img_l, _, _ = letterbox(np.ascontiguousarray(img), self.size, fill=0)
        m_l, _, _ = letterbox(np.ascontiguousarray(m), self.size, fill=0, interp=cv2.INTER_NEAREST)
        return img_l, m_l
