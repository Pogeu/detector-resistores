"""Das probabilidades por pixel as faixas ordenadas ao longo do eixo do resistor."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .codes import COLORS


@dataclass
class Band:
    x0: float
    x1: float
    probs: np.ndarray            # (12,) em ordem COLORS, soma 1
    mass: float                  # evidencia total (soma de P(faixa) nas colunas)
    height: float = 0.0          # extensao vertical media (px)
    repeat: float = 1.0          # largura / largura-unitaria (>=1.6 sugere faixas iguais coladas)
    extra: dict = field(default_factory=dict)

    @property
    def xc(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def width(self) -> float:
        return max(self.x1 - self.x0, 1e-6)

    @property
    def color(self) -> str:
        return COLORS[int(np.argmax(self.probs))]

    @property
    def conf(self) -> float:
        return float(self.probs.max())


# --------------------------------------------------------------------------------------
# eixo
# --------------------------------------------------------------------------------------
def estimate_axis(probs: np.ndarray, min_area_frac: float = 0.02):
    """Estima o angulo do eixo (graus, convencao ``rotate_to_horizontal``) e o centro das faixas.

    Combina (i) a reta ajustada aos centroides das componentes por cor e (ii) a direcao
    perpendicular ao maior eixo de cada faixa (faixas sao listras transversais).
    Retorna (angulo_deg, (cx, cy), confianca) ou ``None`` se nao houver faixas.
    """
    pb = 1.0 - probs[0]
    lab = probs[1:].argmax(0)
    mask = pb > 0.5
    if mask.sum() < 30:
        return None
    comps = []                                           # (area, cx, cy, ang_listra, alongamento)
    total = float(mask.sum())
    for c in range(12):
        m = ((lab == c) & mask).astype(np.uint8)
        if m.sum() < 8:
            continue
        n, cc, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if a < max(10, min_area_frac * total):
                continue
            ys, xs = np.nonzero(cc == k)
            cov = np.cov(np.stack([xs, ys]).astype(np.float64)) + 1e-6 * np.eye(2)
            w, v = np.linalg.eigh(cov)
            el = float(np.sqrt(w[1] / max(w[0], 1e-9)))
            ang = float(np.degrees(np.arctan2(v[1, 1], v[0, 1])))     # direcao do maior eixo
            comps.append((float(a), float(cen[k][0]), float(cen[k][1]), ang, el))
    if not comps:
        return None
    A = np.array(comps)
    w = A[:, 0] / A[:, 0].sum()
    center = (A[:, 1:3] * w[:, None]).sum(0)

    # (i) centroides
    th_c, conf_c = None, 0.0
    if len(A) >= 3:
        d = A[:, 1:3] - center
        cov = (d * w[:, None]).T @ d
        ev, evec = np.linalg.eigh(cov)
        ratio = float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))
        th_c = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
        conf_c = float(np.clip((ratio - 1.0) / 2.5, 0, 1))
    # (ii) listras
    el_w = np.clip(A[:, 4] - 1.0, 0, 3) * A[:, 0]
    th_s, conf_s = None, 0.0
    if el_w.sum() > 0:
        s2 = (el_w * np.sin(np.radians(2 * A[:, 3]))).sum()
        c2 = (el_w * np.cos(np.radians(2 * A[:, 3]))).sum()
        th_s = (0.5 * np.degrees(np.arctan2(s2, c2)) + 90.0)
        conf_s = float(np.clip(np.hypot(s2, c2) / (el_w.sum() + 1e-9), 0, 1)) * float(np.clip(np.average(A[:, 4], weights=A[:, 0]) - 1.0, 0, 1.5) / 1.5)

    def diff(a, b):
        d = (a - b + 90) % 180 - 90
        return abs(d)

    if th_c is not None and th_s is not None:
        if diff(th_c, th_s) < 22:
            ws, wc = conf_s + 1e-3, conf_c + 1e-3
            x = ws * np.cos(np.radians(2 * th_s)) + wc * np.cos(np.radians(2 * th_c))
            y = ws * np.sin(np.radians(2 * th_s)) + wc * np.sin(np.radians(2 * th_c))
            th, conf = 0.5 * np.degrees(np.arctan2(y, x)), max(conf_c, conf_s)
        else:
            th, conf = (th_c, conf_c) if conf_c >= conf_s else (th_s, conf_s)
    elif th_c is not None:
        th, conf = th_c, conf_c
    elif th_s is not None:
        th, conf = th_s, conf_s
    else:
        return None
    th = (th + 90) % 180 - 90                                           # [-90, 90)
    return float(th), (float(center[0]), float(center[1])), float(conf)


# --------------------------------------------------------------------------------------
# extracao de faixas no quadro alinhado (eixo horizontal)
# --------------------------------------------------------------------------------------
def extract_bands(probs: np.ndarray, min_rel_mass: float = 0.06, thr_rel: float = 0.22) -> list[Band]:
    """Segmenta o perfil por colunas em faixas. ``probs``: (13,H,W) no quadro alinhado."""
    pb = 1.0 - probs[0]
    H, W = pb.shape
    if pb.sum() < 20:
        return []
    # linhas relevantes: concentram massa de faixas
    rows = pb.sum(1)
    ys = np.nonzero(rows > 0.25 * rows.max())[0]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    P = probs[1:, y0:y1, :]                                              # (12, h, W)
    E = P.sum(1).T                                                       # (W, 12)
    S = E.sum(1)
    k = max(3, W // 100) | 1
    Ss = np.convolve(S, np.ones(k) / k, mode="same")
    thr = thr_rel * np.percentile(Ss[Ss > 0.5], 90) if (Ss > 0.5).any() else 1e9
    on = Ss > thr
    # runs
    runs, i = [], 0
    while i < W:
        if on[i]:
            j = i
            while j + 1 < W and on[j + 1]:
                j += 1
            runs.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    # separa por troca de cor dominante / vale profundo
    segs: list[tuple[int, int]] = []
    dom = E.argmax(1)
    dom_s = cv2.medianBlur(dom.astype(np.uint8)[None, :], 5)[0] if W >= 5 else dom
    for a, b in runs:
        cut = [a]
        for x in range(a + 3, b - 3):
            if dom_s[x] != dom_s[x - 1] and S[x - 3:x].mean() > 0 and S[x:x + 3].mean() > 0:
                # exige que a nova cor persista por pelo menos 3 colunas
                if (dom_s[x:x + 3] == dom_s[x]).all() and (dom_s[x - 3:x] == dom_s[x - 1]).all():
                    cut.append(x)
        # vales profundos dentro de um run (faixas encostadas e da mesma cor)
        sm = Ss[a:b]
        for x in range(a + 3, b - 3):
            if sm[x - a] < 0.45 * min(sm[:x - a].max(), sm[x - a:].max()) and sm[x - a] == sm[max(0, x - a - 3):x - a + 4].min():
                cut.append(x)
        cut = sorted(set(cut)) + [b]
        for u, v in zip(cut[:-1], cut[1:]):
            if v - u >= 2:
                segs.append((u, v))
    if not segs:
        return []
    bands = []
    for u, v in segs:
        e = E[u:v].sum(0)
        m = float(e.sum())
        if m <= 0:
            continue
        hh = float((P[:, :, u:v].sum(0) > 0.5).sum(0).mean())
        bands.append(Band(float(u), float(v), (e / m), m, hh))
    if not bands:
        return []
    mmax = max(b.mass for b in bands)
    bands = [b for b in bands if b.mass >= min_rel_mass * mmax]
    # unidade de largura = mediana
    ws = np.array([b.width for b in bands])
    u = float(np.median(ws)) if len(ws) else 1.0
    for b in bands:
        b.repeat = b.width / max(u, 1e-6)
    return sorted(bands, key=lambda b: b.xc)
