"""Decodificacao probabilistica do codigo de cores.

Em vez de fixar a cor de cada faixa (argmax) e so depois converter em ohms, marginaliza-se
sobre *todas* as atribuicoes de cor validas segundo a IEC 60062:

    P(valor, tol | faixas) ∝ Σ_{c1..cn → (valor,tol)}  Π_i P_i(c_i) · prior_serie(valor) · P_geom(ordem)

e sobre as hipoteses estruturais (4 ou 5 faixas, janela de faixas consecutivas, sentido de
leitura, faixas coladas da mesma cor). O resultado e uma distribuicao sobre (valor, tolerancia)
da qual saem o valor mais provavel, sua confianca e as alternativas.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from .bands import Band
from .codes import COLORS, DIGIT, DIGIT_COLORS, MULT_COLORS, MULT_EXP, TOL, TOL_COLORS, TOL_COLORS_4B, series_prior, magnitude_prior

_CIDX = {c: i for i, c in enumerate(COLORS)}


# ----------------------------------------------------------------------------------------
# tabelas pre-computadas (vetorizadas)
# ----------------------------------------------------------------------------------------
class _Table:
    def __init__(self, nb: int):
        nd = {3: 2, 4: 2, 5: 3}[nb]
        tols = (None,) if nb == 3 else (TOL_COLORS_4B if nb == 4 else TOL_COLORS)    # 3 faixas: sem faixa de tolerancia (±20 %)
        cols, ohms, tol, pri = [], [], [], []
        first = [c for c in DIGIT_COLORS if c != "black"]
        for d0 in first:
            for rest in itertools.product(DIGIT_COLORS, repeat=nd - 1):
                digs = (d0,) + rest
                sig = int("".join(str(DIGIT[c]) for c in digs))
                for m in MULT_COLORS:
                    for t in tols:
                        cols.append([_CIDX[c] for c in ((*digs, m) if t is None else (*digs, m, t))])
                        ohms.append(sig * 10.0 ** MULT_EXP[m])
                        tl = 20.0 if t is None else TOL[t]
                        tol.append(tl)
                        pri.append(series_prior(sig, nd, nb, tl) * magnitude_prior(sig * 10.0 ** MULT_EXP[m]))
        self.cols = np.array(cols, dtype=np.int16)
        self.ohms = np.array(ohms)
        self.tol = np.array(tol)
        self.prior = np.array(pri)
        keys = np.stack([np.round(self.ohms * 1000).astype(np.int64), (self.tol * 100).astype(np.int64)], 1)
        self.ukeys, self.kid = np.unique(keys, axis=0, return_inverse=True)
        self.kid = self.kid.ravel()
        self.k_ohms = self.ukeys[:, 0] / 1000.0
        self.k_tol = self.ukeys[:, 1] / 100.0
        self.K = len(self.ukeys)


_T = {3: _Table(3), 4: _Table(4), 5: _Table(5)}


# ----------------------------------------------------------------------------------------
def _load_geom_weights() -> dict:
    import json
    import os
    p = os.path.join(os.path.dirname(__file__), "geom_model.json")
    if os.path.exists(p):
        return {int(k): np.array(v["w"]) for k, v in json.load(open(p)).items()}
    return {}


_GEOM_W = _load_geom_weights()


@dataclass
class GeomPrior:
    """Verossimilhanca da ordem de leitura a partir da geometria das faixas.

    5 faixas: regressao logistica antissimetrica ajustada em mascaras reais (tools/fit_geometry.py):
    p(ordem) = sigmoid(w . (f(ordem) - f(inversa))), f = [espacamentos/vao, larguras/vao] -- a faixa de
    tolerancia fica mais afastada das demais. Com ruido de segmentacao acerta ~77-80 % (92 % com mascara
    perfeita), por isso entra como um fator calibrado, nao como regra.
    3 e 4 faixas: o espacamento nao discrimina (acerto de ~49 % em 409 resistores) -> fator neutro;
    a direcao vem da cor da faixa de tolerancia (ouro/prata) e do prior de series E.
    """
    floor: float = 0.06

    def pdf(self, win: list[Band]) -> float:
        n = len(win)
        w = _GEOM_W.get(n)
        if w is None:
            return 0.5
        xc = np.array([b.xc for b in win])
        wd = np.array([b.width for b in win])
        g = np.diff(xc)
        if (g <= 0).any():
            return 0.5
        def f(gg, ww):
            span = gg.sum()
            return np.concatenate([gg / span, ww / span])
        d = f(g, wd) - f(g[::-1], wd[::-1])
        z = float(np.clip(w @ d, -30, 30))
        p = 1.0 / (1.0 + math.exp(-z))
        return self.floor + (1 - self.floor) * p


@dataclass
class DecodeCfg:
    p_3band: float = 0.10            # sem faixa de tolerancia (±20 %) ou tolerancia nao visivel
    p_4band: float = 0.55
    p_5band: float = 0.45
    unexplained: float = 0.04        # custo de um segmento relevante fora da janela
    geom: GeomPrior = field(default_factory=GeomPrior)
    use_geom: bool = True
    use_series: bool = True
    temperature: float = 1.0         # calibracao (T>1 suaviza)
    z_floor: float = 1e-3            # massa residual ("nenhuma hipotese explica")


@dataclass
class Candidate:
    ohms: float
    tol: float
    nbands: int
    prob: float
    colors: list[str]
    bands: list[Band]
    reversed: bool = False


@dataclass
class DecodeResult:
    best: Candidate | None
    alts: list[Candidate]
    n_segments: int
    evidence: float                  # massa absoluta da melhor hipotese


def _expand_repeats(bands: list[Band]) -> list[tuple[list[Band], float]]:
    amb = sorted([i for i, b in enumerate(bands) if b.repeat >= 1.6], key=lambda i: -bands[i].repeat)[:2]
    out = []
    for r in range(len(amb) + 1):
        for sub in itertools.combinations(amb, r):
            pen, seq = 1.0, []
            for i, b in enumerate(bands):
                if i in sub:
                    k = max(2, int(round(b.repeat)))
                    w = b.width / k
                    for j in range(k):
                        seq.append(Band(b.x0 + j * w, b.x0 + (j + 1) * w, b.probs, b.mass / k, b.height, 1.0))
                    pen *= 0.75 if b.repeat < 1.9 else 1.0
                elif i in amb:
                    pen *= 0.35 if b.repeat >= 1.9 else 0.8
                    seq.append(b)
                else:
                    seq.append(b)
            out.append((seq, pen))
    return out


def decode(bands: list[Band], cfg: DecodeCfg | None = None, topk: int = 5) -> DecodeResult:
    cfg = cfg or DecodeCfg()
    n0 = len(bands)
    if n0 < 3:
        return DecodeResult(None, [], n0, 0.0)
    mmax = max(b.mass for b in bands)
    acc = {n: np.zeros(_T[n].K) for n in (3, 4, 5)}
    hyps: list[tuple[int, np.ndarray, np.ndarray, list[Band], bool]] = []
    best_mass = 0.0
    nb_prior = {3: cfg.p_3band, 4: cfg.p_4band, 5: cfg.p_5band}
    for seq, pen in _expand_repeats(bands):
        L = len(seq)
        for nb in (3, 4, 5):
            if L < nb:
                continue
            T = _T[nb]
            for s in range(L - nb + 1):
                win = seq[s:s + nb]
                outside = seq[:s] + seq[s + nb:]
                up = 1.0
                for b in outside:
                    up *= float(np.clip(cfg.unexplained + 0.6 * (1.0 - b.mass / mmax), cfg.unexplained, 0.7))
                for rev in (False, True):
                    w = win[::-1] if rev else win
                    Q = np.stack([b.probs for b in w])
                    cw = T.prior.copy() if cfg.use_series else np.ones_like(T.prior)
                    for i in range(nb):
                        cw *= Q[i, T.cols[:, i]]
                    g = cfg.geom.pdf(w) if cfg.use_geom else 1.0
                    scale = nb_prior[nb] * g * pen * up
                    cw *= scale
                    contrib = np.bincount(T.kid, weights=cw, minlength=T.K)
                    tot = float(contrib.sum())
                    if tot <= 0:
                        continue
                    acc[nb] += contrib
                    best_mass = max(best_mass, tot)
                    hyps.append((nb, contrib, cw, w, rev))
    allm = np.concatenate([acc[3], acc[4], acc[5]])
    Z = allm.sum() + cfg.z_floor
    if allm.sum() <= 0:
        return DecodeResult(None, [], n0, 0.0)
    inv_t = 1.0 / cfg.temperature
    den = float((allm ** inv_t).sum() + cfg.z_floor ** inv_t)
    cands: list[tuple[float, int, int]] = []
    for nb in (3, 4, 5):
        idx = np.argsort(-acc[nb])[:topk]
        cands += [(float(acc[nb][k]), nb, int(k)) for k in idx if acc[nb][k] > 0]
    cands.sort(reverse=True)
    cands = cands[: topk]
    out: list[Candidate] = []
    for m, nb, k in cands:
        T = _T[nb]
        h = max((h for h in hyps if h[0] == nb), key=lambda h: h[1][k])
        sel = np.nonzero(T.kid == k)[0]
        ci = sel[int(np.argmax(h[2][sel]))]
        cols = [COLORS[j] for j in T.cols[ci]]
        out.append(Candidate(float(T.k_ohms[k]), float(T.k_tol[k]), nb, float(m ** inv_t / den), cols, list(h[3]), h[4]))
    return DecodeResult(out[0] if out else None, out[1:topk], n0, best_mass)
