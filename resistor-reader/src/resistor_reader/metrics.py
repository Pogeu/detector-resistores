"""Metricas de calibracao e selecao (leitura com abstencao)."""
from __future__ import annotations

import numpy as np


def ece(conf, correct, bins: int = 10) -> float:
    """Erro de calibracao esperado (bins uniformes em [0,1])."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(tot)


def reliability(conf, correct, bins: int = 10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        out.append((float(conf[m].mean()) if m.any() else None, float(correct[m].mean()) if m.any() else None, int(m.sum())))
    return out


def risk_coverage(conf, correct):
    """Curva risco x cobertura ordenando por confianca; retorna (coverage, risk, aurc)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    o = np.argsort(-conf, kind="stable")
    c = correct[o]
    n = np.arange(1, len(c) + 1)
    risk = 1.0 - np.cumsum(c) / n
    cov = n / len(c)
    return cov, risk, float(risk.mean())


def coverage_at_precision(conf, correct, target: float = 0.95) -> tuple[float, float]:
    """Maior cobertura cuja precisao acumulada >= target (e o limiar correspondente)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    o = np.argsort(-conf, kind="stable")
    c = correct[o]
    prec = np.cumsum(c) / np.arange(1, len(c) + 1)
    ok = np.nonzero(prec >= target)[0]
    if len(ok) == 0:
        return 0.0, 1.0
    k = ok.max()
    return float((k + 1) / len(c)), float(conf[o][k])
