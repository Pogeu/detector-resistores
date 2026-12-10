"""Gera as figuras de resultados do relatorio/apresentacao a partir dos JSON/CSV de avaliacao.

    python tools/make_figures.py --results work/results --out work/figs
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE = "#1F4E79"
GREY = "#9AA5B1"
RED = "#B03A2E"
GREEN = "#2E7D32"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})


def load_summary(path):
    d = json.load(open(path))
    d.pop("args", None)
    return d


def fig_ablation(res, out):
    names = [("full", "completo"), ("p1", "1 passada"), ("notta", "sem flip-TTA"),
             ("nogeom", "sem geometria"), ("noseries", "sem série E"), ("nogeom_noseries", "sem ambos")]
    vals, labs = [], []
    for k, lab in names:
        p = os.path.join(res, f"rb2_{k}.summary.json")
        if os.path.exists(p):
            vals.append(100 * load_summary(p)["top_exact"])
            labs.append(lab)
    if not vals:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    cols = [BLUE if l == "completo" else GREY for l in labs]
    b = ax.bar(labs, vals, color=cols)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=10)
    ax.set_ylabel("valor + tolerância exatos (%)")
    ax.set_ylim(0, max(vals) + 10)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ablacao_rb2.png"))
    plt.close(fig)


def fig_oracle(res, out):
    p = os.path.join(res, "oracle_ablation_cv.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    names = ["rigido (argmax)", "sem geometria e sem series", "sem prior geometrico", "sem prior de series E", "probabilistico completo"]
    labs = ["argmax\nrígido", "sem geom.\nsem série", "sem\ngeometria", "sem\nsérie E", "completo"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(names))
    w = 0.38
    v4 = [100 * d[n]["by_bands"]["4"] for n in names]
    v5 = [100 * d[n]["by_bands"]["5"] for n in names]
    b1 = ax.bar(x - w / 2, v4, w, label="4 faixas", color=GREY)
    b2 = ax.bar(x + w / 2, v5, w, label="5 faixas", color=BLUE)
    for r, v in list(zip(b1, v4)) + list(zip(b2, v5)):
        ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("valor + tolerância exatos (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "oracle.png"))
    plt.close(fig)


def fig_reliability(res, out):
    p = os.path.join(res, "calibration.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))["T=1"]
    rel = np.array([r for r in d["reliability"] if all(v is not None for v in r)], dtype=float)
    rc = d["risk_coverage"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ax = axs[0]
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    ax.scatter(rel[:, 0], rel[:, 1], s=8 + 3 * rel[:, 2], color=BLUE, zorder=3)
    ax.plot(rel[:, 0], rel[:, 1], color=BLUE, lw=1)
    ax.set_xlabel("confiança prevista")
    ax.set_ylabel("acurácia observada")
    ax.set_title(f"Calibração (ECE = {d['test_ece']:.3f})", fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax = axs[1]
    ax.plot(100 * np.array(rc[0]), 100 * np.array(rc[1]), color=RED)
    ax.set_xlabel("cobertura (%)")
    ax.set_ylabel("erro nas leituras aceitas (%)")
    ax.set_title(f"Risco-cobertura (AURC = {d['test_aurc']:.3f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "calibracao_rb2.png"))
    plt.close(fig)


def fig_qualitative(out: str, panels):
    """Montagem de saídas anotadas: panels = [(caminho, legenda), ...]."""
    import matplotlib.pyplot as plt
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p, _ in panels]
    h = 900
    ims = [im.resize((int(im.width * h / im.height), h), Image.LANCZOS) for im in ims]
    ratios = [im.width for im in ims]
    fig, axs = plt.subplots(1, len(ims), figsize=(sum(ratios) / 260, h / 260 + 0.35),
                            gridspec_kw=dict(width_ratios=ratios, wspace=0.02))
    for ax, im, (_, cap) in zip(axs, ims, panels):
        ax.imshow(im)
        ax.set_title(cap, fontsize=9)
        ax.axis("off")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/pedro/faculdade/work/results")
    ap.add_argument("--out", default="/home/pedro/faculdade/work/figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_ablation(a.results, a.out)
    fig_reliability(a.results, a.out)
    fig_oracle(a.results, a.out)
    d = os.path.join(a.results, "final_demo")
    panels = [("IMG_20260920_232100_anotada.jpg", "(a) fita: 14 de 15 detectados"),
              ("comp_000_preto_anotada.jpg", "(b) cena sintética: 9 de 9"),
              ("res1clc_anotada.jpg", "(c) pacote MATLAB: 220 Ω e 1 kΩ")]
    if all(os.path.exists(os.path.join(d, f)) for f, _ in panels):
        fig_qualitative(os.path.join(a.out, "qualitativo.png"), [(os.path.join(d, f), c) for f, c in panels])


if __name__ == "__main__":
    main()
