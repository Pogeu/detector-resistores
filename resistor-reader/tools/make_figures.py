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


def fig_color_code(out: str):
    """Ilustração didática: como ler um resistor de 4 faixas e a tabela cor -> dígito."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
    C = dict(preto="#111111", marrom="#8B4A1B", vermelho="#D62828", laranja="#F77F00", amarelo="#F2C100",
             verde="#2E9B4B", azul="#1F5FD0", violeta="#8A3FD1", cinza="#8C8C8C", branco="#FFFFFF",
             dourado="#C9A227", prata="#BFC5CC")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    # corpo e terminais
    ax.plot([4, 24], [34, 34], color="#9AA0A6", lw=4, solid_capstyle="round")
    ax.plot([76, 96], [34, 34], color="#9AA0A6", lw=4, solid_capstyle="round")
    ax.add_patch(FancyBboxPatch((24, 27), 52, 14, boxstyle="round,pad=0,rounding_size=6", fc="#E9D8B4", ec="#B79F6B", lw=1.5))
    bands = [(32, "amarelo", "1ª faixa\namarelo\n= 4"), (42, "violeta", "2ª faixa\nvioleta\n= 7"),
             (52, "vermelho", "3ª faixa\nvermelho\n= ×100"), (67, "dourado", "4ª faixa\ndourado\n= ±5%")]
    for x, c, lab in bands:
        ax.add_patch(Rectangle((x, 27.6), 3.4, 12.8, fc=C[c], ec="#222222", lw=0.6))
        ax.plot([x + 1.7, x + 1.7], [27, 22.5], color="#555555", lw=0.8)
        ax.text(x + 1.7, 18.6, lab, ha="center", va="center", fontsize=9, color="#0B2A4A")
    ax.text(50, 44, "47 × 100 = 4.700 Ω = 4,7 kΩ ±5%", ha="center", va="center", fontsize=13, fontweight="bold", color="#0B2A4A")
    # tabela cor -> dígito
    ax.text(50, 12.8, "Cor de cada dígito (1ª e 2ª faixas)", ha="center", fontsize=10, color="#0B2A4A", fontweight="bold")
    digs = ["preto", "marrom", "vermelho", "laranja", "amarelo", "verde", "azul", "violeta", "cinza", "branco"]
    for i, c in enumerate(digs):
        x = 9 + i * 9.1
        ax.add_patch(Circle((x, 6.4), 2.6, fc=C[c], ec="#222222", lw=0.8))
        ax.text(x, 6.4, str(i), ha="center", va="center", fontsize=10, fontweight="bold",
                color="white" if c in ("preto", "marrom", "azul", "violeta", "verde", "vermelho", "cinza") else "black")
        ax.text(x, 1.4, c, ha="center", va="center", fontsize=7.5, color="#0B2A4A")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_steps(out: str):
    """Os quatro passos do sistema, em linguagem simples (para a apresentação)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
    steps = [("1", "Achar", "Um detector marca\ncada resistor\nna foto", "#1F5FD0"),
             ("2", "Alinhar", "Gira o resistor para\na horizontal e separa\nas faixas de cor", "#2E9B4B"),
             ("3", "Decifrar", "Calcula a chance\nde cada valor\npossível", "#F77F00"),
             ("4", "Responder", "Dá valor, tolerância\ne a confiança: ok,\nrevisar ou ilegível", "#8A3FD1")]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    w, gap, x0 = 22.2, 3.4, 0.5
    for i, (n, title, desc, col) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 1), w, 28, boxstyle="round,pad=0,rounding_size=2.2", fc="#F3F7FC", ec=col, lw=2.4))
        ax.add_patch(Circle((x + 3.6, 24.4), 2.5, fc=col, ec="none"))
        ax.text(x + 3.6, 24.4, n, ha="center", va="center", fontsize=15, fontweight="bold", color="white")
        ax.text(x + 7.0, 24.4, title, ha="left", va="center", fontsize=13.5, fontweight="bold", color="#0B2A4A")
        ax.text(x + w / 2, 11.5, desc, ha="center", va="center", fontsize=11.5, color="#0B2A4A", linespacing=1.5)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + w + 0.4, 15), (x + w + gap - 0.4, 15), arrowstyle="-|>", mutation_scale=18, color="#0B2A4A", lw=1.8))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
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
    fig_color_code(os.path.join(a.out, "codigo_cores.png"))
    fig_steps(os.path.join(a.out, "passos.png"))
    d = os.path.join(a.results, "final_demo")
    panels = [("IMG_20260920_232100_anotada.jpg", "(a) fita: 14 de 15 detectados"),
              ("comp_000_preto_anotada.jpg", "(b) cena sintética: 9 de 9"),
              ("res1clc_anotada.jpg", "(c) pacote MATLAB: 220 Ω e 1 kΩ")]
    if all(os.path.exists(os.path.join(d, f)) for f, _ in panels):
        fig_qualitative(os.path.join(a.out, "qualitativo.png"), [(os.path.join(d, f), c) for f, c in panels])


if __name__ == "__main__":
    main()
