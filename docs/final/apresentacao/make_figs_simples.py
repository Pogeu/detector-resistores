"""Figuras simples para a apresentação (linguagem para público geral).

Gera em figs/: exemplo.png, ganho.png, confianca.png.
Uso: python make_figs_simples.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

FIG = Path(__file__).resolve().parent / "figs"
NAVY, BLUE, GRAY = "#0B2A4A", "#1F5FD0", "#9AA3AF"
plt.rcParams["font.family"] = "DejaVu Sans"


def fig_exemplo():
    """Quatro etapas do exemplo (recortes da figura detalhada) + resultado em texto grande."""
    src = Image.open(FIG / "example_hires.png").convert("RGB")
    h = src.height - 24            # descarta a faixa azul de título (24 px)
    w = 318                        # mesma proporção em todos os recortes
    painéis = [("1. Achar", 0), ("2. Girar", 656), ("3. Faixas", 1058)]
    fig = plt.figure(figsize=(12, 3.5))
    gs = fig.add_gridspec(1, 4, wspace=0.10)
    for i, (titulo, x0) in enumerate(painéis):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(src.crop((x0, 24, x0 + w, 24 + h)))
        ax.set_title(titulo, fontsize=15, fontweight="bold", color=NAVY, pad=8)
        ax.axis("off")
    ax = fig.add_subplot(gs[0, 3])
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(FancyBboxPatch((4, 4), w - 8, h - 8, boxstyle="round,pad=0,rounding_size=14",
                                fc="#F3F7FC", ec="#2E9B4B", lw=2.6))
    ax.set_title("4. Responder", fontsize=15, fontweight="bold", color=NAVY, pad=8)
    ax.text(w / 2, h * 0.20, "verde · azul\nvermelho · dourado", ha="center", va="center", fontsize=12, color=NAVY, linespacing=1.5)
    ax.text(w / 2, h * 0.52, "5,6 kΩ ±5%", ha="center", va="center", fontsize=19, fontweight="bold", color=NAVY)
    ax.text(w / 2, h * 0.80, "confiança 0,95: ok", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#2E7D32")
    fig.savefig(FIG / "exemplo.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _barras(out, rotulos, valores, cores, legendas, ylabel, titulo=None, figsize=(6.4, 4.6)):
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(rotulos, valores, color=cores, width=0.55)
    for b, v, leg in zip(bars, valores, legendas):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}".replace(".", ",") + "%", ha="center", va="bottom",
                fontsize=20, fontweight="bold", color=NAVY)
        if leg:
            ax.text(b.get_x() + b.get_width() / 2, 4, leg, ha="center", va="bottom", fontsize=13, color="white", fontweight="bold", linespacing=1.3)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(ylabel, fontsize=13, color=NAVY)
    ax.tick_params(axis="x", labelsize=13, colors=NAVY)
    ax.tick_params(axis="y", labelsize=12, colors=NAVY)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if titulo:
        ax.set_title(titulo, fontsize=14, color=NAVY, fontweight="bold")
    fig.savefig(FIG / out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_ganho():
    # 693 imagens com máscaras reais: argmax 81,4% -> decodificador completo 97,7%
    _barras("ganho.png", ["Escolher a cor\nmais provável\nde cada faixa", "Decodificador\npor probabilidades"],
            [81.4, 97.7], [GRAY, BLUE], [None, None], "leituras corretas (%)")


def fig_confianca():
    # RB-2: 171 recortes de grupos inéditos; ok = 65% dos resistores com 99,1% de acerto
    _barras("confianca.png", ["Todos os resistores\n(sempre responde)", "Só os marcados\ncomo ok"],
            [92.4, 99.1], [GRAY, "#2E9B4B"], ["100% dos\nresistores", "65% dos\nresistores"], "leituras corretas (%)")


if __name__ == "__main__":
    fig_exemplo()
    fig_ganho()
    fig_confianca()
    print("ok")
