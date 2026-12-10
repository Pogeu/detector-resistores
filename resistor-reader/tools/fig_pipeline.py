"""Diagrama da arquitetura (figura do relatorio e dos slides)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, LIGHT, ORANGE, GREEN = "#063B70", "#E8F0F8", "#D9822B", "#2E8B57"
out = sys.argv[1] if len(sys.argv) > 1 else "pipeline.png"

fig, ax = plt.subplots(figsize=(12.0, 4.3))
ax.set_xlim(0, 120); ax.set_ylim(0, 43); ax.axis("off")


def box(x, y, w, h, title, sub="", fc=LIGHT, ec=BLUE, tc=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="top", fontsize=9.6, fontweight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h - 8.2, sub, ha="center", va="top", fontsize=7.6, color="#222", linespacing=1.35)


def arrow(x1, y1, x2, y2, c=BLUE, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.6, color=c,
                                 connectionstyle=f"arc3,rad={rad}"))


Y, H, W = 21, 18, 21.5
box(1, Y, 16, H, "Imagem", "foto com N\nresistores\n(qualquer escala)")
box(20, Y, W, H, "Pré-processamento", "balanço de branco\n(gray-world), CLAHE\nem L, filtro bilateral")
box(44.5, Y, W, H, "Detecção + contagem", "YOLO26s, blocos de\n1024 px sobrepostos,\nNMS (IoU + contenção)")
box(69, Y, W, H, "Leitura por resistor", "recorte → 1ª passada →\neixo (PCA) → giro p/\nhorizontal → 2ª passada")
box(93.5, Y, 25.5, H, "Decodificador", "P(valor, tol | faixas)\npor marginalização\nIEC 60062 + priors")
for x1, x2 in ((17.6, 19.4), (41.9, 43.9), (66.4, 68.4), (90.9, 92.9)):
    arrow(x1, Y + H / 2, x2, Y + H / 2)
box(44.5, 1.5, 46.5, 14.5, "Segmentador de faixas", "UNet++ / EfficientNet-b2, 13 classes (fundo + 12 cores),\nentrada 384 px, TTA por espelhamento; evidência por\ncoluna → faixas (largura, massa, repetição)",
    fc="#FDF3E6", ec=ORANGE, tc="#9A5410")
box(93.5, 1.5, 25.5, 14.5, "Saída calibrada", "N, valor ± tolerância,\nconfiança P e status:\nok · revisar · ilegível",
    fc="#E9F6EF", ec=GREEN, tc="#1D6B42")
arrow(79.8, 16.6, 79.8, Y - 0.6, c=ORANGE)       # segmentador alimenta a leitura
arrow(106.2, Y - 0.6, 106.2, 16.6, c=GREEN)      # decodificador produz a saida
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print("ok", out)
