from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


def preview(root: Path, output: Path, count: int = 8) -> Path:
    images = root / "test" / "images"
    labels = root / "test" / "labels"
    positive = [p for p in sorted(images.iterdir()) if (labels / f"{p.stem}.txt").is_file() and (labels / f"{p.stem}.txt").read_text(encoding="utf-8").strip()]
    negative = [p for p in sorted(images.iterdir()) if (labels / f"{p.stem}.txt").is_file() and not (labels / f"{p.stem}.txt").read_text(encoding="utf-8").strip()]
    chosen = positive[: count - min(2, len(negative))] + negative[:2]
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = (len(chosen) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(16, rows * 4))
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for index, (ax, path) in enumerate(zip(axes, chosen), 1):
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        label = labels / f"{path.stem}.txt"
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Amostra {index} | {len(label.read_text(encoding='utf-8').splitlines())} resistores")
        ax.axis("off")
    for ax in axes[len(chosen):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(preview(args.root, args.output))
