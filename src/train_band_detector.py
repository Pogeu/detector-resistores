"""Train a color-band detector without hue-changing augmentations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def train(
    data_yaml: Path,
    output: Path,
    *,
    epochs: int = 60,
    image_size: int = 640,
    batch: int = 16,
    workers: int = 4,
    run_name: str = "resistor_bands_v2_yolo26n",
) -> Path:
    data_yaml = data_yaml.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml não encontrado: {data_yaml}")
    output.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo26n.pt")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=workers,
        patience=15,
        seed=42,
        deterministic=True,
        hsv_h=0.0,
        hsv_s=0.12,
        hsv_v=0.12,
        degrees=10.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.0,
        close_mosaic=8,
        project=str(output.resolve()),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    best = output.resolve() / run_name / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"YOLO não produziu best.pt em {best}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_yaml", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(train(args.data_yaml, args.output, epochs=args.epochs, image_size=args.imgsz, batch=args.batch, workers=args.workers))


if __name__ == "__main__":
    main()
