"""Train a one-class YOLO26 detector using the cited Roboflow dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def train(
    data_yaml: Path,
    output: Path,
    epochs: int = 30,
    image_size: int = 640,
    batch: int = 32,
    workers: int = 4,
    run_name: str = "samu_v2_resistor_yolo26n",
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
        patience=20,
        seed=42,
        deterministic=True,
        close_mosaic=10,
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
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(train(args.data_yaml, args.output, args.epochs, args.imgsz, args.batch, args.workers))


if __name__ == "__main__":
    main()
