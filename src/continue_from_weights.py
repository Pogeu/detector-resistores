"""Continue training from checkpoint weights with a fresh optimizer."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def continue_training(checkpoint: Path, data_yaml: Path, output: Path) -> Path:
    checkpoint = checkpoint.resolve()
    data_yaml = data_yaml.resolve()
    output = output.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not data_yaml.is_file():
        raise FileNotFoundError(data_yaml)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    completed = int(saved.get("epoch", -1)) + 1
    total_epochs = int(saved.get("train_args", {}).get("epochs", 60))
    remaining = max(total_epochs - completed, 1)
    print(f"Checkpoint: {completed} épocas concluídas; treinando mais {remaining}.")

    model = YOLO(str(checkpoint))
    model.train(
        data=str(data_yaml),
        epochs=remaining,
        imgsz=640,
        batch=24,
        device=0,
        workers=4,
        patience=20,
        seed=42,
        deterministic=True,
        close_mosaic=10,
        project=str(output),
        name="samu_v2_resistor_yolo26n_gpu5060",
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    best = output / "samu_v2_resistor_yolo26n_gpu5060" / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data_yaml", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    print(continue_training(args.checkpoint, args.data_yaml, args.output))


if __name__ == "__main__":
    main()
