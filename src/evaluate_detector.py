"""Evaluate resistor detection and exact image counts on Roboflow test split."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import yaml
from ultralytics import YOLO


def evaluate(data_yaml: Path, weights: Path, output: Path, confidence: float = 0.25, image_size: int = 640) -> dict:
    data_yaml = data_yaml.resolve()
    weights = weights.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(config.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    image_dir = root / "test" / "images"
    label_dir = root / "test" / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError("A avaliação exige as pastas test/images e test/labels")

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), split="test", imgsz=image_size, conf=confidence, workers=0, plots=True, verbose=False)
    rows = []
    latencies = []
    exact = 0
    positive_images = positive_exact = 0
    negative_images = negative_exact = 0
    gt_total = pred_total = 0
    for image_path in sorted(p for p in image_dir.iterdir() if p.is_file()):
        label_path = label_dir / f"{image_path.stem}.txt"
        gt_count = sum(bool(line.strip()) for line in label_path.read_text(encoding="utf-8").splitlines()) if label_path.exists() else 0
        started = time.perf_counter()
        result = model.predict(source=str(image_path), conf=confidence, imgsz=image_size, verbose=False)[0]
        latencies.append((time.perf_counter() - started) * 1000)
        pred_count = len(result.boxes) if result.boxes is not None else 0
        is_exact = pred_count == gt_count
        exact += is_exact
        if gt_count:
            positive_images += 1
            positive_exact += is_exact
        else:
            negative_images += 1
            negative_exact += is_exact
        gt_total += gt_count
        pred_total += pred_count
        rows.append({"image": image_path.name, "ground_truth_count": gt_count, "predicted_count": pred_count, "count_error": pred_count - gt_count, "exact": int(is_exact)})

    with (output / "per_image_counts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys() if rows else ["image", "ground_truth_count", "predicted_count", "exact"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "dataset_version": 2,
        "test_images": len(rows),
        "ground_truth_resistors": gt_total,
        "predicted_resistors": pred_total,
        "exact_count_images": exact,
        "exact_count_rate": exact / max(1, len(rows)),
        "positive_test_images": positive_images,
        "exact_count_positive_images": positive_exact,
        "exact_count_rate_positive_images": positive_exact / max(1, positive_images),
        "negative_test_images": negative_images,
        "exact_count_negative_images": negative_exact,
        "exact_count_rate_negative_images": negative_exact / max(1, negative_images),
        "false_positive_count_on_empty_images": sum(r["predicted_count"] for r in rows if r["ground_truth_count"] == 0),
        "count_mae": sum(abs(r["predicted_count"] - r["ground_truth_count"]) for r in rows) / max(1, len(rows)),
        "median_latency_ms_per_image": statistics.median(latencies) if latencies else None,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "confidence_threshold": confidence,
        "image_size": image_size,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_yaml", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data_yaml, args.weights, args.output, args.confidence, args.imgsz), indent=2))


if __name__ == "__main__":
    main()
