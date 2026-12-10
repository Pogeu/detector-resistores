"""Evaluate band boxes, ordered color sequences, and decoded values."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

from band_value import Band, decode_bands


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_names(raw_names) -> list[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names[key]) for key in sorted(raw_names, key=lambda key: int(key))]
    return [str(name) for name in raw_names]


def _split_dirs(data_yaml: Path, config: dict, split: str) -> tuple[Path, Path]:
    root = Path(config.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    configured = Path(config[split])
    image_dir = configured if configured.is_absolute() else (root / configured).resolve()
    if image_dir.is_dir():
        return image_dir, image_dir.parent / "labels"
    fallback = root / ("valid" if split == "val" else split) / "images"
    if fallback.is_dir():
        return fallback, fallback.parent / "labels"
    raise FileNotFoundError(f"Pasta de imagens não encontrada para {split}: {image_dir}")


def _ground_truth_bands(label_path: Path, width: int, height: int, names: list[str]) -> list[Band]:
    bands: list[Band] = []
    if not label_path.exists():
        return bands
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"Anotação YOLO inválida em {label_path}:{line_no}")
        class_id, cx, cy, bw, bh = int(fields[0]), *map(float, fields[1:])
        x1, x2 = (cx - bw / 2) * width, (cx + bw / 2) * width
        y1, y2 = (cy - bh / 2) * height, (cy + bh / 2) * height
        bands.append(Band(names[class_id], 1.0, x1, y1, x2, y2))
    return bands


def _predicted_bands(result, names: list[str]) -> list[Band]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.detach().cpu().tolist()
    classes = result.boxes.cls.detach().cpu().tolist()
    confidences = result.boxes.conf.detach().cpu().tolist()
    return [
        Band(names[int(class_id)], float(conf), float(x1), float(y1), float(x2), float(y2))
        for (x1, y1, x2, y2), class_id, conf in zip(boxes, classes, confidences)
    ]


def evaluate(
    data_yaml: Path,
    weights: Path,
    output: Path,
    *,
    confidence: float = 0.20,
    image_size: int = 640,
) -> dict:
    data_yaml = data_yaml.resolve()
    weights = weights.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = _load_names(config["names"])
    image_dir, label_dir = _split_dirs(data_yaml, config, "test")
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise FileNotFoundError(f"Nenhuma imagem no teste: {image_dir}")

    model = YOLO(str(weights))
    detection_metrics = model.val(
        data=str(data_yaml), split="test", imgsz=image_size, conf=confidence, workers=0, plots=True, verbose=False
    )
    per_image: list[dict] = []
    latencies: list[float] = []
    gt_decodable = covered = exact_sequence = exact_value = exact_tolerance = 0

    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        started = time.perf_counter()
        prediction = model.predict(source=str(image_path), conf=confidence, imgsz=image_size, verbose=False)[0]
        latencies.append((time.perf_counter() - started) * 1000)
        image_height, image_width = prediction.orig_shape
        gt_bands = _ground_truth_bands(label_path, image_width, image_height, names)
        pred_bands = _predicted_bands(prediction, names)
        gt = decode_bands(gt_bands, min_band_confidence=0.0, min_read_confidence=0.0)
        pred = decode_bands(pred_bands)
        gt_ok = gt.status == "read"
        pred_ok = pred.status == "read"
        gt_decodable += gt_ok
        covered += bool(gt_ok and pred_ok)
        seq_ok = bool(gt_ok and pred_ok and pred.bands == gt.bands)
        value_ok = bool(
            gt_ok
            and pred_ok
            and abs((pred.resistance_ohms or 0) - (gt.resistance_ohms or 0)) < 1e-9
            and pred.tolerance_percent == gt.tolerance_percent
        )
        tolerance_ok = bool(gt_ok and pred_ok and pred.tolerance_percent == gt.tolerance_percent)
        exact_sequence += seq_ok
        exact_value += value_ok
        exact_tolerance += tolerance_ok
        per_image.append(
            {
                "image": image_path.name,
                "ground_truth_bands": "-".join(gt.bands),
                "predicted_bands": "-".join(pred.bands),
                "ground_truth_value": gt.formatted_value or "",
                "predicted_value": pred.formatted_value or "",
                "ground_truth_status": gt.status,
                "prediction_status": pred.status,
                "prediction_confidence": round(pred.confidence, 4),
                "sequence_exact": int(seq_ok),
                "value_tolerance_exact": int(value_ok),
            }
        )

    total = len(images)
    summary = {
        "dataset_version": 2,
        "test_images": total,
        "gt_decodable_images": gt_decodable,
        "prediction_coverage_on_decodable_ground_truth": covered / max(1, gt_decodable),
        "exact_band_sequence_on_decodable_ground_truth": exact_sequence / max(1, gt_decodable),
        "exact_value_and_tolerance_on_decodable_ground_truth": exact_value / max(1, gt_decodable),
        "exact_value_and_tolerance_when_decoded": exact_value / max(1, covered),
        "exact_tolerance_on_decodable_ground_truth": exact_tolerance / max(1, gt_decodable),
        "strict_value_tolerance_accuracy_over_all_images": exact_value / total,
        "precision": float(detection_metrics.box.mp),
        "recall": float(detection_metrics.box.mr),
        "map50": float(detection_metrics.box.map50),
        "map50_95": float(detection_metrics.box.map),
        "confidence_threshold": confidence,
        "image_size": image_size,
        "median_latency_ms_per_image": statistics.median(latencies),
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_image[0].keys())
        writer.writeheader()
        writer.writerows(per_image)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_yaml", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation/bands_v2"))
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data_yaml, args.weights, args.output, confidence=args.conf, image_size=args.imgsz), indent=2))


if __name__ == "__main__":
    main()
