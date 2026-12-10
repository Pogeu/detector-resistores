"""Evaluate detector + color-band models on the held-out HiRes value images."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from ultralytics import YOLO

from resistor_pipeline import analyze_image


VALUE_PATTERN = re.compile(r"\d+B-(?P<value>[0-9]+[RKM](?:[0-9]+)?)", re.IGNORECASE)
TOLERANCE_PATTERN = re.compile(r"-T(?P<tolerance>\d+)(?:-|_|\.)", re.IGNORECASE)


def parse_value_token(token: str) -> float:
    token = token.upper()
    for marker, scale in (("R", 1.0), ("K", 1_000.0), ("M", 1_000_000.0)):
        if marker in token:
            left, right = token.split(marker, 1)
            return (float(left or 0) + float(f"0.{right}") if right else float(left)) * scale
    raise ValueError(f"Invalid resistor value token: {token}")


def ground_truth(path: Path) -> tuple[float, float | None] | None:
    value_match = VALUE_PATTERN.search(path.stem)
    if not value_match:
        return None
    tolerance_match = TOLERANCE_PATTERN.search(path.stem + "-")
    tolerance = float(tolerance_match.group("tolerance")) if tolerance_match else None
    return parse_value_token(value_match.group("value")), tolerance


def evaluate(image_dir: Path, detector_weights: Path, band_weights: Path,
             output_csv: Path, *, confidence: float = 0.15) -> dict:
    detector = YOLO(str(detector_weights))
    bands = YOLO(str(band_weights))
    rows: list[dict] = []
    for image_path in sorted(p for p in image_dir.iterdir()
                             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}):
        truth = ground_truth(image_path)
        if truth is None:
            continue
        expected_value, expected_tolerance = truth
        result, _ = analyze_image(
            image_path, detector_weights, band_weights,
            detector=detector, band_detector=bands,
            detection_confidence=confidence, band_confidence=confidence,
        )
        predictions = result["resistors"]
        prediction = max(predictions, key=lambda item: item["detection_confidence"]) if predictions else None
        predicted_value = prediction.get("resistance_ohms") if prediction else None
        predicted_tolerance = prediction.get("tolerance_percent") if prediction else None
        rows.append({
            "image": image_path.name,
            "expected_ohms": expected_value,
            "predicted_ohms": predicted_value,
            "expected_tolerance_percent": expected_tolerance,
            "predicted_tolerance_percent": predicted_tolerance,
            "detected_resistors": len(predictions),
            "predicted_bands": "-".join(prediction.get("bands", [])) if prediction else "",
            "status": prediction.get("status", "missed") if prediction else "missed",
            "confidence": prediction.get("read_confidence", 0.0) if prediction else 0.0,
            "value_exact": predicted_value is not None and float(predicted_value) == expected_value,
            "tolerance_exact": expected_tolerance is not None and predicted_tolerance is not None and float(predicted_tolerance) == expected_tolerance,
        })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["image"]
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    detected = sum(row["detected_resistors"] > 0 for row in rows)
    correct = sum(row["value_exact"] for row in rows)
    tolerance_n = sum(row["expected_tolerance_percent"] is not None for row in rows)
    tolerance_correct = sum(row["tolerance_exact"] for row in rows)
    return {
        "images": n,
        "detection_coverage": detected / n if n else 0.0,
        "exact_value_accuracy_all": correct / n if n else 0.0,
        "exact_value_accuracy_detected": correct / detected if detected else 0.0,
        "tolerance_images": tolerance_n,
        "exact_tolerance_accuracy": tolerance_correct / tolerance_n if tolerance_n else 0.0,
        "exact_end_to_end_value_and_tolerance": sum(
            row["value_exact"] and row["tolerance_exact"] for row in rows
        ) / tolerance_n if tolerance_n else 0.0,
        "predicted_instances": sum(row["detected_resistors"] for row in rows),
        "csv": str(output_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--bands", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(evaluate(args.images, args.detector, args.bands, args.output))


if __name__ == "__main__":
    main()
