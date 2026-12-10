"""Neural-network-free resistor localization and band-color baseline using OpenCV."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from band_value import Band, decode_bands
from evaluate_hires_values import ground_truth


def _rectify_candidate(image: np.ndarray, contour: np.ndarray) -> tuple[np.ndarray, float] | None:
    area = cv2.contourArea(contour)
    if area < image.shape[0] * image.shape[1] * 0.002:
        return None
    rect = cv2.minAreaRect(contour)
    rw, rh = rect[1]
    if min(rw, rh) < 8:
        return None
    ratio = max(rw, rh) / min(rw, rh)
    fill = area / max(rw * rh, 1e-6)
    if ratio < 2.6 or ratio > 18 or fill < 0.28:
        return None
    box = cv2.boxPoints(rect).astype(np.float32)
    center = box.mean(axis=0)
    angles = np.arctan2(box[:, 1] - center[1], box[:, 0] - center[0])
    points = box[np.argsort(angles)]
    start = int(np.argmin(points.sum(axis=1)))
    points = np.roll(points, -start, axis=0)
    top_left, top_right, bottom_right, bottom_left = points
    width = int(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    height = int(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))
    if width < 8 or height < 4:
        return None
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(points, target)
    crop = cv2.warpPerspective(image, transform, (width, height))
    if crop.shape[0] > crop.shape[1]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return crop, float(area * fill)


def locate_resistor(image: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 35, 110)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        result = _rectify_candidate(image, contour)
        if result is not None:
            candidates.append(result)
    return max(candidates, key=lambda item: item[1])[0] if candidates else None


def _pixel_color(h: int, s: int, v: int) -> str | None:
    if v < 52:
        return "black"
    if s < 48:
        if v > 218:
            return "white"
        if v > 125:
            return "silver"
        if v > 60:
            return "gray"
        return None
    if h <= 5 or h >= 174:
        return "red"
    if h <= 14:
        if v < 142:
            return "brown"
        return "orange"
    if h <= 20:
        if v < 154:
            return "brown"
        return "gold"
    if h <= 34:
        return "gold" if s < 150 or v < 195 else "yellow"
    if h <= 84:
        return "green"
    if h <= 126:
        return "blue"
    if h <= 163:
        return "violet"
    return "red"


def detect_bands(body: np.ndarray) -> list[Band]:
    height, width = body.shape[:2]
    if width < 24 or height < 8:
        return []
    y1, y2 = int(height * 0.17), max(int(height * 0.83), int(height * 0.17) + 1)
    x1, x2 = int(width * 0.09), max(int(width * 0.91), int(width * 0.09) + 1)
    roi = body[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    labels = np.empty(hsv.shape[:2], dtype=object)
    for y in range(hsv.shape[0]):
        for x in range(hsv.shape[1]):
            h, s, v = (int(n) for n in hsv[y, x])
            labels[y, x] = _pixel_color(h, s, v)
    per_column: list[str | None] = []
    confidence: list[float] = []
    for x in range(labels.shape[1]):
        color, count = Counter(labels[:, x].tolist()).most_common(1)[0]
        share = count / labels.shape[0]
        per_column.append(color if color is not None and share >= 0.30 else None)
        confidence.append(float(share))
    segments: list[tuple[int, int, str, float]] = []
    start = 0
    while start < len(per_column):
        color = per_column[start]
        end = start + 1
        while end < len(per_column) and per_column[end] == color:
            end += 1
        segment_width = end - start
        if color and 1 <= segment_width <= max(2, int(labels.shape[1] * 0.14)):
            support = float(np.mean(confidence[start:end]))
            # Avoid treating a broad neutral body as multiple adjacent color bands.
            if support >= 0.38:
                segments.append((start, end, str(color), min(0.95, max(0.25, support))))
        start = end
    if not segments:
        return []
    # Merge tiny gaps between adjacent fragments of one painted band.
    merged: list[tuple[int, int, str, float]] = []
    for segment in segments:
        if merged and segment[2] == merged[-1][2] and segment[0] - merged[-1][1] <= 2:
            old = merged[-1]
            merged[-1] = (old[0], segment[1], old[2], (old[3] + segment[3]) / 2)
        else:
            merged.append(segment)
    bands = []
    for left, right, color, support in merged:
        cx1, cx2 = x1 + left, x1 + right
        bands.append(Band(color, support, float(cx1), float(y1), float(cx2), float(y2)))
    return bands


def analyze_classic(image: np.ndarray) -> dict:
    body = locate_resistor(image)
    if body is None:
        return {"detected": False, "count": 0, "bands": [], "ohms": None, "tolerance": None, "status": "missed"}
    bands = detect_bands(body)
    decoded = decode_bands(bands, min_band_confidence=0.0)
    return {
        "detected": True,
        "count": 1,
        "bands": list(decoded.bands),
        "ohms": decoded.resistance_ohms,
        "tolerance": decoded.tolerance_percent,
        "status": decoded.status,
        "confidence": decoded.confidence,
    }


def _classify_hsv_image(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    labels = np.full(h.shape, -1, dtype=np.int16)
    # Neutral colors first: brightness separates black, gray, silver and white.
    neutral = s < 48
    labels[neutral & (v < 48)] = 0
    labels[neutral & (v >= 48) & (v < 130)] = 8
    labels[neutral & (v >= 130) & (v < 218)] = 11
    labels[neutral & (v >= 218)] = 9
    saturated = ~neutral
    labels[saturated & ((h <= 4) | (h >= 175))] = 2
    labels[saturated & (h >= 5) & (h <= 11) & (v < 150)] = 1
    labels[saturated & (h >= 5) & (h <= 13) & (v >= 150)] = 3
    labels[saturated & (h >= 12) & (h <= 20) & (v < 128)] = 12
    labels[saturated & (h >= 12) & (h <= 20) & (v >= 128) & (v < 175)] = 1
    labels[saturated & (h >= 12) & (h <= 20) & (v >= 175)] = 3
    labels[saturated & (h >= 21) & (h <= 35) & (s >= 145) & (v >= 165)] = 4
    labels[saturated & (h >= 21) & (h <= 38) & (labels < 0)] = 10
    labels[saturated & (h >= 36) & (h <= 84)] = 5
    labels[saturated & (h >= 85) & (h <= 125)] = 6
    labels[saturated & (h >= 126) & (h <= 164)] = 7
    labels[saturated & (h >= 165) & (h <= 174)] = 2
    return labels


def _classical_band_predictions(
    image: np.ndarray, minimum_area_fraction: float = 0.001
) -> list[tuple[int, float, float, float, float, float]]:
    class_map = _classify_hsv_image(image)
    height, width = class_map.shape
    predictions = []
    area_floor = max(16, int(height * width * minimum_area_fraction))
    for class_id in range(13):
        mask = (class_map == class_id).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for component in range(1, count):
            x, y, w, h, area = (int(n) for n in stats[component])
            if area < area_floor or area > height * width * 0.06:
                continue
            ratio = w / max(h, 1)
            if ratio < 0.08 or ratio > 12:
                continue
            component_mask = mask[y:y + h, x:x + w] > 0
            share = float(np.mean(class_map[y:y + h, x:x + w][component_mask] == class_id))
            if share < 0.55:
                continue
            score = min(0.99, share * min(1.0, 0.45 + area / max(area_floor * 4, 1)))
            predictions.append((class_id, score, x / width, y / height, (x + w) / width, (y + h) / height))
    return predictions


def _box_iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(area_left + area_right - intersection, 1e-9)


def _average_precision(recall: list[float], precision: list[float]) -> float:
    mrec = [0.0, *recall, 1.0]
    mpre = [0.0, *precision, 0.0]
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    points = [index for index in range(1, len(mrec)) if mrec[index] != mrec[index - 1]]
    return sum((mrec[index] - mrec[index - 1]) * mpre[index] for index in points)


def evaluate_classical_band_boxes(
    data_yaml: Path,
    output_csv: Path,
    split: str = "test",
    minimum_area_fraction: float = 0.001,
) -> dict:
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    image_dir = root / config[split]
    label_dir = image_dir.parent / "labels"
    names = config["names"]
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names)]
    image_results = []
    ground_truths: dict[tuple[str, int], list[tuple[float, float, float, float]]] = {}
    predictions: dict[tuple[str, int], list[tuple[float, tuple[float, float, float, float]]]] = {}
    gt_count = 0
    pred_count = 0
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        key_prefix = image_path.name
        label_path = label_dir / f"{image_path.stem}.txt"
        for class_id in range(len(names)):
            ground_truths[(key_prefix, class_id)] = []
            predictions[(key_prefix, class_id)] = []
        gt_image_count = 0
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) < 5:
                    continue
                class_id = int(float(fields[0]))
                cx, cy, bw, bh = map(float, fields[1:5])
                box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
                ground_truths[(key_prefix, class_id)].append(box)
                gt_count += 1
                gt_image_count += 1
        image_predictions = _classical_band_predictions(image, minimum_area_fraction)
        for class_id, score, x1, y1, x2, y2 in image_predictions:
            if class_id >= len(names):
                continue
            predictions[(key_prefix, class_id)].append((score, (x1, y1, x2, y2)))
            pred_count += 1
        image_results.append({"image": image_path.name, "gt_bands": gt_image_count, "predicted_bands": len(image_predictions)})
    aps = []
    per_class = {}
    tp_total = fp_total = fn_total = 0
    for class_id, class_name in enumerate(names):
        total_gt = sum(len(ground_truths[(image, class_id)]) for image in (r["image"] for r in image_results))
        if total_gt == 0:
            continue
        ranked = []
        tp_at_threshold = fp_at_threshold = 0
        for image in (r["image"] for r in image_results):
            gt_boxes = ground_truths[(image, class_id)]
            pred_boxes = sorted(predictions[(image, class_id)], key=lambda item: item[0], reverse=True)
            matched: set[int] = set()
            for score, box in pred_boxes:
                overlaps = [_box_iou(box, gt) for gt in gt_boxes]
                best = max(range(len(overlaps)), key=overlaps.__getitem__) if overlaps else -1
                is_tp = best >= 0 and overlaps[best] >= 0.5 and best not in matched
                ranked.append((score, is_tp))
                if is_tp:
                    matched.add(best)
                    tp_at_threshold += 1
                else:
                    fp_at_threshold += 1
        ranked.sort(key=lambda item: item[0], reverse=True)
        tp_curve, fp_curve = [], []
        running_tp = running_fp = 0
        for _, is_tp in ranked:
            running_tp += int(is_tp)
            running_fp += int(not is_tp)
            tp_curve.append(running_tp)
            fp_curve.append(running_fp)
        recall = [value / total_gt for value in tp_curve]
        precision = [tp / max(tp + fp, 1) for tp, fp in zip(tp_curve, fp_curve)]
        ap = _average_precision(recall, precision)
        aps.append(ap)
        per_class[class_name] = {"ground_truth": total_gt, "ap50": ap}
        tp_total += tp_at_threshold
        fp_total += fp_at_threshold
        fn_total += total_gt - tp_at_threshold
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "gt_bands", "predicted_bands"])
        writer.writeheader()
        writer.writerows(image_results)
    return {
        "method": "HSV color thresholds + morphology + connected components (no neural models)",
        "images": len(image_results),
        "ground_truth_bands": gt_count,
        "predicted_bands": pred_count,
        "precision_at_iou50": tp_total / max(tp_total + fp_total, 1),
        "recall_at_iou50": tp_total / max(tp_total + fn_total, 1),
        "f1_at_iou50": 2 * tp_total / max(2 * tp_total + fp_total + fn_total, 1),
        "map50": sum(aps) / len(aps) if aps else 0.0,
        "per_class": per_class,
        "csv": str(output_csv),
    }

def evaluate_hires(image_dir: Path, output_csv: Path) -> dict:
    rows = []
    for path in sorted(image_dir.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        truth = ground_truth(path)
        if truth is None:
            continue
        image = cv2.imread(str(path))
        prediction = analyze_classic(image) if image is not None else {"detected": False, "count": 0, "bands": [], "ohms": None, "tolerance": None, "status": "unreadable"}
        expected_value, expected_tolerance = truth
        predicted_value = prediction["ohms"]
        predicted_tolerance = prediction["tolerance"]
        rows.append({
            "image": path.name,
            "expected_ohms": expected_value,
            "predicted_ohms": predicted_value,
            "expected_tolerance_percent": expected_tolerance,
            "predicted_tolerance_percent": predicted_tolerance,
            "detected": prediction["detected"],
            "predicted_bands": "-".join(prediction["bands"]),
            "status": prediction["status"],
            "value_exact": predicted_value is not None and float(predicted_value) == expected_value,
            "tolerance_exact": expected_tolerance is not None and predicted_tolerance is not None and float(predicted_tolerance) == expected_tolerance,
        })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["image"])
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    detected = sum(row["detected"] for row in rows)
    tolerance_n = sum(row["expected_tolerance_percent"] is not None for row in rows)
    return {
        "method": "OpenCV contour geometry + HSV color segmentation + IEC decoder (no neural models)",
        "images": n,
        "detection_coverage": detected / n if n else 0.0,
        "exact_value_accuracy_all": sum(row["value_exact"] for row in rows) / n if n else 0.0,
        "exact_value_accuracy_detected": sum(row["value_exact"] for row in rows) / detected if detected else 0.0,
        "exact_tolerance_accuracy": sum(row["tolerance_exact"] for row in rows) / tolerance_n if tolerance_n else 0.0,
        "exact_end_to_end_value_and_tolerance": sum(row["value_exact"] and row["tolerance_exact"] for row in rows) / tolerance_n if tolerance_n else 0.0,
        "csv": str(output_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path)
    source.add_argument("--data-yaml", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--minimum-area-fraction", type=float, default=0.001)
    args = parser.parse_args()
    if args.data_yaml:
        result = evaluate_classical_band_boxes(
            args.data_yaml, args.output, split=args.split,
            minimum_area_fraction=args.minimum_area_fraction,
        )
    else:
        result = evaluate_hires(args.images, args.output)
    print(result)


if __name__ == "__main__":
    main()
