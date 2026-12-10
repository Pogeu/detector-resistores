"""Experimental fusion: HiRes pixel classes refine Roboflow band boxes.

This module is an evaluation helper, not a replacement for the official HiRes
pipeline. It does not modify or redistribute HiRes code or checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from band_value import Band, decode_bands
from evaluate_hires_values import ground_truth


HIRES_LABELS = [
    "background", "black", "blue", "brown", "gold", "green", "grey",
    "orange", "violet", "red", "silver", "white", "yellow",
]


def _color_name(name: str) -> str:
    name = name.casefold()
    return "gray" if name == "grey" else name


def _refine_color(mask: np.ndarray, box: tuple[int, int, int, int],
                  threshold: float) -> tuple[str | None, float]:
    x1, y1, x2, y2 = box
    h, w = mask.shape
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    patch = mask[y1:y2, x1:x2]
    if patch.size == 0:
        return None, 0.0
    pixels = patch[patch > 0]
    if not len(pixels):
        return None, 0.0
    counts = np.bincount(pixels.astype(np.int64), minlength=len(HIRES_LABELS))
    class_id = int(np.argmax(counts[1:]) + 1)
    purity = float(counts[class_id] / len(pixels))
    if purity < threshold:
        return None, purity
    return _color_name(HIRES_LABELS[class_id]), purity


def _decode_crop(crop: np.ndarray, band_model: YOLO, seg_model, transform,
                 device: torch.device, hires_infer, threshold: float,
                 temp_dir: Path) -> tuple[dict | None, dict | None]:
    pred = band_model.predict(crop[:, :, ::-1], verbose=False, conf=0.15, iou=0.5)[0]
    if pred.boxes is None or len(pred.boxes) == 0:
        return None, None

    tmp = temp_dir / "resistor_crop.png"
    cv2.imwrite(str(tmp), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    mask, _, _ = hires_infer(seg_model, str(tmp), transform, device, 512)

    raw_bands: list[Band] = []
    fused_bands: list[Band] = []
    names = band_model.names
    for box in pred.boxes:
        x1, y1, x2, y2 = [float(x) for x in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        color = _color_name(names[cls_id])
        band = Band(color, conf, x1, y1, x2, y2)
        raw_bands.append(band)
        refined, purity = _refine_color(mask, (int(x1), int(y1), int(x2), int(y2)), threshold)
        if refined is None:
            fused_bands.append(band)
        else:
            fused_bands.append(Band(refined, min(0.999, 0.5 * conf + 0.5 * purity),
                                    x1, y1, x2, y2))

    def serial(decoded):
        if decoded.resistance_ohms is None:
            return None
        return {"value": float(decoded.resistance_ohms),
                "tolerance": float(decoded.tolerance_percent)
                if decoded.tolerance_percent is not None else None,
                "bands": list(decoded.bands), "confidence": float(decoded.confidence)}

    base = serial(decode_bands(raw_bands, min_band_confidence=0.1,
                               min_read_confidence=0.0))
    fused = serial(decode_bands(fused_bands, min_band_confidence=0.1,
                                min_read_confidence=0.0))
    return base, fused


def run(image_dir: Path, det_weights: Path, band_weights: Path,
        seg_weights: Path, hires_root: Path, output_csv: Path,
        threshold: float = 0.60) -> dict:
    os.environ["PYTHONPATH"] = os.pathsep.join([
        str(hires_root / "segmentation"),
        str(hires_root / "band_extraction"),
    ]) + os.pathsep + os.environ.get("PYTHONPATH", "")
    import sys
    sys.path.insert(0, str(hires_root))
    sys.path.insert(0, str(hires_root / "segmentation"))
    sys.path.insert(0, str(hires_root / "band_extraction"))
    from infer import get_val_transform, load_model, run_inference
    from pipeline import _nms_boxes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(str(det_weights))
    band_model = YOLO(str(band_weights))
    seg_model = load_model(str(seg_weights), device)
    transform = get_val_transform()
    rows = []
    image_paths = sorted(p for p in image_dir.iterdir()
                         if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    with tempfile.TemporaryDirectory(prefix="hires_band_fusion_") as tmp:
        temp_dir = Path(tmp)
        for image_path in image_paths:
            truth = ground_truth(image_path)
            if truth is None:
                continue
            expected_value, expected_tolerance = truth
            bgr = cv2.imread(str(image_path))
            if bgr is None:
                continue
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = detector.predict(str(image_path), verbose=False, conf=0.01)[0]
            boxes = [b.xyxy[0].tolist() for b in result.boxes]
            confs = [float(b.conf[0]) for b in result.boxes]
            keep = _nms_boxes(boxes, confs, iou_thresh=0.5)
            predictions = []
            h, w = image.shape[:2]
            for idx in keep:
                x1, y1, x2, y2 = map(int, boxes[idx])
                bw, bh = x2 - x1, y2 - y1
                cx1, cy1 = max(0, x1-int(bw*0.1)), max(0, y1-int(bh*0.1))
                cx2, cy2 = min(w, x2+int(bw*0.1)), min(h, y2+int(bh*0.1))
                crop = image[cy1:cy2, cx1:cx2]
                if min(crop.shape[:2]) < 30:
                    continue
                base, fused = _decode_crop(crop, band_model, seg_model, transform,
                                           device, run_inference, threshold, temp_dir)
                predictions.append((base, fused, float(confs[idx])))
            best = max(predictions, key=lambda p: p[2]) if predictions else (None, None, 0.0)
            row = {"image": image_path.name, "expected_ohms": expected_value,
                   "expected_tolerance": expected_tolerance, "detections": len(predictions),
                   "band_detector_value": best[0]["value"] if best[0] else None,
                   "band_detector_tolerance": best[0]["tolerance"] if best[0] else None,
                   "fusion_value": best[1]["value"] if best[1] else None,
                   "fusion_tolerance": best[1]["tolerance"] if best[1] else None,
                   "bands_base": "-".join(best[0]["bands"]) if best[0] else "",
                   "bands_fusion": "-".join(best[1]["bands"]) if best[1] else ""}
            for prefix in ("band_detector", "fusion"):
                value = row[f"{prefix}_value"]
                tolerance = row[f"{prefix}_tolerance"]
                row[f"{prefix}_value_exact"] = value is not None and value == expected_value
                row[f"{prefix}_end_to_end_exact"] = (
                    row[f"{prefix}_value_exact"] and expected_tolerance is not None
                    and tolerance is not None and tolerance == expected_tolerance)
            rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["image"])
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    tolerance_n = sum(r["expected_tolerance"] is not None for r in rows)
    summary = {"images": n, "threshold": threshold,
               "band_detector_value_exact": sum(r["band_detector_value_exact"] for r in rows),
               "fusion_value_exact": sum(r["fusion_value_exact"] for r in rows),
               "band_detector_end_to_end_exact": sum(r["band_detector_end_to_end_exact"] for r in rows),
               "fusion_end_to_end_exact": sum(r["fusion_end_to_end_exact"] for r in rows),
               "tolerance_images": tolerance_n, "csv": str(output_csv)}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--det", type=Path, required=True)
    parser.add_argument("--bands", type=Path, required=True)
    parser.add_argument("--seg", type=Path, required=True)
    parser.add_argument("--hires-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.60)
    args = parser.parse_args()
    print(json.dumps(run(args.images, args.det, args.bands, args.seg,
                         args.hires_root, args.out, args.threshold), indent=2))
