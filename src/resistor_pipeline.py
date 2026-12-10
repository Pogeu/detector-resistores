"""Detect resistors in full images, read their bands, and abstain when uncertain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from band_value import Band, decode_bands


def analyze_image(
    image_path: Path,
    detector_weights: Path,
    band_weights: Path,
    *,
    detector=None,
    band_detector=None,
    detection_confidence: float = 0.25,
    band_confidence: float = 0.20,
    image_size: int = 640,
    minimum_resistor_length: int = 48,
) -> tuple[dict, object]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Imagem não pode ser aberta: {image_path}")
    detector = detector or YOLO(str(detector_weights))
    band_detector = band_detector or YOLO(str(band_weights))
    detections = detector.predict(
        source=image, conf=detection_confidence, imgsz=image_size, verbose=False
    )[0]
    height, width = image.shape[:2]
    items: list[dict] = []

    if detections.boxes is not None:
        boxes = detections.boxes.xyxy.detach().cpu().tolist()
        scores = detections.boxes.conf.detach().cpu().tolist()
        for index, (box, score) in enumerate(zip(boxes, scores), start=1):
            x1, y1, x2, y2 = (int(round(value)) for value in box)
            box_width, box_height = x2 - x1, y2 - y1
            margin_x = max(4, int(box_width * 0.12))
            margin_y = max(4, int(box_height * 0.28))
            crop_x1, crop_y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
            crop_x2, crop_y2 = min(width, x2 + margin_x), min(height, y2 + margin_y)
            crop = image[crop_y1:crop_y2, crop_x1:crop_x2]

            if max(box_width, box_height) < minimum_resistor_length:
                items.append(
                    {
                        "id": f"R{index}",
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "detection_confidence": float(score),
                        "bands": [],
                        "resistance_ohms": None,
                        "tolerance_percent": None,
                        "read_confidence": 0.0,
                        "status": "abstain",
                        "reason": "resistor crop is too small for band reading",
                    }
                )
                continue

            band_result = band_detector.predict(
                source=crop, conf=band_confidence, imgsz=image_size, verbose=False
            )[0]
            band_names = band_detector.names
            bands: list[Band] = []
            if band_result.boxes is not None:
                band_boxes = band_result.boxes.xyxy.detach().cpu().tolist()
                band_classes = band_result.boxes.cls.detach().cpu().tolist()
                band_scores = band_result.boxes.conf.detach().cpu().tolist()
                for band_box, class_id, band_score in zip(band_boxes, band_classes, band_scores):
                    bx1, by1, bx2, by2 = band_box
                    bands.append(
                        Band(
                            str(band_names[int(class_id)]).casefold(),
                            float(band_score),
                            float(bx1),
                            float(by1),
                            float(bx2),
                            float(by2),
                        )
                    )
            decoded = decode_bands(bands)
            items.append(
                {
                    "id": f"R{index}",
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "detection_confidence": float(score),
                    "bands": list(decoded.bands),
                    "resistance_ohms": decoded.resistance_ohms,
                    "tolerance_percent": decoded.tolerance_percent,
                    "read_confidence": decoded.confidence,
                    "status": decoded.status,
                    "reason": decoded.reason,
                    "orientation": decoded.orientation,
                }
            )

    return {"image": image_path.name, "count": len(items), "resistors": items}, image


def render_result(image, result: dict):
    for item in result["resistors"]:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        if item["status"] == "read":
            value = item["resistance_ohms"]
            tolerance = item["tolerance_percent"]
            title = f"{item['id']}: {value:g} ohm +/- {tolerance:g}% ({item['read_confidence']:.2f})"
            color = (40, 180, 40)
        else:
            title = f"{item['id']}: leitura incerta"
            color = (0, 165, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        baseline = max(18, y1 - 8)
        cv2.putText(image, title, (x1, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)
    return image


def process_path(input_path: Path, detector_weights: Path, band_weights: Path, output: Path, **kwargs) -> list[dict]:
    if not input_path.exists():
        raise FileNotFoundError(f"Entrada não encontrada: {input_path}")
    output.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(detector_weights))
    band_detector = YOLO(str(band_weights))
    image_paths = [input_path] if input_path.is_file() else sorted(
        path for path in input_path.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    all_results: list[dict] = []
    for image_path in image_paths:
        result, image = analyze_image(
            image_path, detector_weights, band_weights, detector=detector, band_detector=band_detector, **kwargs
        )
        all_results.append(result)
        cv2.imwrite(str(output / f"{image_path.stem}_annotated.jpg"), render_result(image, result))
    (output / "results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--detector", type=Path, default=Path("models/samu_v2_yolo26n.pt"))
    parser.add_argument("--bands", type=Path, default=Path("models/resistor_bands_v2_yolo26n.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--band-conf", type=float, default=0.20)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    process_path(
        args.input,
        args.detector,
        args.bands,
        args.output,
        detection_confidence=args.det_conf,
        band_confidence=args.band_conf,
        image_size=args.imgsz,
    )


if __name__ == "__main__":
    main()
