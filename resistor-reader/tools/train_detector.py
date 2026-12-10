"""Treina o detector YOLO26 de resistores (classe unica) no dataset montado por prepare_det_dataset.py.

    python tools/train_detector.py --model yolo26s.pt --epochs 30 --imgsz 800 --name det_s
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/pedro/faculdade/work/data/det/data.yaml")
    ap.add_argument("--model", default="/home/pedro/faculdade/work/pretrained/yolo26s.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--project", default="/home/pedro/faculdade/work/runs")
    ap.add_argument("--name", default="det_s")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    m = YOLO(a.model)
    m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction, project=a.project,
            name=a.name, exist_ok=True, workers=a.workers, patience=12, cos_lr=True, close_mosaic=5,
            degrees=180.0, flipud=0.5, fliplr=0.5, mosaic=1.0, scale=0.7, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
            amp=True, cache=False, plots=True, seed=0, deterministic=False)


if __name__ == "__main__":
    main()
