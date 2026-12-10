"""Avalia a leitura de valor+tolerancia em imagens de um unico resistor (rotulo no nome do arquivo).

    python tools/eval_reading.py --images <dir> --seg w.pt --det w.pt --out results.csv [--passes 2] [--no-geom]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time

import cv2
import numpy as np

from resistor_reader.codes import parse_label
from resistor_reader.decode import DecodeCfg
from resistor_reader.detect import Detector
from resistor_reader.reader import ReaderCfg, ResistorReader
from resistor_reader.metrics import coverage_at_precision, ece, risk_coverage
from resistor_reader.segment import BandSegmenter


def build(args):
    if args.classical:
        from resistor_reader.classical import ClassicalReader
        return ClassicalReader(args.classical, DecodeCfg(use_geom=not args.no_geom, use_series=not args.no_series), ok_thr=args.ok_thr)
    seg = BandSegmenter(args.seg, size=args.size)
    dc = DecodeCfg(use_geom=not args.no_geom, use_series=not args.no_series, temperature=args.temp)
    cfg = ReaderCfg(passes=args.passes, tta2=not args.no_tta, decode=dc, ok_thr=args.ok_thr,
                    win_axis=args.win_axis, win_perp=args.win_perp, border=args.border, rescue=args.rescue, rescue_below=args.rescue_below)
    return ResistorReader(seg, cfg)


def close(a, b, rel=1e-6):
    return abs(a - b) <= rel * max(abs(b), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=None)
    ap.add_argument("--manifest", default=None, help="manifest de segmentacao (usa itens com rotulo e a particao --split)")
    ap.add_argument("--protocol", default="group", choices=["std", "group"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--seg", default=None)
    ap.add_argument("--classical", default=None, help="joblib do classificador de cor: usa o leitor classico (sem rede)")
    ap.add_argument("--det", default=None, help="pesos YOLO; sem isso usa a imagem inteira como caixa")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--no-geom", action="store_true")
    ap.add_argument("--no-series", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--ok-thr", type=float, default=0.8)
    ap.add_argument("--det-conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--win-axis", type=float, default=ReaderCfg.win_axis)
    ap.add_argument("--win-perp", type=float, default=ReaderCfg.win_perp)
    ap.add_argument("--rescue", action="store_true", help="2a passada sem ok -> tenta 1 passada e fica com a mais confiante")
    ap.add_argument("--rescue-below", type=float, default=ReaderCfg.rescue_below)
    ap.add_argument("--border", default=ReaderCfg.border, choices=["const", "replicate", "mean"])
    ap.add_argument("--fallback-full", action="store_true", help="sem deteccao: le a imagem inteira como um resistor")
    a = ap.parse_args()

    reader = build(a)
    det = Detector(a.det, conf=a.det_conf, imgsz=a.imgsz, tile=None) if a.det else None
    if a.manifest:
        man = json.load(open(a.manifest))["items"]
        key = "group_split" if a.protocol == "group" else "std_split"
        files = sorted(i["image"] for i in man if i[key] == a.split and i.get("ohms"))
    else:
        files = sorted(glob.glob(os.path.join(a.images, "*.jp*g")) + glob.glob(os.path.join(a.images, "*.png")))
    if a.limit:
        files = files[: a.limit]
    rows, t_tot = [], 0.0
    for f in files:
        name = os.path.basename(f)
        gt = parse_label(name)
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        t0 = time.time()
        if det:
            ds = det(img)
        else:
            ds = []
        boxes = [(d.box, d.conf) for d in ds] or ([((0, 0, img.shape[1], img.shape[0]), 0.0)] if (not det or a.fallback_full) else [])
        readings = [reader.read_box(img, b, c) for b, c in boxes]
        t_tot += time.time() - t0
        top = max(readings, key=lambda r: r.det_conf) if readings else None
        any_ok = any(r.ohms is not None and gt and close(r.ohms, gt[1]) and close(r.tol, gt[2]) for r in readings)
        rows.append(dict(
            file=name, gt_bands=gt[0] if gt else "", gt_ohms=gt[1] if gt else "", gt_tol=gt[2] if gt else "",
            n_det=len(readings),
            pred_ohms=top.ohms if top else "", pred_tol=top.tol if top else "", pred_bands=top.nbands if top else "",
            conf=round(top.confidence, 4) if top else 0, status=top.status if top else "sem_deteccao",
            top_value_ok=int(bool(top and top.ohms is not None and gt and close(top.ohms, gt[1]))),
            top_exact_ok=int(bool(top and top.ohms is not None and gt and close(top.ohms, gt[1]) and close(top.tol, gt[2]))),
            any_exact_ok=int(any_ok), colors="-".join(top.colors) if top else ""))
    n = len(rows)
    s = dict(n=n, top_exact=sum(r["top_exact_ok"] for r in rows) / n, top_value=sum(r["top_value_ok"] for r in rows) / n,
             any_exact=sum(r["any_exact_ok"] for r in rows) / n,
             no_det=sum(1 for r in rows if r["n_det"] == 0), sec_per_img=t_tot / n, args=vars(a))
    have = [r for r in rows if r["status"] != "sem_deteccao"]
    if have:
        cf = [r["conf"] for r in have]; ok = [r["top_exact_ok"] for r in have]
        s["ece"] = ece(cf, ok)
        s["aurc"] = risk_coverage(cf, ok)[2]
        s["coverage@95prec"], s["thr@95prec"] = coverage_at_precision(cf, ok, 0.95)
    sel = [r for r in rows if r["conf"] >= a.ok_thr and r["status"] != "sem_deteccao"]
    s["coverage@ok"] = len(sel) / n
    s["precision@ok"] = (sum(r["top_exact_ok"] for r in sel) / len(sel)) if sel else None
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(s, open(os.path.splitext(a.out)[0] + ".summary.json", "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "args"}))


if __name__ == "__main__":
    main()
