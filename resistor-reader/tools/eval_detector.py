"""Avalia detectores de resistor (classe unica) em conjuntos de teste com caixas: mAP, P/R, contagem.

    python tools/eval_detector.py --weights nome=caminho.pt [...] --sets nome=dir_com_images_labels [...] --out r.json
"""
import argparse
import glob
import json
import os
import tempfile

import numpy as np
from ultralytics import YOLO


def count_gt(label_path, cls=None):
    if not os.path.exists(label_path):
        return 0
    n = 0
    for ln in open(label_path):
        t = ln.split()
        if t and (cls is None or int(t[0]) in cls):
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for ws in a.weights:
        wname, wpath = ws.split("=", 1)
        model = YOLO(wpath)
        out[wname] = {}
        for ss in a.sets:
            sname, sdir = ss.split("=", 1)
            imgs = sorted(glob.glob(os.path.join(sdir, "images", "*")))
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
                f.write(f"path: {sdir}\ntrain: images\nval: images\nnc: 1\nnames:\n- resistor\n")
                ypath = f.name
            m = model.val(data=ypath, imgsz=a.imgsz, batch=16, conf=0.001, iou=0.6, verbose=False, plots=False, workers=4)
            box = m.box
            # contagem exata por imagem (conf = a.conf)
            ex, ae, n = 0, 0.0, 0
            for i in range(0, len(imgs), 32):
                for r, p in zip(model.predict(imgs[i:i + 32], imgsz=a.imgsz, conf=a.conf, verbose=False), imgs[i:i + 32]):
                    pred = len(r.boxes)
                    gt = count_gt(os.path.join(sdir, "labels", os.path.splitext(os.path.basename(p))[0] + ".txt"))
                    ex += int(pred == gt); ae += abs(pred - gt); n += 1
            out[wname][sname] = dict(n_images=n, precision=float(box.mp), recall=float(box.mr), map50=float(box.map50),
                                     map50_95=float(box.map), count_exact=ex / n, count_mae=ae / n)
            print(wname, sname, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[wname][sname].items()}, flush=True)
            os.unlink(ypath)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
