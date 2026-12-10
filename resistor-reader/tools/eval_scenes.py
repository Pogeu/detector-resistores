"""Avalia o pipeline completo em cenas com varios resistores.

  composites : cenas sinteticas (gt.json com centro/valor)  -> contagem, deteccao, leitura
  uniform    : fotos em que todos os resistores tem o mesmo valor conhecido (--ohms/--tol)

    python tools/eval_scenes.py composites --dir work/data/composites --seg w.pt --det d.pt --out r.json
    python tools/eval_scenes.py uniform --images 'fotos/*.jpg' --ohms 470 --tol 5 --counts 15,15,14,15 ...
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from resistor_reader.metrics import ece
from resistor_reader.pipeline import ResistorPipeline
from resistor_reader.reader import ReaderCfg


def close(a, b):
    return a is not None and abs(a - b) <= 1e-6 * max(abs(b), 1e-9)


def eval_composites(pipe, d):
    gt = json.load(open(os.path.join(d, "gt.json")))
    tp = fp = fn = 0
    n_cnt_ok = n_scenes = 0
    read_ok = read_tot = 0
    conf_all, corr_all = [], []
    ok_n = ok_c = 0
    t0 = time.time()
    per = []
    for name, g in gt.items():
        im = cv2.imread(os.path.join(d, "images", name))[..., ::-1].copy()
        res = pipe.run(im, name)
        P = np.array([[0.5 * (r.box[0] + r.box[2]), 0.5 * (r.box[1] + r.box[3])] for r in res.readings]).reshape(-1, 2)
        G = np.array([x["center"] for x in g]).reshape(-1, 2)
        L = np.array([x["length"] for x in g])
        pairs = []
        if len(P) and len(G):
            C = np.linalg.norm(P[:, None] - G[None], axis=2)
            ri, ci = linear_sum_assignment(C)
            pairs = [(i, j) for i, j in zip(ri, ci) if C[i, j] <= 0.9 * L[j]]
        tp += len(pairs); fp += len(P) - len(pairs); fn += len(G) - len(pairs)
        n_scenes += 1
        n_cnt_ok += int(len(P) == len(G))
        for i, j in pairs:
            r, x = res.readings[i], g[j]
            ok = close(r.ohms, x["ohms"]) and r.tol is not None and abs(r.tol - x["tol"]) < 1e-6
            read_tot += 1; read_ok += int(ok)
            conf_all.append(r.confidence); corr_all.append(ok)
            if r.status == "ok":
                ok_n += 1; ok_c += int(ok)
        per.append(dict(scene=name, n_gt=len(G), n_pred=len(P), matched=len(pairs)))
    return dict(scenes=n_scenes, gt_resistors=tp + fn, count_exact_scenes=n_cnt_ok / n_scenes,
                det_precision=tp / max(tp + fp, 1), det_recall=tp / max(tp + fn, 1),
                read_exact_of_matched=read_ok / max(read_tot, 1),
                read_exact_of_all_gt=read_ok / max(tp + fn, 1),
                coverage_ok=ok_n / max(read_tot, 1), precision_ok=ok_c / max(ok_n, 1),
                ece=ece(conf_all, corr_all), sec_per_scene=(time.time() - t0) / n_scenes, per_scene=per)


def eval_uniform(pipe, files, ohms, tol, counts):
    rows = []
    for k, f in enumerate(files):
        im = cv2.imread(f)[..., ::-1].copy()
        res = pipe.run(im, f)
        n = res.count
        ok = [close(r.ohms, ohms) and r.tol is not None and abs(r.tol - tol) < 1e-6 for r in res.readings]
        okst = [o for o, r in zip(ok, res.readings) if r.status == "ok"]
        rows.append(dict(image=os.path.basename(f), n_pred=n, n_true=counts[k] if counts else None,
                         read_ok=int(sum(ok)), n_status_ok=len(okst), n_status_ok_correct=int(sum(okst)),
                         n_review=sum(r.status == "revisar" for r in res.readings),
                         n_illegible=sum(r.status == "ilegivel" for r in res.readings)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("composites", "uniform"):
        s = sub.add_parser(m)
        s.add_argument("--seg", required=True); s.add_argument("--det", required=True)
        s.add_argument("--out", required=True); s.add_argument("--conf", type=float, default=0.20)
        s.add_argument("--imgsz", type=int, default=960); s.add_argument("--tile", type=int, default=1024)
        s.add_argument("--passes", type=int, default=2); s.add_argument("--rescue", action="store_true")
    c = sub.choices["composites"]; c.add_argument("--dir", default="/home/pedro/faculdade/work/data/composites")
    u = sub.choices["uniform"]
    u.add_argument("--images", required=True); u.add_argument("--ohms", type=float, required=True)
    u.add_argument("--tol", type=float, default=5.0); u.add_argument("--counts", default="")
    a = ap.parse_args()
    pipe = ResistorPipeline(a.seg, a.det, det_conf=a.conf, imgsz=a.imgsz, tile=a.tile,
                            reader_cfg=ReaderCfg(passes=a.passes, rescue=a.rescue))
    if a.mode == "composites":
        out = eval_composites(pipe, a.dir)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if k != "per_scene"})
    else:
        files = sorted(glob.glob(a.images))
        counts = [int(x) for x in a.counts.split(",")] if a.counts else None
        out = dict(rows=eval_uniform(pipe, files, a.ohms, a.tol, counts))
        for r in out["rows"]:
            print(r)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
