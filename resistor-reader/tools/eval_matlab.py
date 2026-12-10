"""Avalia a saida do CLI (json por imagem) no conjunto MATLAB com rotulos manuais.

    python tools/eval_matlab.py --results work/results/rb5 --labels work/data/matlab_gt/labels.json --out resumo.json
"""
import argparse
import json
import os

import numpy as np

from resistor_reader.metrics import ece


def close(a, b):
    return a is not None and abs(a - b) <= 1e-6 * max(abs(b), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lab = {k: v for k, v in json.load(open(a.labels)).items() if not k.startswith("_")}
    n_img = n_cnt_ok = 0
    gt_res = det_total = fp = 0
    top1 = top3 = scored = 0
    ok_n = ok_c = 0
    conf, corr = [], []
    rows = []
    for stem, vals in lab.items():
        d = json.load(open(os.path.join(a.results, stem + ".json")))
        rs = d["resistors"]
        n_img += 1
        n_true = sum(v is not None for v in vals)
        n_cnt_ok += int(len(rs) == n_true)
        gt_res += n_true
        det_total += len(rs)
        if len(rs) != len(vals):
            print("aviso: numero de deteccoes difere do rotulo em", stem, len(rs), len(vals))
            continue
        for r, v in zip(rs, vals):
            if v is None:
                fp += 1
                continue
            if v == -1:
                continue
            scored += 1
            c1 = close(r["ohms"], v) and r["tolerance_pct"] == 5.0
            c3 = c1 or any(close(x["ohms"], v) and x["tol"] == 5.0 for x in r["alternatives"][:2])
            top1 += int(c1); top3 += int(c3)
            conf.append(r["confidence"]); corr.append(c1)
            if r["status"] == "ok":
                ok_n += 1; ok_c += int(c1)
            rows.append(dict(image=stem, gt=v, pred=r["ohms"], conf=r["confidence"], status=r["status"], ok=int(c1)))
    out = dict(images=n_img, count_exact_images=n_cnt_ok, gt_resistors=gt_res, detections=det_total, false_positives=fp,
               scored=scored, top1_exact=top1, top3_exact=top3, status_ok=ok_n, status_ok_correct=ok_c,
               ece=float(ece(conf, corr)))
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(dict(summary=out, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
