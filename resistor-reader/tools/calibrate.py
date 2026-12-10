"""Calibracao da confianca (temperatura T) e escolha do limiar de status 'ok'.

Roda o leitor uma vez em cada recorte (sem detector: a imagem inteira e o recorte), guarda as faixas
extraidas e reavalia SO o decodificador para varios T. T e o limiar sao ajustados na particao de
validacao por grupo e reportados na particao de teste por grupo.

    python tools/calibrate.py --seg runs/seg_group/best.pt --out results/calibration.json
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np

from resistor_reader.codes import parse_label
from resistor_reader.decode import DecodeCfg, decode
from resistor_reader.metrics import coverage_at_precision, ece, reliability, risk_coverage
from resistor_reader.reader import ReaderCfg, ResistorReader
from resistor_reader.segment import BandSegmenter


def collect(reader, files, cache):
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    out = []
    for f in files:
        gt = parse_label(os.path.basename(f))
        img = cv2.imread(f)[..., ::-1].copy()
        reader.last = None
        reader.read_box(img, (0, 0, img.shape[1], img.shape[0]), 1.0)
        L = getattr(reader, "last", None)
        out.append((f, gt, L["bands"] if L else []))
    if cache:
        pickle.dump(out, open(cache, "wb"))
    return out


def evaluate(entries, T):
    cfg = DecodeCfg(temperature=T)
    conf, ok = [], []
    for _, gt, bands in entries:
        res = decode(bands, cfg) if bands else None
        b = res.best if res else None
        c = float(b.prob) if b else 0.0
        good = bool(b and gt and abs(b.ohms - gt[1]) <= 1e-6 * gt[1] and abs(b.tol - gt[2]) < 1e-6)
        conf.append(c); ok.append(good)
    return np.array(conf), np.array(ok)


def nll(conf, ok, eps=1e-4):
    p = np.clip(conf, eps, 1 - eps)
    return float(-np.mean(np.where(ok, np.log(p), np.log(1 - p))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--manifest", default="/home/pedro/faculdade/work/data/seg/manifest.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    man = json.load(open(a.manifest))["items"]
    val = sorted(i["image"] for i in man if i["group_split"] == "val" and i.get("ohms"))
    test = sorted(i["image"] for i in man if i["group_split"] == "test" and i.get("ohms"))
    reader = ResistorReader(BandSegmenter(a.seg), ReaderCfg())
    cv = a.cache + "_val.pkl" if a.cache else None
    ct = a.cache + "_test.pkl" if a.cache else None
    V, Tt = collect(reader, val, cv), collect(reader, test, ct)
    grid = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
    scan = {}
    for T in grid:
        c, o = evaluate(V, T)
        scan[T] = nll(c, o)
    Tbest = min(scan, key=scan.get)
    res = {"val_n": len(V), "test_n": len(Tt), "T_best": Tbest, "val_nll_by_T": scan}
    for tag, T in (("T=1", 1.0), (f"T={Tbest}", Tbest)):
        cv_, ov = evaluate(V, T)
        ct_, ot = evaluate(Tt, T)
        thr_cov, thr = coverage_at_precision(cv_, ov, 0.95)
        cov, risk, aurc = risk_coverage(ct_, ot)
        sel = ct_ >= max(thr, 1e-9)
        res[tag] = dict(val_acc=float(ov.mean()), test_acc=float(ot.mean()),
                        val_ece=ece(cv_, ov), test_ece=ece(ct_, ot), test_nll=nll(ct_, ot), test_aurc=aurc,
                        thr_p95_val=thr, test_cov_at_thr=float(sel.mean()),
                        test_prec_at_thr=float(ot[sel].mean()) if sel.any() else None,
                        reliability=reliability(ct_, ot), risk_coverage=[cov.tolist(), risk.tolist()])
        print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[tag].items() if k not in ("reliability", "risk_coverage")})
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
