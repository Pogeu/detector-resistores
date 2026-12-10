"""Extrai amostras de cor de faixas a partir de caixas anotadas (datasets de deteccao de faixas).

Para cada caixa valida pega a regiao central e grava medianas em RGB/HSV/CIELAB + contexto.
Saida: npz com X (N,F), y (N,), src (N,), split (N,)  [y na ordem de codes.COLORS]
"""
import argparse
import glob
import os
from multiprocessing import Pool

import cv2
import numpy as np

from resistor_reader.codes import COLORS

ROOT = "/home/pedro/ps2_resistor_benchmark_20261208/data/prepared/bands/individual"
NAMES = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey", "white", "gold", "silver", "bronze"]
MAP = {n: (COLORS.index(n) if n in COLORS else COLORS.index("gold")) for n in NAMES}   # bronze -> gold


def feats(patch_bgr):
    p = patch_bgr.reshape(-1, 3)
    rgb = np.median(p[:, ::-1], 0)
    hsv = np.median(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3), 0)
    lab = np.median(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3), 0)
    l = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)[..., 0].ravel()
    return np.concatenate([rgb, hsv, lab, [l.std()]]).astype(np.float32)


def work(args):
    src, split, img_path = args
    lab_path = img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    if not os.path.exists(lab_path):
        return []
    im = cv2.imread(img_path)
    if im is None:
        return []
    H, W = im.shape[:2]
    out = []
    for ln in open(lab_path):
        t = ln.split()
        if len(t) < 5:
            continue
        c, cx, cy, w, h = int(t[0]), *map(float, t[1:5])
        if w * h > 0.12:
            continue
        asp = min(w * W, h * H) / max(w * W, h * H)
        if not (0.12 <= asp <= 0.95):
            continue
        bw, bh = w * W, h * H
        x1, x2 = int(cx * W - 0.25 * bw), int(cx * W + 0.25 * bw)
        y1, y2 = int(cy * H - 0.25 * bh), int(cy * H + 0.25 * bh)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        patch = im[max(0, y1):y2, max(0, x1):x2]
        if patch.size < 12:
            continue
        out.append((feats(patch), MAP[NAMES[c]], src, split))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/pedro/faculdade/work/data/color_patches.npz")
    a = ap.parse_args()
    jobs = []
    for src in sorted(os.listdir(ROOT)):
        if not (src.startswith("bands_") or src.startswith("resistor_and_bands")):
            continue
        for split in ("train", "valid", "test"):
            for f in glob.glob(f"{ROOT}/{src}/{split}/images/*"):
                jobs.append((src, split, f))
    print("imagens", len(jobs))
    with Pool(8) as p:
        res = p.map(work, jobs, chunksize=64)
    rows = [r for rr in res for r in rr]
    X = np.stack([r[0] for r in rows]); y = np.array([r[1] for r in rows])
    src = np.array([r[2] for r in rows]); sp = np.array([r[3] for r in rows])
    np.savez_compressed(a.out, X=X, y=y, src=src, split=sp)
    print("amostras", len(y), {s: int((src == s).sum()) for s in np.unique(src)})
    print("por classe", {COLORS[i]: int((y == i).sum()) for i in range(len(COLORS))})


if __name__ == "__main__":
    main()
