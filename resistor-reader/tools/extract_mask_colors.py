"""Amostras de cor de faixa a partir das MASCARAS de segmentacao (rotulos de pixel, sem contaminacao de corpo)."""
import json
import cv2
import numpy as np
from tools.extract_color_patches import feats

man = json.load(open("/home/pedro/faculdade/work/data/seg/manifest.json"))["items"]
X, y, g = [], [], []
for it in man:
    im = cv2.imread(it["image"]); m = cv2.imread(it["mask"], cv2.IMREAD_UNCHANGED)
    if im is None or m is None:
        continue
    if m.ndim == 3: m = m[..., 0]
    for c in range(1, 13):
        bw = (m == c).astype(np.uint8)
        if bw.sum() < 30: continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
        for k in range(1, n):
            if st[k, 4] < 30: continue
            comp = (lab == k).astype(np.uint8)
            er = cv2.erode(comp, np.ones((3, 3), np.uint8))
            sel = er if er.sum() > 12 else comp
            pix = im[sel > 0].reshape(-1, 1, 3)
            X.append(feats(pix)); y.append(c - 1); g.append(it["group"])
X = np.stack(X); y = np.array(y); g = np.array(g)
np.savez_compressed("/home/pedro/faculdade/work/data/mask_colors.npz", X=X, y=y, group=g)
print(len(y), np.bincount(y, minlength=12))
