"""Gera cenas sinteticas com varios resistores de valor conhecido (benchmark RB-3).

Recortes do conjunto de segmentacao (so de grupos de TESTE, nunca vistos no treino do modelo `group`)
sao rotacionados, escalados e colados com borda suavizada sobre fundos variados. O rotulo de cada
resistor vem do nome do arquivo (valor/tolerancia/faixas) e a caixa de referencia, da mascara de faixas.
"""
import argparse
import json
import os

import cv2
import numpy as np

from resistor_reader.codes import parse_label

BGS = ("preto", "cinza", "papel", "madeira", "placa")


def background(kind, w, h, rng):
    n = rng.normal(0, 1, (h // 4 + 1, w // 4 + 1)).astype(np.float32)
    n = cv2.resize(cv2.GaussianBlur(n, (0, 0), 2), (w, h))
    fine = rng.normal(0, 1, (h, w)).astype(np.float32)
    base = {"preto": (26, 26, 28), "cinza": (120, 122, 125), "papel": (225, 222, 215),
            "madeira": (150, 105, 65), "placa": (30, 70, 45)}[kind]
    bg = np.array(base, np.float32)[None, None] + 14 * n[..., None] + 3 * fine[..., None]
    return np.clip(bg, 0, 255).astype(np.uint8)


def paste(canvas, patch, mask, cx, cy):
    ph, pw = patch.shape[:2]
    x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(canvas.shape[1], x0 + pw), min(canvas.shape[0], y0 + ph)
    if X1 <= X0 or Y1 <= Y0:
        return
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)[..., None]
    sub = canvas[Y0:Y1, X0:X1].astype(np.float32)
    pa = patch[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0].astype(np.float32)
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    canvas[Y0:Y1, X0:X1] = (aa * pa + (1 - aa) * sub).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/home/pedro/faculdade/work/data/seg/manifest.json")
    ap.add_argument("--out", default="/home/pedro/faculdade/work/data/composites")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--w", type=int, default=1600)
    ap.add_argument("--h", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    man = json.load(open(a.manifest))
    tg = set(man["test_groups"]) if isinstance(man["test_groups"], list) else None
    items = [i for i in man["items"] if i["group_split"] == "test" and i.get("ohms")]
    print("recortes de teste:", len(items))
    os.makedirs(a.out + "/images", exist_ok=True)
    gt = {}
    for s in range(a.n):
        kind = BGS[s % len(BGS)]
        canvas = background(kind, a.w, a.h, rng)
        n = int(rng.integers(4, 13))
        placed, res = [], []
        tries = 0
        while len(res) < n and tries < 400:
            tries += 1
            it = items[int(rng.integers(len(items)))]
            im = cv2.imread(it["image"]); m = cv2.imread(it["mask"], 0)
            if im is None:
                continue
            ys, xs = np.nonzero(m > 0)
            if len(xs) < 50:
                continue
            L = float(np.ptp(xs)) + 1                      # comprimento das faixas (px)
            target = rng.uniform(60, 105)                  # comprimento das faixas na cena (px)
            sc = target / max(L, 20.0)
            ang = float(rng.uniform(0, 360))
            h0, w0 = m.shape
            M = cv2.getRotationMatrix2D((w0 / 2, h0 / 2), ang, sc)
            ow, oh = int(np.ceil((w0 * abs(M[0, 0]) + h0 * abs(M[0, 1])))), int(np.ceil(w0 * abs(M[1, 0]) + h0 * abs(M[1, 1])))
            M[0, 2] += ow / 2 - w0 / 2; M[1, 2] += oh / 2 - h0 / 2
            patch = cv2.warpAffine(im, M, (ow, oh), flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            alpha = cv2.warpAffine(np.ones((h0, w0), np.uint8), M, (ow, oh))
            alpha = cv2.erode(alpha, np.ones((5, 5), np.uint8))
            bm = cv2.warpAffine((m > 0).astype(np.uint8), M, (ow, oh), flags=cv2.INTER_NEAREST)
            by, bx = np.nonzero(bm)
            if len(bx) < 30:
                continue
            # posicao sem sobreposicao (circulos pelo tamanho do recorte util)
            r = 0.46 * float(np.hypot(ow, oh)) + 6
            for _ in range(20):
                cx, cy = rng.uniform(r, a.w - r), rng.uniform(r, a.h - r)
                if all((cx - px) ** 2 + (cy - py) ** 2 > (r + pr) ** 2 for px, py, pr in placed):
                    break
            else:
                continue
            placed.append((cx, cy, r))
            paste(canvas, patch, alpha, cx, cy)
            ox, oy = cx - ow / 2, cy - oh / 2
            x1, x2 = ox + bx.min(), ox + bx.max()
            y1, y2 = oy + by.min(), oy + by.max()
            ex = 0.45 * max(x2 - x1, y2 - y1) / 2
            res.append(dict(ohms=it["ohms"], tol=it["tol"], nbands=it["nbands"], group=it["group"],
                            box=[float(x1 - ex), float(y1 - ex), float(x2 + ex), float(y2 + ex)],
                            center=[float((x1 + x2) / 2), float((y1 + y2) / 2)], length=float(max(x2 - x1, y2 - y1))))
        name = f"comp_{s:03d}_{kind}.jpg"
        cv2.imwrite(os.path.join(a.out, "images", name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
        gt[name] = res
    json.dump(gt, open(os.path.join(a.out, "gt.json"), "w"), indent=1)
    print("cenas", len(gt), "resistores", sum(len(v) for v in gt.values()))


if __name__ == "__main__":
    main()
