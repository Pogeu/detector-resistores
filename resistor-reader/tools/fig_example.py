"""Figura passo a passo: recorte -> 1a passada -> alinhamento -> 2a passada -> faixas -> valor.

    python tools/fig_example.py out.png --seg w.pt --image img.jpg [--box x1 y1 x2 y2] [--det d.pt]
"""
import argparse

import cv2
import numpy as np

from resistor_reader.align import crop_with_margin
from resistor_reader.codes import COLORS, format_ohms
from resistor_reader.detect import Detector
from resistor_reader.reader import ReaderCfg, ResistorReader
from resistor_reader.segment import BandSegmenter

PAL = {"black": (30, 30, 30), "blue": (30, 70, 230), "brown": (130, 70, 20), "gold": (225, 180, 30), "green": (30, 160, 60),
       "grey": (140, 140, 140), "orange": (250, 140, 20), "violet": (150, 40, 190), "red": (230, 30, 30),
       "silver": (200, 200, 205), "white": (250, 250, 250), "yellow": (250, 235, 40)}


def overlay(img, P, alpha=0.55):
    lab = P.argmax(0)
    out = img.astype(np.float32).copy()
    for c in range(1, 13):
        m = lab == c
        out[m] = (1 - alpha) * out[m] + alpha * np.array(PAL[COLORS[c - 1]], np.float32)
    return out.astype(np.uint8)


def fit(im, h=260):
    return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA)


def label(im, txt):
    out = im.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (6, 59, 112), -1)
    cv2.putText(out, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--seg", required=True); ap.add_argument("--image", required=True)
    ap.add_argument("--box", type=float, nargs=4); ap.add_argument("--det"); ap.add_argument("--pick", type=int, default=0)
    a = ap.parse_args()
    rgb = cv2.imread(a.image)[..., ::-1].copy()
    seg = BandSegmenter(a.seg)
    rd = ResistorReader(seg, ReaderCfg())
    if a.box:
        box = a.box
    elif a.det:
        ds = sorted(Detector(a.det, conf=0.2, imgsz=960)(rgb), key=lambda d: (d.box[1], d.box[0]))
        box = ds[a.pick].box
    else:
        box = (0, 0, rgb.shape[1], rgb.shape[0])
    r = rd.read_box(rgb, box, 1.0)
    L = rd.last
    crop, _ = crop_with_margin(rgb, box, ReaderCfg().margin)
    p1 = seg.predict(crop, tta=False)
    panels = [label(fit(crop), "1. recorte do detector"), label(fit(overlay(crop, p1)), "2. 1a passada (eixo)"),
              label(fit(L["rot"]), "3. alinhado na horizontal"), label(fit(overlay(L["rot"], L["probs"])), "4. 2a passada")]
    # faixas extraidas
    rot = L["rot"].copy()
    for b in L["bands"]:
        col = PAL[b.color]
        cv2.rectangle(rot, (int(b.x0), 2), (int(b.x1), rot.shape[0] - 3), col[::-1] if False else col, 2)
        cv2.putText(rot, b.color[:3], (int(b.x0), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(rot, b.color[:3], (int(b.x0), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    panels.append(label(fit(rot), "5. faixas extraidas"))
    txt = f"{format_ohms(r.ohms).replace(chr(937), ' ohm')} +-{r.tol:g}%  P={r.confidence:.2f} [{r.status}]" if r.ohms else "ilegivel"
    ph = np.full((260, 330, 3), 255, np.uint8)
    cv2.putText(ph, "6. decodificacao", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (6, 59, 112), 1, cv2.LINE_AA)
    cv2.putText(ph, txt, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 100, 0), 2, cv2.LINE_AA)
    cv2.putText(ph, "cores: " + "-".join(r.colors), (8, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    for k, al in enumerate(r.alternatives[:3]):
        cv2.putText(ph, f"alt {k + 1}: {format_ohms(al['ohms']).replace(chr(937), ' ohm')} +-{al['tol']:g}% ({al['prob']:.2f})", (8, 130 + 24 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 1, cv2.LINE_AA)
    panels.append(ph)
    H = max(p.shape[0] for p in panels)
    row = np.hstack([cv2.copyMakeBorder(p, 0, H - p.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels])
    cv2.imwrite(a.out, row[..., ::-1] if False else cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
    print(txt)


if __name__ == "__main__":
    main()
