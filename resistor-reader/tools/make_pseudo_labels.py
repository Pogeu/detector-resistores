"""Adaptacao de dominio por poucos exemplos: gera mascaras de faixas a partir de imagens cujo
valor do resistor e CONHECIDO (ex.: fita com 15 resistores de 470 ohm).

A rede atual localiza e separa as faixas; as cores sao substituidas pela sequencia esperada
(``encode_value``), escolhendo a orientacao que melhor concorda com a predicao. Resistores cujo
numero de faixas extraidas difere do esperado sao descartados. Saida: recortes alinhados + mascaras +
manifest compativel com ``train_segmenter.py --extra``.

    python tools/make_pseudo_labels.py --images fotos/*.jpg --ohms 470 --tol 5 --bands 4 \
        --seg seg.pt --det det.pt --out work/data/adapt/tape

Com ``--labels rotulos.json`` (nome da imagem -> lista de valores em ohms, na ordem de leitura do
pipeline; ``null``/``-1`` = ignorar) cada resistor recebe o seu proprio valor esperado.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from resistor_reader.codes import COLORS, encode_value
from resistor_reader.detect import Detector
from resistor_reader.reader import ReaderCfg, ResistorReader
from resistor_reader.segment import BandSegmenter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--ohms", type=float, default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--bands", type=int, default=4)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=960)
    a = ap.parse_args()

    labels = {k: v for k, v in json.load(open(a.labels)).items() if not k.startswith("_")} if a.labels else None
    assert labels or a.ohms, "informe --ohms ou --labels"
    reader = ResistorReader(BandSegmenter(a.seg), ReaderCfg())
    det = Detector(a.det, conf=a.conf, imgsz=a.imgsz, tile=1024)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    files = []
    for p in a.images:
        files += sorted(glob.glob(p))
    items = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        rgb = cv2.imread(f)[..., ::-1].copy()
        kept = 0
        dets = det(rgb)
        if labels is not None:
            h = rgb.shape[0]
            dets = sorted(dets, key=lambda d: (round(d.box[1] / max(h / 12, 1)), d.box[0]))     # ordem do pipeline
            labv = labels.get(stem, [])
            if len(labv) != len(dets):
                print(f"{stem}: {len(dets)} deteccoes != {len(labv)} rotulos, ignorada")
                continue
        for k, d in enumerate(dets):
            ohms = a.ohms
            if labels is not None:
                ohms = labv[k]
                if ohms is None or ohms < 0:
                    continue
            exp = encode_value(ohms, a.bands, a.tol)
            assert exp, "valor nao codificavel"
            cls = [1 + COLORS.index(c) for c in exp]
            reader.last = None
            reader.read_box(rgb, d.box, d.conf)
            L = getattr(reader, "last", None)
            if not L or len(L["bands"]) != a.bands:
                continue
            bands = L["bands"]
            fw = sum(np.log(b.probs[COLORS.index(exp[i])] + 1e-4) for i, b in enumerate(bands))
            bw = sum(np.log(b.probs[COLORS.index(exp[::-1][i])] + 1e-4) for i, b in enumerate(bands))
            order = list(range(a.bands)) if fw >= bw else list(range(a.bands))[::-1]
            seq = [cls[i] for i in order]
            agree = sum(float(b.probs[c - 1]) >= 0.3 for b, c in zip(bands, seq))
            if agree < (a.bands + 1) // 2:        # a rede nao concorda com nada: provavel eixo/recorte errado
                continue
            P = L["probs"]
            lab = P.argmax(0)
            m = np.zeros(lab.shape, np.uint8)
            for b, c in zip(bands, seq):
                x0, x1 = int(np.floor(b.x0)), int(np.ceil(b.x1)) + 1
                sel = np.zeros(lab.shape, bool)
                sel[:, max(0, x0):x1] = True
                m[sel & (lab != 0)] = c
            name = f"{stem}_{k:02d}"
            cv2.imwrite(os.path.join(a.out, "images", name + ".png"), L["rot"][..., ::-1])
            cv2.imwrite(os.path.join(a.out, "masks", name + ".png"), m)
            items.append(dict(image=os.path.abspath(os.path.join(a.out, "images", name + ".png")),
                              mask=os.path.abspath(os.path.join(a.out, "masks", name + ".png")),
                              std_split="train", group_split="train", group=f"adapt:{stem}", nbands=a.bands,
                              ohms=ohms, tol=a.tol, source=stem))
            kept += 1
        print(f"{stem}: {len(dets)} deteccoes, {kept} aproveitadas")
    json.dump(dict(items=items), open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("total", len(items))


if __name__ == "__main__":
    main()
