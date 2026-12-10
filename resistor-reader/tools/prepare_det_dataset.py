"""Monta o dataset do detector (classe unica 'resistor') por links simbolicos.

Fontes (todas rotuladas com caixas):
  * merged  : uniao do ps2 (Samu v2, generic_yc, ohm_classes, jb_v6) - 17,4 mil imagens de treino
  * hires   : conjunto de deteccao do HiRes (macro de resistor unico) - treino/validacao
Os conjuntos de teste (merged/test, hires/test) NAO entram no treino.
"""
import argparse
import os
import random

PS2 = "/home/pedro/ps2_resistor_benchmark_20261208/data/prepared/detector/merged"
HIRES = "/home/pedro/detector-resistores/data/sources/github-hires/datasets/detection"


def link(src_dir, tag, split_out, out, files):
    for f in files:
        stem, ext = os.path.splitext(f)
        lab = os.path.join(src_dir, "labels", stem + ".txt")
        if not os.path.exists(lab):
            continue
        for kind, ext_, srcp in (("images", ext, os.path.join(src_dir, "images", f)), ("labels", ".txt", lab)):
            dst = os.path.join(out, kind, split_out, f"{tag}_{stem}{ext_}")
            if not os.path.lexists(dst):
                os.symlink(srcp, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/pedro/faculdade/work/data/det")
    ap.add_argument("--val-cap", type=int, default=700)
    a = ap.parse_args()
    rnd = random.Random(0)
    for k in ("images", "labels"):
        for sp in ("train", "val"):
            os.makedirs(os.path.join(a.out, k, sp), exist_ok=True)
    n = {}
    for tag, root, tr, va in (("m", PS2, "train", "valid"), ("h", HIRES, "train", "valid")):
        ftr = sorted(os.listdir(os.path.join(root, tr, "images")))
        fva = sorted(os.listdir(os.path.join(root, va, "images")))
        rnd.shuffle(fva)
        fva = fva[: a.val_cap // 2]
        link(os.path.join(root, tr), tag, "train", a.out, ftr)
        link(os.path.join(root, va), tag, "val", a.out, fva)
        n[tag] = (len(ftr), len(fva))
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {a.out}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n- resistor\n")
    print(n, "train total", len(os.listdir(os.path.join(a.out, "images", "train"))))


if __name__ == "__main__":
    main()
