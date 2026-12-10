"""Monta o manifesto do dataset de segmentacao de faixas e define os protocolos de divisao.

Fonte: ``datasets/segmentation`` do repositorio HiRes (800 recortes, 12 cores + fundo).

Protocolos
----------
* ``std``   : divisao oficial (train/val) do HiRes -> comparavel com os pesos publicados,
              avaliado no conjunto de teste oficial (106 imagens, ``datasets/test``).
* ``group`` : *group-held-out*. Cada imagem pertence a um grupo (n_faixas, valor, tolerancia);
              grupos inteiros ficam fora do treino. Mede a generalizacao para combinacoes de cores
              nunca vistas, evitando que o modelo apenas memorize os ~89 resistores fisicos.

Uso:  python tools/prepare_seg_dataset.py --hires <repo HiRes> --out work/data/seg
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from collections import defaultdict

from resistor_reader.codes import parse_label


def group_of(name: str) -> str:
    lab = parse_label(name)
    if lab:
        return f"{lab[0]}B-{lab[1]:g}-T{lab[2]:g}"
    m = re.match(r"(?:Fail_|Success_)?(\d+[KRM]?\d*)_(\d+-?\d*W)", name)
    if m:
        return f"cist:{m.group(1)}_{m.group(2)}"
    return "misc:" + re.sub(r"[^A-Za-z]", "", name)[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hires", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test_frac", type=float, default=0.25)
    ap.add_argument("--val_frac", type=float, default=0.12)
    a = ap.parse_args()

    items = []
    for split in ("train", "val"):
        for img in sorted(glob.glob(f"{a.hires}/datasets/segmentation/{split}/images/*")):
            stem = os.path.splitext(os.path.basename(img))[0]
            mask = f"{a.hires}/datasets/segmentation/{split}/masks/{stem}.png"
            if not os.path.exists(mask):
                continue
            name = os.path.basename(img)
            lab = parse_label(name)
            items.append(dict(image=img, mask=mask, std_split=split, group=group_of(name),
                              nbands=lab[0] if lab else None,
                              ohms=lab[1] if lab else None, tol=lab[2] if lab else None))

    # --- split group-held-out (apenas grupos com rotulo HiRes; o resto vai sempre ao treino) ---
    groups = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    labelled = sorted(g for g in groups if not g.startswith(("cist:", "misc:")))
    rng = random.Random(a.seed)
    # estratifica por n de faixas
    by_nb = defaultdict(list)
    for g in labelled:
        by_nb[g[0]].append(g)
    test_g, val_g = set(), set()
    for nb, gs in by_nb.items():
        rng.shuffle(gs)
        nt, nv = round(len(gs) * a.test_frac), round(len(gs) * a.val_frac)
        test_g |= set(gs[:nt])
        val_g |= set(gs[nt:nt + nv])
    for it in items:
        g = it["group"]
        it["group_split"] = "test" if g in test_g else "val" if g in val_g else "train"

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(dict(items=items, test_groups=sorted(test_g), val_groups=sorted(val_g)), f, indent=1)
    from collections import Counter
    print("std   :", Counter(i["std_split"] for i in items))
    print("group :", Counter(i["group_split"] for i in items))
    print("grupos:", len(groups), "test:", len(test_g), "val:", len(val_g))


if __name__ == "__main__":
    main()
