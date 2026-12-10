"""RB-5 com adaptacao em 4 dobras por imagem: cada imagem e lida por um modelo que nao viu seus pseudo-rotulos.

    python tools/eval_matlab_folds.py --folds folds.json --runs work/runs --prefix matlab_fold --images <pasta> \
        --det det.pt --out work/results/rb5_cv
"""
import argparse
import glob
import json
import os

import cv2

from resistor_reader.pipeline import ResistorPipeline, write_outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prefix", default="matlab_fold")
    ap.add_argument("--images", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    folds = json.load(open(a.folds))
    os.makedirs(a.out, exist_ok=True)
    for k, held in enumerate(folds):
        w = os.path.join(a.runs, f"{a.prefix}{k}", "best.pt")
        pipe = ResistorPipeline(w, a.det, device=a.device)
        for stem in held:
            f = glob.glob(os.path.join(a.images, stem + ".*"))[0]
            rgb = cv2.imread(f)[..., ::-1].copy()
            res = pipe.run(rgb, f)
            write_outputs(res, a.out, rgb, annotate_img=True)
            print(k, stem, res.count, flush=True)


if __name__ == "__main__":
    main()
