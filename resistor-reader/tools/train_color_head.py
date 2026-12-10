"""Treina o classificador de cor de faixa (baseline classico) e compara espacos de cor.

Amostras: mediana de cor de cada faixa (componente conexo por classe) nas MASCARAS de segmentacao
(tools/extract_mask_colors.py). Validacao: GroupKFold(5) por grupo (valor+tolerancia) - o valor
da resistencia nunca aparece em treino e teste ao mesmo tempo.
"""
import argparse
import json

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from resistor_reader.codes import COLORS

SETS = {"RGB": [0, 1, 2], "HSV": [3, 4, 5], "CIELAB": [6, 7, 8], "RGB+HSV+CIELAB": list(range(9)),
        "RGB+HSV+CIELAB+std(L)": list(range(10))}


def fit(X, y):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=16, class_weight="balanced",
                                          random_state=0).fit(X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/pedro/faculdade/work/data/mask_colors.npz")
    ap.add_argument("--out", default="/home/pedro/faculdade/work/runs/color_classifier.joblib")
    ap.add_argument("--report", default="/home/pedro/faculdade/work/results/color_space_comparison.json")
    a = ap.parse_args()
    d = np.load(a.data, allow_pickle=True)
    X, y, g = d["X"], d["y"], d["group"].astype(str)
    rep = {"n_samples": int(len(y))}
    for name, cols in SETS.items():
        pr = np.zeros(len(y), int)
        for tr, te in GroupKFold(5).split(X, y, g):
            pr[te] = fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])
        rep[name] = dict(acc=round(float(accuracy_score(y, pr)), 4), macro_f1=round(float(f1_score(y, pr, average="macro")), 4))
        print(name, rep[name], flush=True)
    cols = SETS["RGB+HSV+CIELAB+std(L)"]
    joblib.dump(dict(model=fit(X[:, cols], y), cols=cols, classes=COLORS), a.out)
    json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
