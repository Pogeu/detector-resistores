"""Limite superior do decodificador: usa mascaras *reais* (sem rede) -> faixas -> valor.

Compara o decodificador rigido (cor mais provavel de cada faixa, sentido por heuristica) com o probabilistico
e suas ablacoes (sem prior geometrico, sem prior de series E).   python tools/oracle_decode.py [--out r.json]
"""
import argparse
import json

import cv2
import numpy as np

from resistor_reader.align import rotate_to_horizontal
from resistor_reader.bands import estimate_axis, extract_bands
from resistor_reader.codes import decode_bands
from resistor_reader.decode import DecodeCfg, decode


def rigid(bands):
    """Decodificacao rigida (estilo HiRes): so aceita 4 ou 5 faixas, cor = argmax, sentido por faixa de tolerancia."""
    if len(bands) not in (4, 5):
        return None
    cols = [b.color for b in bands]
    if cols[0] in ("gold", "silver") and cols[-1] not in ("gold", "silver"):
        cols = cols[::-1]
    return decode_bands(cols)


CFGS = {
    "probabilistico completo": DecodeCfg(),
    "sem prior geometrico": DecodeCfg(use_geom=False),
    "sem prior de series E": DecodeCfg(use_series=False),
    "sem geometria e sem series": DecodeCfg(use_geom=False, use_series=False),
}


def fold_weights(items, k=5):
    """Pesos do prior geometrico (5 faixas) ajustados SEM os grupos de cada dobra (validacao por grupo)."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    warnings.filterwarnings("ignore")
    rows = [r for r in json.load(open("/home/pedro/faculdade/work/data/geom_rows.json")) if r["nb"] == 5 and r["y"] == 1]
    rng = np.random.default_rng(0)

    def feat(g, w):
        sp = g.sum()
        return np.concatenate([g / sp, w / sp])

    def fit(R):
        X, y = [], []
        for r in R:
            g0, w0 = np.array(r["gaps"]), np.array(r["widths"])
            for _ in range(4):
                g = np.maximum(g0 * (1 + rng.normal(0, 0.08, g0.shape)), 1e-3)
                w = np.maximum(w0 * (1 + rng.normal(0, 0.08, w0.shape)), 1e-3)
                d = feat(g, w) - feat(g[::-1], w[::-1])
                X += [d, -d]; y += [1, 0]
        return LogisticRegression(C=30.0, fit_intercept=False, max_iter=3000).fit(np.array(X), np.array(y)).coef_[0]

    groups = sorted({i["group"] for i in items})
    gk = np.array_split(np.random.default_rng(1).permutation(groups), k)
    out = {}
    for fold in gk:
        fs = set(fold)
        w = fit([r for r in rows if r["group"] not in fs])
        for g in fs:
            out[g] = w
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="prior geometrico ajustado fora dos grupos avaliados")
    ap.add_argument("--manifest", default="/home/pedro/faculdade/work/data/seg/manifest.json")
    ap.add_argument("--out", default="/home/pedro/faculdade/work/results/oracle_ablation.json")
    a = ap.parse_args()
    man = json.load(open(a.manifest))["items"]
    items = [i for i in man if i["ohms"] is not None]
    import resistor_reader.decode as D
    fw = fold_weights(items) if a.cv else None
    hits = {k: 0 for k in ["rigido (argmax)", *CFGS]}
    hits_by_nb = {k: {4: [0, 0], 5: [0, 0]} for k in hits}
    n = 0
    for it in items:
        m = cv2.imread(it["mask"], cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[..., 0]
        P = np.zeros((13,) + m.shape, np.float32)
        for c in range(13):
            P[c] = (m == c)
        P = np.stack([cv2.GaussianBlur(p, (0, 0), 1.2) for p in P])
        P /= P.sum(0, keepdims=True) + 1e-9
        n += 1
        nb = it["nbands"]
        for k in hits_by_nb:
            hits_by_nb[k][nb][1] += 1 if nb in (4, 5) else 0
        ax = estimate_axis(P)
        if ax is None:
            continue
        ang, c, _ = ax
        H, W = m.shape
        d = int(np.hypot(H, W))
        M = cv2.getRotationMatrix2D(c, ang, 1.0)
        M[0, 2] += d / 2 - c[0]
        M[1, 2] += d / 2 - c[1]
        rot = np.stack([cv2.warpAffine(P[k], M, (d, d)) for k in range(13)])
        rot[0] += (rot.sum(0) < 1e-3)
        bands = extract_bands(rot)
        if fw is not None:
            D._GEOM_W = {5: fw[it["group"]]}
        gt = (it["ohms"], it["tol"])
        r = rigid(bands)
        outs = {"rigido (argmax)": r}
        for name, cfg in CFGS.items():
            res = decode(bands, cfg)
            outs[name] = (res.best.ohms, res.best.tol) if res.best else None
        for k, v in outs.items():
            if v is not None and abs(v[0] - gt[0]) < 1e-6 * max(gt[0], 1) and abs(v[1] - gt[1]) < 1e-6:
                hits[k] += 1
                if nb in (4, 5):
                    hits_by_nb[k][nb][0] += 1
    out = {k: dict(exact=hits[k] / n, n=n, by_bands={str(b): (v[0] / max(v[1], 1)) for b, v in hits_by_nb[k].items()}) for k in hits}
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out.items():
        print(f"{k:32s} exato={v['exact']:.3f}  4 faixas={v['by_bands']['4']:.3f}  5 faixas={v['by_bands']['5']:.3f}")


if __name__ == "__main__":
    main()
