"""Ajusta o modelo de direcao de leitura (5 faixas) a partir da geometria das faixas (mascaras reais).

Entrada: geom_rows.json (tools/collect_geometry.py). Para cada resistor onde so uma das duas
orientacoes decodifica o valor correto, aprende uma regressao logistica antissimetrica
s = w . (f(ordem) - f(inversa)), f = [espacamentos/vao, larguras/vao].  Ruido gaussiano nas posicoes
(jitter) imita o erro de segmentacao e evita sobreconfianca.
"""
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
rows = json.load(open("/home/pedro/faculdade/work/data/geom_rows.json"))
rng = np.random.default_rng(0)


def feat(g, w):
    span = g.sum()
    return np.concatenate([g / span, w / span])


def build(R, jitter, reps):
    X, y, grp = [], [], []
    for r in R:
        g0, w0 = np.array(r["gaps"]), np.array(r["widths"])
        for _ in range(reps):
            g = np.maximum(g0 * (1 + rng.normal(0, jitter, g0.shape)), 1e-3)
            w = np.maximum(w0 * (1 + rng.normal(0, jitter, w0.shape)), 1e-3)
            d = feat(g, w) - feat(g[::-1], w[::-1])
            X += [d, -d]; y += [1, 0]; grp += [r["group"]] * 2
    return np.array(X), np.array(y), np.array(grp)


out = {}
R = [r for r in rows if r["nb"] == 5 and r["y"] == 1]
print("5 faixas: n =", len(R))
best = None
for jit in (0.0, 0.08):
    for C in (0.3, 3.0, 30.0):
        accs, lls = [], []
        for tr, te in GroupKFold(5).split(R, groups=[r["group"] for r in R]):
            Xtr, ytr, _ = build([R[i] for i in tr], jit, 4 if jit else 1)
            Xte, yte, _ = build([R[i] for i in te], 0.05, 1)       # teste com ruido moderado
            m = LogisticRegression(C=C, fit_intercept=False, max_iter=3000).fit(Xtr, ytr)
            accs.append(m.score(Xte, yte)); lls.append(log_loss(yte, m.predict_proba(Xte)[:, 1]))
        print(f"jitter={jit} C={C}: acc={np.mean(accs):.4f} logloss={np.mean(lls):.4f}")
        if best is None or np.mean(lls) < best[0]:
            best = (np.mean(lls), jit, C, np.mean(accs))
print("melhor", best)
_, jit, C, acc = best
X, y, _ = build(R, jit, 4 if jit else 1)
m = LogisticRegression(C=C, fit_intercept=False, max_iter=3000).fit(X, y)
out["5"] = dict(w=m.coef_[0].tolist(), cv_acc=float(acc), jitter=jit, C=C, n=len(R))
json.dump(out, open("/home/pedro/faculdade/entrega/codigo/resistor-reader/src/resistor_reader/geom_model.json", "w"), indent=1)
print("salvo geom_model.json", np.round(m.coef_[0], 2).tolist())
