"""Coleta (a partir de mascaras reais) a geometria das faixas na ordem correta/errada de leitura."""
import json, sys, cv2, numpy as np
from resistor_reader.bands import estimate_axis, extract_bands
from resistor_reader.codes import decode_bands, parse_label
man = json.load(open('/home/pedro/faculdade/work/data/seg/manifest.json'))['items']
rows = []
for it in man:
    if it['ohms'] is None: continue
    m = cv2.imread(it['mask'], cv2.IMREAD_UNCHANGED)
    if m.ndim == 3: m = m[..., 0]
    P = np.zeros((13,) + m.shape, np.float32)
    for c in range(13): P[c] = (m == c)
    P = np.stack([cv2.GaussianBlur(p, (0, 0), 1.2) for p in P]); P /= P.sum(0, keepdims=True) + 1e-9
    ax = estimate_axis(P)
    if ax is None: continue
    ang, c, _ = ax; H, W = m.shape; d = int(np.hypot(H, W))
    M = cv2.getRotationMatrix2D(c, ang, 1.0); M[0,2] += d/2-c[0]; M[1,2] += d/2-c[1]
    rot = np.stack([cv2.warpAffine(P[k], M, (d, d)) for k in range(13)]); rot[0] += (rot.sum(0) < 1e-3)
    bands = extract_bands(rot)
    nb = it['nbands']
    if len(bands) != nb: continue
    cols = [b.color for b in bands]
    gt = (it['ohms'], it['tol'])
    okf = decode_bands(cols) == gt if decode_bands(cols) else False
    okr = decode_bands(cols[::-1]) == gt if decode_bands(cols[::-1]) else False
    if okf == okr: continue            # ambiguo ou nenhum
    seq = bands if okf else bands[::-1]    # ordem correta de leitura
    for rev, s in ((0, seq), (1, seq[::-1])):
        xc = np.array([b.xc for b in s]); w = np.array([b.width for b in s])
        rows.append(dict(img=it['image'].split('/')[-1], group=it['group'], nb=nb, y=1-rev,
                         gaps=np.diff(xc).tolist(), widths=w.tolist(), hmean=float(np.mean([b.height for b in s]))))
json.dump(rows, open('/home/pedro/faculdade/work/data/geom_rows.json','w'))
import collections
print('rows', len(rows), collections.Counter((r['nb']) for r in rows))
for nb in (4,5):
    R = [r for r in rows if r['nb']==nb and r['y']==1]
    rho = np.array([np.log((r['gaps'][-1])/np.mean(r['gaps'][:-1])) for r in R])
    wr = np.array([np.log(r['widths'][-1]/np.mean(r['widths'][:-1])) for r in R])
    wf = np.array([np.log(r['widths'][0]/np.mean(r['widths'][1:])) for r in R])
    gf = np.array([np.log(r['gaps'][0]/np.mean(r['gaps'][1:])) for r in R])
    print(nb, 'n', len(R), 'log rho_last mean/std', rho.mean().round(3), rho.std().round(3), '| P(rho>0)', (rho>0).mean().round(3),
          '| width last mean', wr.mean().round(3), 'first', wf.mean().round(3), '| gap first', gf.mean().round(3))
