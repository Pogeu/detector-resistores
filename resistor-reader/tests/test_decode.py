import numpy as np

from resistor_reader.bands import Band
from resistor_reader.codes import COLORS, encode_value
from resistor_reader.decode import DecodeCfg, decode


def band(color, x, w=10.0, p=0.92):
    pr = np.full(12, (1 - p) / 11)
    pr[COLORS.index(color)] = p
    return Band(x - w / 2, x + w / 2, pr, mass=w * 30, height=30.0, repeat=1.0)


def make(cols, gaps=None, p=0.92):
    xs = [20.0]
    for g in (gaps or [28.0] * (len(cols) - 1)):
        xs.append(xs[-1] + g)
    return [band(c, x, p=p) for c, x in zip(cols, xs)]


def test_four_band_forward_and_reversed():
    cols = encode_value(4700, 4, 5)
    for seq in (cols, cols[::-1]):
        res = decode(make(seq), DecodeCfg())
        assert res.best is not None
        assert res.best.ohms == 4700 and res.best.tol == 5
        assert res.best.prob > 0.5


def test_five_band_direction_from_geometry():
    # 5 faixas simetricas (marrom ... marrom): so o espacamento desempata
    cols = ["brown", "green", "black", "red", "brown"]               # 15 kΩ ±1 %
    fwd = make(cols, gaps=[26, 26, 26, 38])
    rev = make(cols[::-1], gaps=[38, 26, 26, 26])
    for bands in (fwd, rev):
        res = decode(bands, DecodeCfg())
        assert res.best.ohms == 15000 and res.best.tol == 1


def test_uncertain_reading_has_low_confidence():
    cols = encode_value(220, 4, 5)
    bands = make(cols, p=0.45)
    res = decode(bands, DecodeCfg())
    assert res.best is not None and res.best.prob < 0.8


def test_series_prior_resolves_confusion():
    # vermelho/laranja ambiguo no 2o digito: 22 e E24, 23 nao
    b = make(["red", "red", "brown", "gold"])
    pr = np.full(12, 0.01); pr[COLORS.index("red")] = 0.5; pr[COLORS.index("orange")] = 0.45
    b[1] = Band(b[1].x0, b[1].x1, pr / pr.sum(), b[1].mass, b[1].height, 1.0)
    res = decode(b, DecodeCfg())
    assert res.best.ohms == 220


def test_no_bands():
    assert decode([], DecodeCfg()).best is None
