import math

import pytest

from resistor_reader.codes import (COLORS, decode_bands, e_series, encode_value, format_ohms, magnitude_prior,
                                   parse_label, series_prior)


@pytest.mark.parametrize("cols,expected", [
    (["yellow", "violet", "brown", "gold"], (470.0, 5.0)),
    (["brown", "black", "red", "gold"], (1000.0, 5.0)),
    (["red", "red", "orange", "silver"], (22000.0, 10.0)),
    (["brown", "black", "black", "brown", "brown"], (1000.0, 1.0)),
    (["yellow", "violet", "black", "red", "brown"], (47000.0, 1.0)),
    (["orange", "orange", "black", "gold", "gold"], (33.0, 5.0)),
])
def test_decode_known(cols, expected):
    v, t = decode_bands(cols)
    assert math.isclose(v, expected[0], rel_tol=1e-9) and t == expected[1]


def test_decode_invalid():
    assert decode_bands(["gold", "red", "red", "gold"]) is None     # ouro nao e digito
    assert decode_bands(["red", "red"]) is None


@pytest.mark.parametrize("ohms,nb,tol", [(470, 4, 5), (4700, 4, 5), (1000, 5, 1), (0.47, 4, 5), (68000, 4, 10), (1e6, 5, 1)])
def test_encode_roundtrip(ohms, nb, tol):
    cols = encode_value(ohms, nb, tol)
    assert cols is not None and len(cols) == nb
    v, t = decode_bands(cols)
    assert math.isclose(v, ohms, rel_tol=1e-9) and t == tol


def test_format():
    assert format_ohms(470) == "470 Ω"
    assert format_ohms(4700) == "4,7 kΩ"
    assert format_ohms(2.2e6) == "2,2 MΩ"


def test_parse_label():
    assert parse_label("4B-5K6-T5-10_jpg.rf.x.jpg") == (4, 5600.0, 5.0)
    assert parse_label("5B-100R-T1-2_jpg.rf.y.jpg") == (5, 100.0, 1.0)
    assert parse_label("foto_qualquer.jpg") is None


def test_series_sizes():
    assert len(e_series(24)) == 24 and len(e_series(96)) == 96 and len(e_series(192)) == 192
    assert 47 in {round(v * 10) for v in e_series(24)}


def test_priors_ordering():
    assert series_prior(47, 2, 4, 5.0) > series_prior(46, 2, 4, 5.0)
    assert magnitude_prior(1000) > magnitude_prior(5e8)
    assert set(COLORS) >= {"black", "brown", "gold", "silver"}
