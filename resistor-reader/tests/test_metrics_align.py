import numpy as np

from resistor_reader.align import rotate_to_horizontal
from resistor_reader.metrics import coverage_at_precision, ece, risk_coverage


def test_ece_perfect_and_overconfident():
    assert ece([1.0, 1.0, 0.0 + 1e-9], [1, 1, 0]) < 0.05
    assert ece([0.95] * 100, [1] * 50 + [0] * 50) > 0.4


def test_risk_coverage_monotone_selection():
    conf = np.array([0.9, 0.8, 0.7, 0.2])
    ok = np.array([1, 1, 1, 0])
    cov, risk, aurc = risk_coverage(conf, ok)
    assert risk[2] == 0 and risk[3] > 0 and aurc >= 0
    c, thr = coverage_at_precision(conf, ok, 0.99)
    assert c == 0.75 and thr == 0.7


def test_axis_and_rotation():
    img = np.full((200, 300, 3), 255, np.uint8)
    img[95:105, 40:260] = 0                                      # barra horizontal
    out, M = rotate_to_horizontal(img, (150.0, 100.0), 0.0, (320, 160))
    assert out.shape[:2] == (160, 320) and M.shape == (2, 3)
