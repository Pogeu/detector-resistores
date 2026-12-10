import numpy as np

from resistor_reader.pipeline import PipelineResult
from resistor_reader.reader import Reading
from resistor_reader.video import VideoReader


class FakePipe:
    """Devolve leituras roteirizadas: o resistor desliza 6 px por quadro."""

    def __init__(self, script):
        self.script, self.i = script, 0

    def run(self, img, path=None):
        top, p, alt, pa = self.script[self.i]
        r = Reading((100 + 6 * self.i, 50, 160 + 6 * self.i, 90), 0.9, top[0], top[1], 4, [], p, "revisar",
                    alternatives=[dict(ohms=alt[0], tol=alt[1], bands=4, prob=pa)])
        self.i += 1
        return PipelineResult(None, 400, 300, [r])


def test_temporal_fusion_beats_a_blurred_frame():
    good = ((470.0, 5.0), 0.60, (4700.0, 5.0), 0.30)
    blur = ((4700.0, 5.0), 0.45, (470.0, 5.0), 0.40)       # quadro desfocado: leitura errada no topo
    vr = VideoReader(FakePipe([good, good, good, blur, good, good]), min_hits=3)
    frame = np.zeros((300, 400, 3), np.uint8)
    for _ in range(6):
        vr.step(frame)
    s = vr.summary()
    assert len(s) == 1 and s[0]["frames"] == 6
    assert s[0]["ohms"] == 470.0 and s[0]["confidence"] > 0.6


def test_new_object_gets_new_track():
    class Two:
        def __init__(self): self.i = 0
        def run(self, img, path=None):
            self.i += 1
            rs = [Reading((10, 10, 60, 40), 0.9, 100.0, 5.0, 4, [], 0.9, "ok")]
            if self.i > 2:
                rs.append(Reading((300, 200, 350, 230), 0.9, 220.0, 5.0, 4, [], 0.9, "ok"))
            return PipelineResult(None, 400, 300, rs)
    vr = VideoReader(Two(), min_hits=1)
    for _ in range(4):
        vr.step(np.zeros((300, 400, 3), np.uint8))
    assert len(vr.summary()) == 2
