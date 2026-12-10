import numpy as np

from resistor_reader.pipeline import PipelineResult, ResistorPipeline
from resistor_reader.reader import Reading, ReaderCfg


def _reading():
    return Reading((10.0, 20.0, 110.0, 60.0), 0.9, 470.0, 5.0, 4, ["yellow", "violet", "brown", "gold"], 0.9, "ok",
                   polygon=[[10.0, 20.0], [110.0, 20.0], [110.0, 60.0], [10.0, 60.0]],
                   band_boxes=[[[20.0, 20.0], [30.0, 20.0], [30.0, 60.0], [20.0, 60.0]]])


def test_upscale_maps_boxes_polygons_and_bands_back():
    res = PipelineResult("x.jpg", 100, 50, [_reading()])
    out = ResistorPipeline._upscale(res, 2.5, 250, 125, 0.0)
    r = out.readings[0]
    assert (out.width, out.height) == (250, 125)
    assert r.box == (25.0, 50.0, 275.0, 150.0)
    assert r.polygon[2] == [275.0, 150.0]
    assert r.band_boxes[0][1] == [75.0, 50.0]


def test_rescue_is_off_by_default_and_threshold_is_review_level():
    cfg = ReaderCfg()
    assert cfg.rescue is False
    assert cfg.rescue_below == cfg.review_thr
