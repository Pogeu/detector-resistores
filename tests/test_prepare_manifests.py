"""Regression checks for Barrettotte's resistance-to-band mapping."""

import json
from pathlib import Path

from tools import prepare_manifests


def test_barrettotte_decimal_values_keep_their_own_band_labels(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    for count, mapping in {
        4: {"1": ["black", "brown", "black", "gold"],
            "1.2": ["brown", "red", "gold", "gold"]},
        5: {"1": ["brown", "black", "black", "silver", "brown"],
            "1.5": ["brown", "green", "black", "silver", "brown"]},
    }.items():
        base = dataset / "extracted" / f"{count}-band"
        base.mkdir(parents=True)
        (base / f"{count}-band.json").write_text(json.dumps(mapping), encoding="utf8")
    for group in ("4B-1R-T5", "4B-1R2-T5", "5B-1R5-T1"):
        image = dataset / "extracted" / f"{group[0]}-band" / group / f"{group}-1.jpg"
        image.parent.mkdir(parents=True)
        image.touch()

    monkeypatch.setattr(prepare_manifests, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_manifests, "OUTPUT", tmp_path)
    monkeypatch.setattr(prepare_manifests, "full_image_bbox", lambda _: [0, 0, 1, 1])
    prepare_manifests.build_crop_value_manifest(dataset, "manifest.jsonl", use_barrettotte_bands=True)
    records = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    by_value = {(Path(row["path"]).parent.name, row["objects"][0]["ohms"]): row["objects"][0]["bands"] for row in records}
    assert by_value[("4B-1R-T5", 1)] == ["black", "brown", "black", "gold"]
    assert by_value[("4B-1R2-T5", 1.2)] == ["brown", "red", "gold", "gold"]
    assert by_value[("5B-1R5-T1", 1.5)] == ["brown", "green", "black", "silver", "brown"]
