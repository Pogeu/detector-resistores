"""Create a one-class resistor dataset from the SAMU Roboflow YOLO export."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml


DATASET_URL = "https://universe.roboflow.com/samu-drioq/electronic-components-d6uul/dataset/2"
DATASET_VERSION = 2


def load_names(value: object) -> dict[int, str]:
    if isinstance(value, list):
        return {i: str(name) for i, name in enumerate(value)}
    if isinstance(value, dict):
        return {int(i): str(name) for i, name in value.items()}
    raise ValueError("'names' do data.yaml deve ser uma lista ou um dicionário")


def find_split(source_root: Path, config: dict, split: str) -> tuple[Path, Path]:
    """Resolve image/label dirs for a Roboflow YOLO split."""
    key = "val" if split == "valid" and "val" in config else split
    image_entry = config.get(key)
    if not image_entry and split == "valid":
        image_entry = config.get("valid")
    if not image_entry:
        raise ValueError(f"Split '{split}' não encontrado em data.yaml")
    image_dir = Path(image_entry)
    if not image_dir.is_absolute():
        candidate = (source_root / image_dir).resolve()
        if not candidate.is_dir():
            candidate = (source_root / Path(*image_dir.parts[1:])).resolve() if image_dir.parts[:1] == ("..",) else candidate
        image_dir = candidate
    label_dir = image_dir.parent / "labels"
    if not label_dir.exists():
        label_dir = image_dir.parent.parent / "labels" / image_dir.parent.name
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Pastas não encontradas para split '{split}': {image_dir}, {label_dir}")
    return image_dir, label_dir


def prepare_dataset(source_root: Path, output_root: Path) -> dict:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    yaml_path = source_root / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Não encontrei {yaml_path}; use a raiz do export YOLO26")

    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = load_names(config.get("names"))
    resistor_ids = {idx for idx, name in names.items() if name.strip().casefold() == "resistor"}
    if not resistor_ids:
        raise ValueError(f"Classe Resistor não encontrada. Classes: {names}")

    output_root.mkdir(parents=True, exist_ok=True)

    report = {
        "source": DATASET_URL,
        "version": DATASET_VERSION,
        "source_classes": names,
        "retained_class": "Resistor",
        "splits": {},
    }
    for split in ("train", "valid", "test"):
        if split not in config and not (split == "valid" and "val" in config):
            continue
        image_dir, label_dir = find_split(source_root, config, split)
        out_images = output_root / split / "images"
        out_labels = output_root / split / "labels"
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)
        image_count = instance_count = positive_image_count = 0

        for image_path in sorted(p for p in image_dir.iterdir() if p.is_file()):
            label_path = label_dir / f"{image_path.stem}.txt"
            retained: list[str] = []
            if label_path.exists():
                for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                    fields = line.split()
                    if not fields:
                        continue
                    try:
                        class_id = int(fields[0])
                    except ValueError as exc:
                        raise ValueError(f"Classe inválida em {label_path}:{line_no}") from exc
                    if class_id in resistor_ids:
                        if len(fields) != 5:
                            raise ValueError(f"Anotação YOLO inválida em {label_path}:{line_no}")
                        retained.append("0 " + " ".join(fields[1:]))

            shutil.copy2(image_path, out_images / image_path.name)
            (out_labels / f"{image_path.stem}.txt").write_text("\n".join(retained), encoding="utf-8")
            image_count += 1
            instance_count += len(retained)
            positive_image_count += bool(retained)

        report["splits"][split] = {
            "images": image_count,
            "images_with_resistor": positive_image_count,
            "resistor_instances": instance_count,
        }

    out_yaml = {
        "path": str(output_root),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["resistor"],
    }
    (output_root / "data.yaml").write_text(yaml.safe_dump(out_yaml, sort_keys=False), encoding="utf-8")
    (output_root / "dataset_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Raiz do ZIP extraído, com data.yaml")
    parser.add_argument("output", type=Path, help="Pasta para o conjunto filtrado")
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.source, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
