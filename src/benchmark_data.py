"""Prepare leakage-aware YOLO datasets for the resistor benchmark."""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

SPLITS = ("train", "valid", "test")
SPLIT_PRIORITY = {"train": 0, "valid": 1, "test": 2}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DETECTOR_SOURCES = (
    "resistor_main_samu_v2",
    "resistor_ohm_classes",
    "resistor_generic_yc",
    "resistor_and_bands_jb_v6",
)
BAND_SOURCES = (
    "bands_jaymarks_v2",
    "bands_rit_v1",
    "bands_jb_yf2ns",
    "bands_my_training_v2",
    "bands_resistorproject_yz",
    "resistor_and_bands_jb_v6",
)
BAND_NAMES = (
    "black", "brown", "red", "orange", "yellow", "green", "blue",
    "violet", "gray", "white", "gold", "silver", "bronze",
)
JOINT_NAMES = ("resistor", *BAND_NAMES, "breadboard")
BAND_ALIASES = {"grey": "gray", "purple": "violet"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_names(data_yaml: Path) -> list[str]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        return [str(names[i]) for i in range(len(names))]
    return [str(x) for x in names]


def map_class(source_name: str, task: str) -> int | None:
    name = source_name.strip().lower()
    if task == "detector":
        return 0 if name == "resistor" or name in {"1 ohm", "10 ohm"} else None
    if task == "bands":
        name = BAND_ALIASES.get(name, name)
        return BAND_NAMES.index(name) if name in BAND_NAMES else None
    if task == "joint":
        if name == "resistor":
            return 0
        if name == "breadboard":
            return len(JOINT_NAMES) - 1
        name = BAND_ALIASES.get(name, name)
        return 1 + BAND_NAMES.index(name) if name in BAND_NAMES else None
    raise ValueError(f"Unknown task: {task}")


def labels_for(image: Path, label_dir: Path, names: list[str], task: str) -> list[tuple[int, float, float, float, float]]:
    label_file = label_dir / f"{image.stem}.txt"
    if not label_file.exists():
        return []
    rows = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            source_id = int(parts[0])
            target_id = map_class(names[source_id], task) if 0 <= source_id < len(names) else None
            if target_id is None:
                continue
            rows.append((target_id, *(float(x) for x in parts[1:5])))
        except (ValueError, IndexError):
            continue
    return rows


def _box_key(row: tuple[int, float, float, float, float]) -> tuple:
    return (row[0], *(round(value, 5) for value in row[1:]))


def _dedup_rows(rows: list[tuple[int, float, float, float, float]]) -> list[tuple[int, float, float, float, float]]:
    unique = {_box_key(row): row for row in rows}
    return [unique[key] for key in sorted(unique)]


def collect_source(source_dir: Path, task: str) -> tuple[list[dict], dict]:
    data_yaml = source_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing data.yaml: {data_yaml}")
    names = read_names(data_yaml)
    by_hash: dict[str, list[dict]] = defaultdict(list)
    raw_split_counts = {}
    for split in SPLITS:
        image_dir = source_dir / split / "images"
        label_dir = source_dir / split / "labels"
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if image_dir.exists() else []
        raw_split_counts[split] = {"images": len(images), "positive_images": 0, "objects": 0}
        for image in images:
            rows = labels_for(image, label_dir, names, task)
            raw_split_counts[split]["positive_images"] += bool(rows)
            raw_split_counts[split]["objects"] += len(rows)
            by_hash[sha256(image)].append({"image": image, "split": split, "rows": rows})

    records = []
    duplicate_groups = 0
    for digest, items in by_hash.items():
        if len(items) > 1:
            duplicate_groups += 1
        chosen_split = max((item["split"] for item in items), key=SPLIT_PRIORITY.__getitem__)
        rows = _dedup_rows([row for item in items for row in item["rows"]])
        records.append({
            "sha256": digest,
            "image": items[0]["image"],
            "split": chosen_split,
            "rows": rows,
            "source": source_dir.name,
            "duplicate_count": len(items) - 1,
        })
    return records, {
        "source": source_dir.name,
        "raw_splits": raw_split_counts,
        "unique_images": len(records),
        "duplicate_image_groups_removed": duplicate_groups,
    }


def write_yaml(directory: Path, names: tuple[str, ...]) -> None:
    cfg = {
        "path": directory.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": list(names),
    }
    (directory / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def write_records(directory: Path, records: list[dict], names: tuple[str, ...]) -> dict:
    if directory.exists():
        shutil.rmtree(directory)
    split_counts = {split: {"images": 0, "positive_images": 0, "objects": 0} for split in SPLITS}
    for split in SPLITS:
        (directory / split / "images").mkdir(parents=True, exist_ok=True)
        (directory / split / "labels").mkdir(parents=True, exist_ok=True)
    for record in records:
        split = record["split"]
        source = record["image"]
        stem = record["sha256"][:16]
        destination = directory / split / "images" / f"{stem}{source.suffix.lower()}"
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
        label_path = directory / split / "labels" / f"{stem}.txt"
        with label_path.open("w", encoding="utf-8", newline="\n") as stream:
            for class_id, x, y, width, height in record["rows"]:
                stream.write(f"{class_id} {x:.6f} {y:.6f} {width:.6f} {height:.6f}\n")
        split_counts[split]["images"] += 1
        split_counts[split]["positive_images"] += bool(record["rows"])
        split_counts[split]["objects"] += len(record["rows"])
    write_yaml(directory, names)
    return split_counts


def build_task(raw_root: Path, output_root: Path, task: str, source_hashes: set[str]) -> dict:
    if task == "detector":
        sources, names = DETECTOR_SOURCES, ("resistor",)
    elif task == "bands":
        sources, names = BAND_SOURCES, BAND_NAMES
    elif task == "joint":
        sources, names = ("resistor_and_bands_jb_v6",), JOINT_NAMES
    else:
        raise ValueError(f"Unknown task: {task}")

    source_records = {}
    source_summaries = []
    for source in sources:
        records, summary = collect_source(raw_root / source, task)
        source_records[source] = records
        summary["prepared_splits"] = write_records(
            output_root / task / "individual" / source, records, names
        )
        source_summaries.append(summary)

    merged_by_hash: dict[str, list[dict]] = defaultdict(list)
    for records in source_records.values():
        for record in records:
            merged_by_hash[record["sha256"]].append(record)
            source_hashes.add(record["sha256"])
    merged_records = []
    for digest, records in merged_by_hash.items():
        split = max((item["split"] for item in records), key=SPLIT_PRIORITY.__getitem__)
        rows = _dedup_rows([row for item in records for row in item["rows"]])
        merged_records.append({
            "sha256": digest,
            "image": records[0]["image"],
            "split": split,
            "rows": rows,
            "source": "+".join(sorted({item["source"] for item in records})),
        })

    merged_summary = write_records(output_root / task / "merged", merged_records, names)
    return {
        "task": task,
        "class_names": list(names),
        "individual": source_summaries,
        "merged": merged_summary,
        "merged_unique_images": len(merged_records),
        "merged_duplicate_groups_resolved": sum(len(v) > 1 for v in merged_by_hash.values()),
    }


def build_external_sample(electrocom_root: Path, output_dir: Path, exclude_hashes: set[str],
                          seed: int = 20261208, per_class: int = 50) -> dict:
    yaml_path = next(electrocom_root.rglob("data.yaml"))
    dataset_root = yaml_path.parent
    names = read_names(yaml_path)
    resistor_id = next(i for i, name in enumerate(names) if name.lower() == "resistor")
    candidates = {"positive": [], "negative": []}
    seen_hashes: set[str] = set()
    for split in SPLITS:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            digest = sha256(image)
            if digest in seen_hashes or digest in exclude_hashes:
                continue
            seen_hashes.add(digest)
            rows = labels_for(image, label_dir, names, "detector")
            if rows:
                candidates["positive"].append((image, split, rows))
            else:
                candidates["negative"].append((image, split, []))
    rng = random.Random(seed)
    selected = []
    for kind in ("positive", "negative"):
        pool = candidates[kind]
        count = min(per_class, len(pool))
        selected.extend((kind, *item) for item in rng.sample(pool, count))

    if output_dir.exists():
        shutil.rmtree(output_dir)
    for split in SPLITS:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, (kind, image, original_split, rows) in enumerate(selected):
        digest = sha256(image)
        stem = f"{index:03d}_{digest[:12]}"
        dest_image = output_dir / "test" / "images" / f"{stem}{image.suffix.lower()}"
        try:
            os.link(image, dest_image)
        except OSError:
            shutil.copy2(image, dest_image)
        with (output_dir / "test" / "labels" / f"{stem}.txt").open("w", encoding="utf-8") as stream:
            for class_id, x, y, width, height in rows:
                stream.write(f"{class_id} {x:.6f} {y:.6f} {width:.6f} {height:.6f}\n")
        manifest.append({
            "sample_id": stem,
            "image": image.name,
            "original_split": original_split,
            "stratum": kind,
            "resistor_count": len(rows),
            "sha256": digest,
        })
    write_yaml(output_dir, ("resistor",))
    with (output_dir / "sample_manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    return {
        "source_images": sum(len(v) for v in candidates.values()),
        "source_positive_images": len(candidates["positive"]),
        "sample_images": len(manifest),
        "sample_positive_images": sum(x["stratum"] == "positive" for x in manifest),
        "sample_negative_images": sum(x["stratum"] == "negative" for x in manifest),
        "sample_resistor_instances": sum(x["resistor_count"] for x in manifest),
        "seed": seed,
    }


def build_hires_external_detection(hires_root: Path, output_dir: Path,
                                   exclude_hashes: set[str]) -> dict:
    records = []
    excluded = 0
    for image in sorted((hires_root / "test" / "images").iterdir()):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        digest = sha256(image)
        if digest in exclude_hashes:
            excluded += 1
            continue
        source_label = hires_root / "test" / "labels" / f"{image.stem}.txt"
        rows = []
        if source_label.exists():
            for line in source_label.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) >= 5:
                    rows.append((0, *(float(x) for x in values[1:5])))
        records.append({
            "sha256": digest,
            "image": image,
            "split": "test",
            "rows": rows,
        })
    split_counts = write_records(output_dir, records, ("resistor",))
    return {
        "images": split_counts["test"]["images"],
        "positive_images": split_counts["test"]["positive_images"],
        "resistor_instances": split_counts["test"]["objects"],
        "excluded_exact_duplicates": excluded,
    }


def build_hires_external_values(hires_images: Path, output_dir: Path,
                                exclude_hashes: set[str]) -> dict:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    excluded = 0
    kept = []
    for image in sorted(hires_images.iterdir()):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        digest = sha256(image)
        if digest in exclude_hashes:
            excluded += 1
            continue
        dest = image_dir / image.name
        try:
            os.link(image, dest)
        except OSError:
            shutil.copy2(image, dest)
        kept.append(image.name)
    return {"images": len(kept), "excluded_exact_duplicates": excluded}


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    work_root = project_root.parent
    raw_root = work_root / "dataset_benchmarks" / "raw"
    output_root = work_root / "dataset_benchmarks" / "prepared"
    source_hashes: set[str] = set()
    results = {
        "detector": build_task(raw_root, output_root, "detector", source_hashes),
        "bands": build_task(raw_root, output_root, "bands", source_hashes),
        "joint": build_task(raw_root, output_root, "joint", source_hashes),
        "external_sample": build_external_sample(
            work_root / "dataset_benchmarks" / "external" / "ElectroCom61_v2",
            output_root / "external_electrocom61_100",
            source_hashes,
        ),
        "external_hires_detection": build_hires_external_detection(
            work_root / "research_hires" / "datasets" / "detection",
            output_root / "external_hires_detection",
            source_hashes,
        ),
        "external_hires_values": build_hires_external_values(
            work_root / "research_hires" / "datasets" / "test",
            output_root / "external_hires_values",
            source_hashes,
        ),
    }
    (work_root / "dataset_benchmarks" / "preparation_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "detector_sources": len(results["detector"]["individual"]),
        "band_sources": len(results["bands"]["individual"]),
        "joint": results["joint"]["merged"],
        "merged_detector": results["detector"]["merged"],
        "merged_bands": results["bands"]["merged"],
        "external": results["external_sample"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
