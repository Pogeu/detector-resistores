"""Train and evaluate one YOLO26n model per dataset plus merged models."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from evaluate_band_detector import evaluate as evaluate_bands
from evaluate_detector import evaluate as evaluate_detector
from train_band_detector import train as train_band_detector
from train_detector import train as train_detector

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


def _train_detector_suite(project_root: Path, data_root: Path, run_root: Path, epochs: int, batch: int) -> dict:
    prepared = data_root / "prepared" / "detector"
    external = data_root / "prepared" / "external_electrocom61_100" / "data.yaml"
    hires_yaml = data_root / "prepared" / "external_hires_detection" / "data.yaml"
    models = [*DETECTOR_SOURCES, "merged"]
    results = {}
    for name in models:
        subdir = Path("individual") / name if name != "merged" else Path("merged")
        data_yaml = prepared / subdir / "data.yaml"
        run_name = f"detector_{name}_yolo26n"
        model_output = run_root / "detector" / name
        expected_best = model_output / run_name / "weights" / "best.pt"
        if expected_best.is_file():
            weights = expected_best
            print(f"REUSE detector/{name}", flush=True)
        else:
            print(f"TRAIN detector/{name}", flush=True)
            weights = train_detector(
                data_yaml,
                model_output,
                epochs=epochs,
                batch=batch,
                workers=4,
                run_name=run_name,
            )
        item = {"weights": str(weights), "internal": None, "external_electrocom61": None, "external_hires": None}
        try:
            item["internal"] = evaluate_detector(
                data_yaml, weights, model_output / "evaluation_internal"
            )
            item["external_electrocom61"] = evaluate_detector(
                external, weights, model_output / "evaluation_external_electrocom61"
            )
            if hires_yaml.is_file():
                item["external_hires"] = evaluate_detector(
                    hires_yaml, weights, model_output / "evaluation_external_hires"
                )
            item["status"] = "complete"
        except Exception as exc:
            item["status"] = f"evaluation_failed:{type(exc).__name__}"
        results[name] = item
        print(json.dumps({"model": name, "status": item["status"]}, ensure_ascii=False), flush=True)
    return results


def _train_joint_suite(data_root: Path, run_root: Path, epochs: int, batch: int) -> dict:
    prepared = data_root / "prepared" / "joint" / "merged" / "data.yaml"
    run_name = "joint_jb_v6_yolo26n"
    model_output = run_root / "joint" / "jb_v6"
    expected_best = model_output / run_name / "weights" / "best.pt"
    if expected_best.is_file():
        weights = expected_best
        print("REUSE joint/jb_v6", flush=True)
    else:
        print("TRAIN joint/jb_v6", flush=True)
        weights = train_detector(
            prepared,
            model_output,
            epochs=epochs,
            batch=batch,
            workers=4,
            run_name=run_name,
        )
    item = {"weights": str(weights), "internal": None}
    try:
        item["internal"] = evaluate_detector(
            prepared, weights, model_output / "evaluation_internal"
        )
        item["status"] = "complete"
    except Exception as exc:
        item["status"] = f"evaluation_failed:{type(exc).__name__}"
    print(json.dumps({"model": "joint_jb_v6", "status": item["status"]}, ensure_ascii=False), flush=True)
    return item

def _train_band_suite(data_root: Path, run_root: Path, epochs: int, batch: int) -> dict:
    prepared = data_root / "prepared" / "bands"
    models = [*BAND_SOURCES, "merged"]
    results = {}
    for name in models:
        subdir = Path("individual") / name if name != "merged" else Path("merged")
        data_yaml = prepared / subdir / "data.yaml"
        run_name = f"bands_{name}_yolo26n"
        model_output = run_root / "bands" / name
        expected_best = model_output / run_name / "weights" / "best.pt"
        if expected_best.is_file():
            weights = expected_best
            print(f"REUSE bands/{name}", flush=True)
        else:
            print(f"TRAIN bands/{name}", flush=True)
            weights = train_band_detector(
                data_yaml,
                model_output,
                epochs=epochs,
                batch=batch,
                workers=4,
                run_name=run_name,
            )
        item = {"weights": str(weights), "internal": None}
        try:
            item["internal"] = evaluate_bands(
                data_yaml, weights, model_output / "evaluation_internal"
            )
            item["status"] = "complete"
        except Exception as exc:
            item["status"] = f"evaluation_failed:{type(exc).__name__}"
        results[name] = item
        print(json.dumps({"model": name, "status": item["status"]}, ensure_ascii=False), flush=True)
    return results


def _evaluate_end_to_end_hires(data_root: Path, run_root: Path) -> dict:
    from evaluate_hires_values import evaluate as evaluate_hires

    images = data_root / "prepared" / "external_hires_values" / "images"
    detectors = [*DETECTOR_SOURCES, "merged"]
    bands = [*BAND_SOURCES, "merged"]
    detector_weights = {
        name: run_root / "detector" / name / f"detector_{name}_yolo26n" / "weights" / "best.pt"
        for name in detectors
    }
    band_weights = {
        name: run_root / "bands" / name / f"bands_{name}_yolo26n" / "weights" / "best.pt"
        for name in bands
    }
    results = {"fixed_bands_merged_detector_varies": {}, "fixed_detector_merged_bands_vary": {}}
    merged_detector = detector_weights["merged"]
    merged_bands = band_weights["merged"]
    for name, weights in detector_weights.items():
        if weights.is_file():
            output = run_root / "end_to_end_hires" / "detector" / name / "per_image.csv"
            results["fixed_bands_merged_detector_varies"][name] = evaluate_hires(
                images, weights, merged_bands, output
            )
    for name, weights in band_weights.items():
        if name == "merged" or not weights.is_file():
            continue
        output = run_root / "end_to_end_hires" / "bands" / name / "per_image.csv"
        results["fixed_detector_merged_bands_vary"][name] = evaluate_hires(
            images, merged_detector, weights, output
        )
    return results

def _evaluate_classic_hires(data_root: Path, run_root: Path) -> dict:
    from classic_cv_baseline import evaluate_hires

    images = data_root / "prepared" / "external_hires_values" / "images"
    output = run_root / "classic_cv_hires" / "per_image.csv"
    return evaluate_hires(images, output)

def _evaluate_classic_band_suite(data_root: Path, run_root: Path) -> dict:
    from classic_cv_baseline import evaluate_classical_band_boxes

    prepared = data_root / "prepared" / "bands"
    results = {}
    for name in [*BAND_SOURCES, "merged"]:
        subdir = Path("individual") / name if name != "merged" else Path("merged")
        data_yaml = prepared / subdir / "data.yaml"
        output = run_root / "classic_cv_bands" / name / "per_image.csv"
        results[name] = evaluate_classical_band_boxes(data_yaml, output, split="test")
    return results

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("detector", "bands", "joint", "classic", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--detector-batch", type=int, default=32)
    parser.add_argument("--band-batch", type=int, default=16)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    data_root = (args.data_root or project_root.parent / "dataset_benchmarks").resolve()
    run_root = (args.run_root or project_root / "runs" / "dataset_benchmarks").resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    summary_path = run_root / "benchmark_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}
    baseline_path = run_root / "classic_cv_baseline_summary.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        for key, value in baseline.items():
            summary.setdefault(key, value)
    summary.setdefault("detector", None)
    summary.setdefault("bands", None)
    summary.setdefault("joint", None)
    summary.setdefault("end_to_end_hires", None)
    summary.setdefault("classic_cv_hires", None)
    summary.setdefault("classic_cv_bands", None)
    summary.setdefault("started_utc", datetime.now(timezone.utc).isoformat())
    summary["last_run_started_utc"] = datetime.now(timezone.utc).isoformat()
    summary["epochs"] = args.epochs
    if args.task in {"detector", "all"}:
        summary["detector"] = _train_detector_suite(
            project_root, data_root, run_root, args.epochs, args.detector_batch
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.task in {"bands", "all"}:
        summary["bands"] = _train_band_suite(
            data_root, run_root, args.epochs, args.band_batch
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.task == "joint":
        summary["joint"] = _train_joint_suite(
            data_root, run_root, args.epochs, args.detector_batch
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.task == "all":
        summary["end_to_end_hires"] = _evaluate_end_to_end_hires(data_root, run_root)
    if args.task in {"classic", "all"}:
        summary["classic_cv_hires"] = _evaluate_classic_hires(data_root, run_root)
        summary["classic_cv_bands"] = _evaluate_classic_band_suite(data_root, run_root)
        baseline = {
            "classic_cv_hires": summary["classic_cv_hires"],
            "classic_cv_bands": summary["classic_cv_bands"],
        }
        baseline_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SUMMARY {summary_path}")


if __name__ == "__main__":
    main()
