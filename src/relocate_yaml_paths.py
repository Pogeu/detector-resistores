"""Rewrite prepared YOLO data.yaml roots after moving datasets to another host."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def relocate(root: Path) -> int:
    files = sorted(root.rglob("data.yaml"))
    for path in files:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["path"] = path.parent.resolve().as_posix()
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    print(f"Updated {relocate(args.data_root)} YOLO data.yaml roots")


if __name__ == "__main__":
    main()
