"""Persistent store for user corrections awaiting human review."""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_DIR = Path(
    os.environ.get("RESISTOR_FEEDBACK_DIR", str(ROOT / "data" / "feedback"))
).expanduser()
IMAGE_DIR = FEEDBACK_DIR / "crops"
DB_PATH = FEEDBACK_DIR / "feedback.sqlite3"
MAX_PENDING_SUBMISSIONS = 200


def _connect() -> sqlite3.Connection:
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def initialize() -> None:
    with _connect() as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS resistor_feedback (
                id TEXT PRIMARY KEY,
                image_name TEXT NOT NULL,
                detected_ohms REAL,
                corrected_ohms REAL NOT NULL,
                tolerance_pct REAL,
                bands_json TEXT NOT NULL DEFAULT '[]',
                confidence TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'rejected')),
                created_at TEXT NOT NULL,
                reviewed_at TEXT
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_resistor_feedback_status_created "
            "ON resistor_feedback(status, created_at DESC)"
        )


def _public_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "detected_ohms": row["detected_ohms"],
        "corrected_ohms": row["corrected_ohms"],
        "tolerance_pct": row["tolerance_pct"],
        "bands": json.loads(row["bands_json"] or "[]"),
        "confidence": row["confidence"],
        "status": row["status"],
        "created_at": row["created_at"],
    }


def submit(
    image_png: bytes,
    *,
    detected_ohms: float | None,
    corrected_ohms: float,
    tolerance_pct: float | None,
    bands: list[str],
    confidence: str,
) -> dict[str, Any]:
    initialize()
    submission_id = str(uuid.uuid4())
    image_name = f"{submission_id}.png"
    image_path = IMAGE_DIR / image_name
    temporary_path = IMAGE_DIR / f".{image_name}.tmp"
    temporary_path.write_bytes(image_png)
    os.replace(temporary_path, image_path)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with _connect() as connection:
            pending = connection.execute(
                "SELECT COUNT(*) FROM resistor_feedback WHERE status = 'pending'"
            ).fetchone()[0]
            if pending >= MAX_PENDING_SUBMISSIONS:
                raise OverflowError("A fila está cheia e aguarda revisão humana.")
            connection.execute(
                """
                INSERT INTO resistor_feedback
                    (id, image_name, detected_ohms, corrected_ohms, tolerance_pct,
                     bands_json, confidence, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    submission_id,
                    image_name,
                    detected_ohms,
                    corrected_ohms,
                    tolerance_pct,
                    json.dumps(bands, ensure_ascii=False),
                    confidence[:20],
                    created_at,
                ),
            )
    except Exception:
        image_path.unlink(missing_ok=True)
        raise
    return {
        "id": submission_id,
        "status": "pending",
        "created_at": created_at,
    }


def list_submissions(status: str = "pending", limit: int = 100) -> list[dict[str, Any]]:
    initialize()
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT id, image_name, detected_ohms, corrected_ohms, tolerance_pct,
                   bands_json, confidence, status, created_at
            FROM resistor_feedback
            WHERE status = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (status, max(1, min(limit, 200))),
        ).fetchall()
    return [_public_row(row) for row in rows]


def get_crop(submission_id: str) -> bytes | None:
    initialize()
    try:
        normalized_id = str(uuid.UUID(submission_id))
    except (ValueError, AttributeError):
        return None
    with _connect() as connection:
        row = connection.execute(
            "SELECT image_name FROM resistor_feedback WHERE id = ?",
            (normalized_id,),
        ).fetchone()
    if row is None:
        return None
    image_path = IMAGE_DIR / row["image_name"]
    return image_path.read_bytes() if image_path.is_file() else None


def decide(
    submission_id: str,
    *,
    status: str,
    corrected_ohms: float | None = None,
    tolerance_pct: float | None = None,
) -> bool:
    initialize()
    try:
        normalized_id = str(uuid.UUID(submission_id))
    except (ValueError, AttributeError):
        return False
    reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as connection:
        if corrected_ohms is None:
            cursor = connection.execute(
                """
                UPDATE resistor_feedback
                SET status = ?, reviewed_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (status, reviewed_at, normalized_id),
            )
        else:
            cursor = connection.execute(
                """
                UPDATE resistor_feedback
                SET status = ?, corrected_ohms = ?, tolerance_pct = ?, reviewed_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (status, corrected_ohms, tolerance_pct, reviewed_at, normalized_id),
            )
    return cursor.rowcount == 1


def export_approved_zip() -> bytes:
    initialize()
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT id, image_name, detected_ohms, corrected_ohms, tolerance_pct,
                   bands_json, confidence, created_at, reviewed_at
            FROM resistor_feedback
            WHERE status = 'approved'
            ORDER BY reviewed_at, id
            """
        ).fetchall()

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        manifest_items: list[dict[str, Any]] = []
        labels = io.StringIO(newline="")
        writer = csv.writer(labels)
        writer.writerow(
            [
                "id",
                "image",
                "corrected_ohms",
                "tolerance_pct",
                "detected_ohms",
                "bands",
                "created_at",
                "reviewed_at",
            ]
        )
        for row in rows:
            image_path = IMAGE_DIR / row["image_name"]
            if not image_path.is_file():
                continue
            relative_image = f"images/{row['id']}.png"
            archive.write(image_path, relative_image)
            bands = json.loads(row["bands_json"] or "[]")
            manifest_items.append(
                {
                    "id": row["id"],
                    "image": relative_image,
                    "ohms": row["corrected_ohms"],
                    "tolerance_pct": row["tolerance_pct"],
                    "detected_ohms": row["detected_ohms"],
                    "bands": bands,
                    "created_at": row["created_at"],
                    "reviewed_at": row["reviewed_at"],
                    "source": "human-reviewed-user-correction",
                }
            )
            writer.writerow(
                [
                    row["id"],
                    relative_image,
                    row["corrected_ohms"],
                    row["tolerance_pct"] if row["tolerance_pct"] is not None else "",
                    row["detected_ohms"] if row["detected_ohms"] is not None else "",
                    "|".join(bands),
                    row["created_at"],
                    row["reviewed_at"],
                ]
            )
        archive.writestr(
            "manifest.json",
            json.dumps({"version": 1, "items": manifest_items}, ensure_ascii=False, indent=2),
        )
        archive.writestr("labels.csv", labels.getvalue())
        archive.writestr(
            "README.txt",
            "Amostras revisadas manualmente. Só itens aprovados entram neste arquivo.\n"
            "O download não treina nem substitui o modelo em produção.\n",
        )
    return buffer.getvalue()
