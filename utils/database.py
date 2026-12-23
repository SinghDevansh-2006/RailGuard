"""One SQLite file holds records, detections, and annotated images."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from config import DB_PATH, REVIEW_STATUSES


@contextmanager
def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path=DB_PATH):
    with connect(path) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS inspections (
            id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, filename TEXT NOT NULL,
            threshold REAL NOT NULL, elapsed_ms REAL NOT NULL, model_hash TEXT NOT NULL,
            model_names TEXT NOT NULL, annotated BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id TEXT NOT NULL REFERENCES inspections(id) ON DELETE CASCADE,
            category TEXT NOT NULL, confidence REAL NOT NULL, box TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending review',
            reviewed_at TEXT, note TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS detection_inspection ON detections(inspection_id);
        """)
        columns = {row[1] for row in db.execute("PRAGMA table_info(inspections)")}
        if "label_note" not in columns:
            db.execute("ALTER TABLE inspections ADD COLUMN label_note TEXT NOT NULL DEFAULT ''")
        if "screening" not in columns:
            db.execute("ALTER TABLE inspections ADD COLUMN screening TEXT NOT NULL DEFAULT '{}'")


def save_inspection(filename, threshold, result, path=DB_PATH):
    inspection_id = uuid.uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with connect(path) as db:
        db.execute("""INSERT INTO inspections
            (id, timestamp, filename, threshold, elapsed_ms, model_hash, model_names, annotated, label_note, screening)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
            inspection_id, timestamp, filename, threshold, result["elapsed_ms"],
            result["model_hash"], json.dumps(result["names"]), result["annotated"], result.get("label_note", ""),
            json.dumps(result.get("screening", {}))))
        for item in result["detections"]:
            db.execute("""INSERT INTO detections
                (inspection_id, category, confidence, box) VALUES (?, ?, ?, ?)""", (
                    inspection_id, item["category"], item["confidence"], json.dumps(item["box"])))
    return inspection_id


def list_inspections(path=DB_PATH):
    with connect(path) as db:
        rows = db.execute("""SELECT i.id, i.timestamp, i.filename, i.threshold,
            i.elapsed_ms, i.screening, COUNT(d.id) AS detection_count,
            GROUP_CONCAT(DISTINCT d.category) AS categories
            FROM inspections i LEFT JOIN detections d ON d.inspection_id = i.id
            GROUP BY i.id ORDER BY i.timestamp DESC, i.rowid DESC""").fetchall()
    result = [dict(row) for row in rows]
    for row in result:
        row["screening"] = json.loads(row["screening"])
    return result


def get_inspection(inspection_id, path=DB_PATH):
    with connect(path) as db:
        row = db.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["screening"] = json.loads(record.get("screening", "{}"))
        record["detections"] = [dict(item) for item in db.execute(
            "SELECT * FROM detections WHERE inspection_id = ? ORDER BY id", (inspection_id,))]
    for item in record["detections"]:
        item["box"] = json.loads(item["box"])
    return record


def list_detections(path=DB_PATH):
    with connect(path) as db:
        return [dict(row) for row in db.execute("""SELECT d.*, i.filename, i.timestamp
            FROM detections d JOIN inspections i ON d.inspection_id = i.id
            ORDER BY i.timestamp DESC, d.id""")]


def review_detection(detection_id, status, note="", path=DB_PATH):
    if status not in REVIEW_STATUSES:
        raise ValueError("Unknown review status.")
    if len(note) > 2000:
        raise ValueError("Keep review notes under 2,000 characters.")
    with connect(path) as db:
        cursor = db.execute("UPDATE detections SET status=?, note=?, reviewed_at=? WHERE id=?", (
            status, note, datetime.now(timezone.utc).isoformat(timespec="seconds"), detection_id))
        if cursor.rowcount != 1:
            raise ValueError("This detection no longer exists.")


def delete_inspection(inspection_id, path=DB_PATH):
    with connect(path) as db:
        db.execute("DELETE FROM inspections WHERE id=?", (inspection_id,))
