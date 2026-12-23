"""Local paths and deliberately small application settings."""
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("RAILGUARD_DATA_DIR", ROOT / "storage")).resolve()
DB_PATH = DATA_DIR / "railguard.db"
MODEL_DIR = Path(os.environ.get("RAILGUARD_MODEL_DIR", ROOT / "model")).resolve()
MODEL_PATH = MODEL_DIR / "best.pt"
METADATA_PATH = MODEL_DIR / "metadata.json"
DATASET_PROFILE = ROOT / "dataset" / "source.json"
DATASET_INFO = json.loads(DATASET_PROFILE.read_text())
DATASET_ID = DATASET_INFO["id"]
DATASET_NAMES = DATASET_INFO["names"]
DATASET_YAML = ROOT / "dataset" / "rsd_yolo" / "data.yaml"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 20_000_000
REVIEW_STATUSES = ["Pending review", "Confirmed", "Rejected", "Requires further inspection"]
NOTICE = "Visual inspection assistance only. Predictions require human review and do not certify track safety."
