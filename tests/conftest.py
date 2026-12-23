import io
import os
import sys
from pathlib import Path
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Missing-model checks must stay isolated even after the user trains a real model.
os.environ["RAILGUARD_MODEL_DIR"] = str(Path(os.environ.get("RAILGUARD_DATA_DIR", ".test-storage")) / "test-model-unavailable")


@pytest.fixture
def png():
    stream = io.BytesIO()
    Image.new("RGB", (400, 200), "#365071").save(stream, "PNG")
    return stream.getvalue()


@pytest.fixture
def result(png):
    # Artificial predictions are confined to isolated software tests, never the app database.
    return {"annotated": png, "elapsed_ms": 12.3, "model_hash": "a" * 64, "names": ["test defect"],
            "label_note": "Project-assigned test category; not an official dataset name.",
            "detections": [{"category": "test defect", "confidence": 0.83, "box": [10, 20, 70, 90]}]}
