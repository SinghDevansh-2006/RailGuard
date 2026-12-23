import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from pypdf import PdfReader
from model.predict import read_image, checkpoint_info, predict, sha256
from utils import database as db
from utils.report_generator import csv_report, pdf_report
from utils.visualizations import summarize, queue_items, trends


def test_storage_restart_review_and_delete(tmp_path, result):
    path = tmp_path / "records.db"
    db.initialize(path)
    inspection = db.save_inspection("inspection.png", 0.4, result, path)
    # A separate interpreter verifies persistence beyond connection/session lifetime.
    code = "from pathlib import Path; from utils.database import list_inspections; print(len(list_inspections(Path(__import__('sys').argv[1]))))"
    output = subprocess.check_output([sys.executable, "-c", code, str(path)], text=True,
                                     cwd=Path(__file__).resolve().parents[1])
    assert output.strip() == "1"
    detection_id = db.get_inspection(inspection, path)["detections"][0]["id"]
    db.review_detection(detection_id, "Confirmed", "Checked visually", path)
    saved = db.get_inspection(inspection, path)["detections"][0]
    assert saved["status"] == "Confirmed" and saved["note"] == "Checked visually" and saved["reviewed_at"]
    with pytest.raises(ValueError):
        db.review_detection(detection_id, "Safe", path=path)
    db.delete_inspection(inspection, path)
    assert not db.list_inspections(path) and not db.list_detections(path)


def test_transaction_rolls_back_failed_inspection(tmp_path, result):
    path = tmp_path / "records.db"
    db.initialize(path)
    result["detections"].append({"category": "broken"})
    with pytest.raises(KeyError):
        db.save_inspection("broken.png", 0.4, result, path)
    assert not db.list_inspections(path)


@pytest.mark.parametrize("has_detection", [True, False])
def test_reports_actual_records_and_no_detection(tmp_path, result, has_detection):
    path = tmp_path / "records.db"
    db.initialize(path)
    if not has_detection:
        result["detections"] = []
    inspection = db.save_inspection("=HYPERLINK(1).png", 0.5, result, path)
    record = db.get_inspection(inspection, path)
    rows = list(csv.DictReader(io.StringIO(csv_report(record).decode("utf-8-sig"))))
    assert len(rows) == 1 and rows[0]["inspection_id"] == inspection
    assert rows[0]["filename"].startswith("'=")
    assert rows[0]["class_name_provenance"] == result["label_note"]
    pdf = pdf_report(record)
    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
    assert inspection in text and "certify track safety" in text
    assert "Project-assigned test category" in text
    assert ("test defect" in text) == has_detection
    assert pdf.startswith(b"%PDF")
    assert record["annotated"].startswith(b"\x89PNG")


def test_analytics_and_queue_are_based_on_records(tmp_path, result):
    path = tmp_path / "records.db"
    db.initialize(path)
    db.save_inspection("one.png", 0.4, result, path)
    result["detections"] = []
    db.save_inspection("two.png", 0.4, result, path)
    records, detections = db.list_inspections(path), db.list_detections(path)
    assert summarize(records, detections) == {"inspections": 2, "defects": 1, "with_detections": 1, "without_detections": 1, "pending": 1}
    assert trends(records)["Inspections"].sum() == 2
    assert queue_items(detections, 0.9, [])[0]["queue"] == "Manual verification"
    assert queue_items(detections, 0.7, ["test defect"])[0]["queue"] == "Selected category first"
    assert queue_items(detections, 0.7, [])[0]["queue"] == "Initial review"
    detections[0]["status"] = "Rejected"
    assert queue_items(detections, 0.7, [])[0]["queue"] == "Reviewed"


def test_image_validation(png):
    assert read_image(png, "photo.png").mode == "RGB"
    for data, name in [(b"broken", "image.png"), (png, "file.svg"), (b"x" * (15 * 1024 * 1024 + 1), "photo.jpg")]:
        with pytest.raises(ValueError):
            read_image(data, name)
    stream = io.BytesIO()
    Image.new("RGB", (10, 10)).save(stream, "GIF")
    with pytest.raises(ValueError, match="contents"):
        read_image(stream.getvalue(), "disguised.png")


def test_checkpoint_guard(tmp_path):
    weights, metadata = tmp_path / "best.pt", tmp_path / "metadata.json"
    with pytest.raises(ValueError, match="unavailable"):
        checkpoint_info(weights, metadata)
    weights.write_bytes(b"not a trained model")
    metadata.write_text(json.dumps({"task": "detect", "names": ["test"], "dataset_signature": "test", "checkpoint_sha256": "wrong", "imgsz": 640, "architecture": "TEST ONLY"}))
    with pytest.raises(ValueError, match="checksum"):
        checkpoint_info(weights, metadata)
    metadata.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        checkpoint_info(weights, metadata)


def test_cli_missing_inputs_stop_without_creating_weights(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for module, args, message in [
            ("model.dataset", ["--data", str(tmp_path / "absent.yaml")], "not found"),
            ("model.train", ["--data", str(tmp_path / "absent.yaml")], "not found"),
            ("model.evaluate", [], "unavailable")]:
        process = subprocess.run([sys.executable, "-m", module] + args, text=True, capture_output=True, cwd=root)
        assert process.returncode != 0 and message in process.stderr
    from config import MODEL_PATH
    assert not MODEL_PATH.exists()


class Values:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def test_prediction_adapter_threshold_and_empty(png):
    boxes = SimpleNamespace(xyxy=Values([[1, 2, 40, 50], [2, 3, 20, 30]]),
                            conf=Values([0.83, 0.30]), cls=Values([0, 0]))
    class Detector:
        def predict(self, **kwargs):
            self.arguments = kwargs
            return [SimpleNamespace(boxes=boxes)]
    detector = Detector()
    info = {"names": ["test"], "imgsz": 640, "checkpoint_sha256": "test"}
    image = read_image(png, "test.png")
    output = predict(image, detector, info, 0.5)
    assert len(output["detections"]) == 1 and detector.arguments["conf"] == 0.5
    assert output["annotated"] != png and output["elapsed_ms"] >= 0
    output = predict(image, detector, info, 0.95)
    assert output["detections"] == []
    with pytest.raises(ValueError):
        predict(image, detector, info, 0)
