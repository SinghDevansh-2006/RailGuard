"""Only a locally trained, registered detection checkpoint can run inference."""
import hashlib
import io
import json
import time
import warnings
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from config import MODEL_PATH, METADATA_PATH, MAX_PIXELS, MAX_UPLOAD_BYTES, DATASET_ID, DATASET_NAMES


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_image(data, filename):
    if Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Upload a JPEG or PNG image.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 15 MB upload limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("The file contents must be JPEG or PNG.")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("Image exceeds the 20 megapixel limit.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        raise ValueError("Image is corrupt, unsafe to decode, or unreadable.") from error


def checkpoint_info(weights=MODEL_PATH, metadata=METADATA_PATH):
    if not weights.is_file() or not metadata.is_file():
        raise ValueError("Trained checkpoint unavailable. Prepare the dataset and run model.train first.")
    try:
        info = json.loads(metadata.read_text())
    except (OSError, ValueError) as error:
        raise ValueError("Model metadata cannot be read. Re-run training or restore metadata.json.") from error
    if not isinstance(info, dict):
        raise ValueError("Training metadata must be a JSON object. Restore metadata.json from the training run.")
    names = info.get("names")
    if (info.get("task") != "detect" or not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or not info.get("dataset_signature") or not isinstance(info.get("imgsz"), int)
            or info["imgsz"] < 32 or not info.get("architecture")):
        raise ValueError("Incomplete training metadata. A generic pretrained model cannot inspect railway defects.")
    if sha256(weights) != info.get("checkpoint_sha256"):
        raise ValueError("Checkpoint checksum differs from training metadata. Restore the matching files.")
    if info.get("dataset_id") != DATASET_ID or info["names"] != DATASET_NAMES:
        raise ValueError("This checkpoint belongs to an older or different dataset. Train the RSD-YOLO version and restore its matching best.pt and metadata.json.")
    return info


def load_detector(weights=MODEL_PATH, metadata=METADATA_PATH):
    info = checkpoint_info(weights, metadata)
    from ultralytics import YOLO
    detector = YOLO(str(weights))
    names = [str(detector.names[i]) for i in range(len(detector.names))]
    if detector.task != "detect" or names != info["names"]:
        raise ValueError("Checkpoint task or class names differ from the registered railway model.")
    return detector, info


def predict(image, detector, info, threshold=None):
    if threshold is None:
        threshold = float(info.get("recommended_confidence", 0.20))
    if not 0.01 <= threshold <= 1:
        raise ValueError("Confidence threshold must be between 0.01 and 1.")
    start = time.perf_counter()
    output = detector.predict(source=image, conf=threshold, imgsz=info["imgsz"], verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    detections = []
    if output.boxes is not None:
        for box, score, class_id in zip(output.boxes.xyxy.cpu().tolist(),
                                        output.boxes.conf.cpu().tolist(), output.boxes.cls.cpu().tolist()):
            if score < threshold:
                continue
            detections.append({"category": info["names"][int(class_id)],
                               "confidence": float(score), "box": [round(float(v), 2) for v in box]})
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width = max(2, image.width // 300)
    for number, item in enumerate(detections, 1):
        box = item["box"]
        draw.rectangle(box, outline="#f97316", width=width)
        label = f'{number}. {item["category"]} {item["confidence"]:.0%}'
        draw.text((max(0, box[0]), max(0, box[1] - 14)), label, fill="#ffffff", stroke_width=2, stroke_fill="#111827")
    buffer = io.BytesIO()
    annotated.save(buffer, format="PNG")
    from model.health import screen
    try:
        screening = screen(image, detections)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        screening = {"label": "Health screening unavailable; review required", "confidence": None,
                     "model_hash": None, "note": str(error)}
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {"detections": detections, "annotated": buffer.getvalue(), "elapsed_ms": elapsed_ms,
            "model_hash": info["checkpoint_sha256"], "names": info["names"],
            "screening": screening,
            "label_note": info.get("class_name_note", "")}
