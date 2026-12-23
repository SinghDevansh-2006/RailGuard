import csv
import random
import shutil
from pathlib import Path
import pytest
import yaml
from PIL import Image
from model.dataset import audit_dataset
from model.prepare import prepare


@pytest.fixture
def dataset(tmp_path):
    # Random noise images test audit logic only; they are not railway training data.
    rng = random.Random(42)
    for split in ["train", "val", "test"]:
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        image = Image.frombytes("RGB", (64, 64), bytes(rng.randrange(256) for _ in range(64*64*3)))
        image.save(tmp_path / "images" / split / "image.png")
        (tmp_path / "labels" / split / "image.txt").write_text("0 0.5 0.5 0.2 0.3\n")
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "images/train", "val": "images/val", "test": "images/test", "names": ["test"]}))
    return data


def test_audit_counts_and_signature(dataset):
    report = audit_dataset(dataset)
    assert report["passed"] and report["total_images"] == 3
    assert report["splits"]["train"]["objects_per_class"] == {"test": 1}
    assert report["signature"] == audit_dataset(dataset)["signature"]
    label = dataset.parent / "labels/test/image.txt"
    label.write_text("")
    changed = audit_dataset(dataset)
    assert changed["signature"] != report["signature"] and changed["splits"]["test"]["negative_images"] == 1


@pytest.mark.parametrize("contents", ["0 0.1 0.1 0.8 0.8", "1 0.5 0.5 0.1 0.1", "0 nan 0.5 0.1 0.1", "0 0.5 0.5 0.1", "0 0.5 0.5 0.1 0.1 0.2 0.2"])
def test_audit_rejects_malformed_labels(dataset, contents):
    (dataset.parent / "labels/train/image.txt").write_text(contents)
    assert not audit_dataset(dataset)["passed"]


def test_audit_missing_corrupt_and_orphan(dataset):
    root = dataset.parent
    (root / "labels/train/image.txt").unlink()
    (root / "images/val/image.png").write_bytes(b"broken")
    (root / "labels/test/orphan.txt").write_text("")
    errors = " ".join(audit_dataset(dataset)["errors"])
    assert "Missing label" in errors and "Cannot inspect" in errors and "Orphan" in errors


def test_audit_cross_split_exact_and_near_duplicates(dataset):
    root = dataset.parent
    shutil.copy2(root / "images/train/image.png", root / "images/test/image.png")
    report = audit_dataset(dataset)
    assert not report["passed"]
    assert any(item["cross_split"] for item in report["exact_duplicates"])
    assert any(item["cross_split"] for item in report["near_duplicates"])


def test_audit_sequence_leakage(dataset):
    groups = dataset.parent / "groups.csv"
    groups.write_text("image,group\nimages/train/image.png,sequence1\nimages/val/image.png,sequence2\nimages/test/image.png,sequence1\n")
    assert any("Sequence group" in error for error in audit_dataset(dataset)["errors"])


def test_prepare_grouped_split_and_no_overwrite(tmp_path, dataset):
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "labels").mkdir()
    rng = random.Random(13)
    rows = []
    for i in range(12):
        Image.frombytes("RGB", (64, 64), bytes(rng.randrange(256) for _ in range(64*64*3))).save(raw / "images" / f"{i}.png")
        (raw / "labels" / f"{i}.txt").write_text("0 0.5 0.5 0.1 0.1")
        rows.append([f"images/{i}.png", f"sequence{i//2}"])
    groups = raw / "groups.csv"
    with groups.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "group"])
        writer.writerows(rows)
    target = tmp_path / "prepared"
    data = prepare(raw, dataset, target, groups)
    report = audit_dataset(data)
    assert report["passed"] and report["total_images"] == 12 and report["groups_checked"]
    with pytest.raises(ValueError, match="empty"):
        prepare(raw, dataset, target, groups)


