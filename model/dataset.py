"""Audit real YOLO detection data. No download commands from YAML are executed."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import imagehash
import yaml
from PIL import Image, ImageOps
from model.predict import sha256
from config import DATASET_YAML

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_config(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Dataset configuration not found: {path}. See dataset/README.md.")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a mapping.")
    names = config.get("names")
    if isinstance(names, dict):
        if sorted(names) != list(range(len(names))):
            raise ValueError("Class IDs in names must be contiguous integers starting at 0.")
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("Supply the actual class names in dataset YAML; no category names are assumed.")
    if len(set(names)) != len(names):
        raise ValueError("Class names must be unique.")
    if "nc" in config and config["nc"] != len(names):
        raise ValueError("nc does not match the number of class names.")
    root = (path.parent / config.get("path", ".")).resolve()
    return config, names, root


def image_directory(config, root, split):
    value = config.get(split)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Define a {split} image directory in the YAML.")
    folder = (root / value).resolve()
    if not folder.is_dir():
        raise ValueError(f"{split}: {folder} is not a directory. Lists and text manifests must be converted to directories first.")
    if "images" not in folder.parts:
        raise ValueError(f"{split}: image directory must contain a path component named images.")
    return folder


def label_path(image):
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_groups(path, root):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("Groups CSV must have image,group columns.")
        groups = {}
        for row in reader:
            key = str((root / row["image"]).resolve())
            if not row["group"].strip() or key in groups:
                raise ValueError("Groups need nonempty group IDs and one entry per image.")
            groups[key] = row["group"].strip()
    return groups


def audit_dataset(data, groups_file=None):
    config, names, root = read_config(data)
    errors, warnings = [], []
    counts = {s: {"images": 0, "objects": 0, "negative_images": 0,
                   "images_per_class": dict.fromkeys(names, 0), "objects_per_class": dict.fromkeys(names, 0)}
              for s in ["train", "val", "test"]}
    exact, near, manifest = [], [], []
    byte_hashes, pixel_hashes = {}, {}
    bands = defaultdict(list)
    group_splits = defaultdict(set)
    if groups_file is None and (root / "groups.csv").is_file():
        groups_file = root / "groups.csv"
    groups = read_groups(groups_file, root) if groups_file else {}
    if not groups:
        warnings.append("Sequence/group metadata unavailable. Hash checks cannot rule out recording-sequence leakage.")
    elif config.get("source_sequence_metadata") is False:
        warnings.append("Similarity groups were checked, but original recording/site IDs are unavailable. Complete sequence/site independence remains unverified.")
    for split in counts:
        folder = image_directory(config, root, split)
        images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            errors.append(f"{split}: no supported images found.")
        expected_labels = set()
        for image in images:
            label = label_path(image)
            if label.resolve() in expected_labels:
                errors.append(f"Multiple images share one annotation path: {label}. Give each image/label pair a unique stem.")
            expected_labels.add(label.resolve())
            name = str(image)
            counts[split]["images"] += 1
            try:
                image_sha = sha256(image)
                with Image.open(image) as source:
                    source.load()
                    # Use displayed orientation consistently with inference.
                    displayed = ImageOps.exif_transpose(source).convert("RGB")
                    if source.getexif().get(274, 1) != 1:
                        errors.append(f"{name}: nontrivial EXIF orientation; normalize image and verify boxes first.")
                    pixels = hashlib.sha256(str(displayed.size).encode() + displayed.tobytes()).hexdigest()
                    perceptual = int(str(imagehash.dhash(displayed)), 16)
                for lookup, key, kind in [(byte_hashes, image_sha, "identical file"), (pixel_hashes, pixels, "identical pixels")]:
                    if key in lookup:
                        old_split, old_name = lookup[key]
                        exact.append({"first": old_name, "second": name, "kind": kind, "cross_split": old_split != split})
                        if old_split != split:
                            errors.append(f"Cross-split {kind}: {old_name} / {name}")
                    else:
                        lookup[key] = (split, name)
                # A 64-bit hash differing in <=3 bits shares at least one of four 16-bit bands.
                candidates = set()
                for band in range(4):
                    candidates.update(bands[(band, (perceptual >> (16 * band)) & 65535)])
                for old_hash, old_split, old_name in candidates:
                    distance = bin(perceptual ^ old_hash).count("1")
                    if distance <= 3:
                        near.append({"first": old_name, "second": name, "distance": distance, "cross_split": old_split != split})
                        if old_split != split:
                            errors.append(f"Possible cross-split near duplicate (dHash distance {distance}): {old_name} / {name}")
                for band in range(4):
                    bands[(band, (perceptual >> (16 * band)) & 65535)].append((perceptual, split, name))
                if groups:
                    if name not in groups:
                        errors.append(f"Group missing: {name}")
                    else:
                        group_splits[groups[name]].add(split)
                if not label.is_file():
                    errors.append(f"Missing label: {label}. For a verified negative, create an empty .txt explicitly.")
                    continue
                lines = [line.strip() for line in label.read_text().splitlines() if line.strip()]
                seen_classes, seen_lines = set(), set()
                if not lines:
                    counts[split]["negative_images"] += 1
                for line_number, line in enumerate(lines, 1):
                    try:
                        values = line.split()
                        if len(values) != 5:
                            raise ValueError("expected class_id x_center y_center width height")
                        class_number, x, y, w, h = map(float, values)
                        if not all(math.isfinite(v) for v in [class_number, x, y, w, h]):
                            raise ValueError("nonfinite values")
                        if not class_number.is_integer() or not 0 <= class_number < len(names):
                            raise ValueError("invalid class ID")
                        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                            raise ValueError("coordinates must be normalized, with positive width and height")
                        if min(x-w/2, y-h/2) < -0.0001 or max(x+w/2, y+h/2) > 1.0001:
                            raise ValueError("box extends outside image")
                        normalized = tuple(map(float, values))
                        if normalized in seen_lines:
                            raise ValueError("duplicate box annotation")
                        seen_lines.add(normalized)
                        category = names[int(class_number)]
                        seen_classes.add(category)
                        counts[split]["objects_per_class"][category] += 1
                        counts[split]["objects"] += 1
                    except ValueError as error:
                        errors.append(f"{label}:{line_number}: {error}")
                for category in seen_classes:
                    counts[split]["images_per_class"][category] += 1
                manifest.append([split, str(image.relative_to(folder)), image_sha, sha256(label)])
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                errors.append(f"Cannot inspect {image}: {error}")
        label_folder = label_path(folder / "unused.jpg").parent
        if label_folder.is_dir():
            for orphan in label_folder.rglob("*.txt"):
                if orphan.resolve() not in expected_labels:
                    errors.append(f"Orphan annotation without a supported image: {orphan}")
    for group, splits in group_splits.items():
        if len(splits) > 1:
            errors.append(f"Sequence group {group} crosses splits: {sorted(splits)}")
    for category in names:
        if counts["train"]["objects_per_class"][category] == 0:
            errors.append(f"No training objects for class {category}.")
        for split in ["val", "test"]:
            if counts[split]["objects_per_class"][category] == 0:
                warnings.append(f"{split}: class {category} is absent; its performance cannot be measured on this split.")
    training_counts = list(counts["train"]["objects_per_class"].values())
    positive = [x for x in training_counts if x > 0]
    imbalance = max(positive) / min(positive) if positive else None
    if imbalance and imbalance >= 5:
        warnings.append(f"Training class imbalance: largest/smallest nonzero object count = {imbalance:.1f}.")
    signature = hashlib.sha256(json.dumps([names, manifest], sort_keys=True).encode()).hexdigest()
    return {"names": names, "splits": counts, "total_images": sum(v["images"] for v in counts.values()),
            "exact_duplicates": exact, "near_duplicates": near, "errors": errors, "warnings": warnings,
            "imbalance_ratio": imbalance, "signature": signature, "passed": not errors,
            "groups_checked": bool(groups), "near_duplicate_method": "64-bit dHash, Hamming distance <= 3; heuristic, not exhaustive"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET_YAML)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--output", type=Path, default=Path("dataset/audit.json"))
    args = parser.parse_args()
    try:
        report = audit_dataset(args.data, args.groups)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f'{report["total_images"]} images. Audit passed: {report["passed"]}. Report: {args.output}')
        messages = report["warnings"] + report["errors"]
        for message in messages[:30]:
            print(message)
        if len(messages) > 30:
            print(f"{len(messages)-30} additional messages in {args.output}.")
        raise SystemExit(0 if report["passed"] else 1)
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.exit(1, f"Dataset audit stopped: {error}\n")


if __name__ == "__main__":
    main()
