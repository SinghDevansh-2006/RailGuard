"""Split a flat real images/labels export by inspection sequence."""
import argparse
import csv
import hashlib
import random
import shutil
from pathlib import Path
import yaml
from model.dataset import IMAGE_SUFFIXES, read_config, read_groups


def prepare(source, names_yaml, destination, groups_file=None, independent=False, seed=42):
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Destination must be empty. Keep the original download unchanged.")
    _, names, _ = read_config(names_yaml)
    images_root = source / "images"
    images = sorted(p for p in images_root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError("Expected real images in source/images and matching labels in source/labels.")
    if not groups_file and not independent:
        raise ValueError("Provide --groups sequences.csv, or explicitly use --independent-images if sequence IDs truly do not exist.")
    groups = read_groups(groups_file, source) if groups_file else {}
    entries = {}
    for image in images:
        relative = image.relative_to(images_root)
        label = (source / "labels" / relative).with_suffix(".txt")
        if not label.is_file():
            raise ValueError(f"Missing annotation: {label}")
        group = groups.get(str(image.resolve())) if groups_file else str(relative)
        if group is None:
            raise ValueError(f"Sequence group missing for {image}")
        entries.setdefault(group, []).append((image, label, relative))
    keys = sorted(entries)
    if len(keys) < 3:
        raise ValueError("At least three independent sequence groups are required for train/val/test.")
    random.Random(seed).shuffle(keys)
    train_end = min(len(keys) - 2, max(1, int(len(keys) * 0.7)))
    val_end = min(len(keys) - 1, max(train_end + 1, int(len(keys) * 0.85)))
    destination.mkdir(parents=True, exist_ok=True)
    group_rows = []
    for index, group in enumerate(keys):
        split = "train" if index < train_end else "val" if index < val_end else "test"
        for image, label, relative in entries[group]:
            # Hash the relative path to avoid collisions between repeated source filenames.
            stem = hashlib.sha256(str(relative).encode()).hexdigest()[:20]
            target = destination / "images" / split / (stem + image.suffix.lower())
            target_label = destination / "labels" / split / (stem + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
            shutil.copy2(label, target_label)
            group_rows.append([str(target.relative_to(destination)), group])
    (destination / "data.yaml").write_text(yaml.safe_dump({"path": str(destination.resolve()),
        "train": "images/train", "val": "images/val", "test": "images/test", "names": names}, sort_keys=False))
    with open(destination / "groups.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "group"])
        writer.writerows(group_rows)
    (destination / "preparation.txt").write_text(
        f"Seed: {seed}\nSplit proportions are by group, not image.\n"
        f"Sequence metadata supplied: {bool(groups_file)}\n"
        "Run the audit before training. Image-level groups do not establish independence.\n")
    return destination / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True, help="Source YAML containing actual class names")
    parser.add_argument("--destination", type=Path, default=Path("dataset/prepared"))
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--independent-images", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(prepare(args.source.resolve(), args.names, args.destination, args.groups, args.independent_images, args.seed))
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.exit(1, f"Preparation stopped: {error}\n")


if __name__ == "__main__":
    main()
