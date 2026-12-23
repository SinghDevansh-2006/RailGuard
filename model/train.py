"""Fine-tune COCO-pretrained YOLOv8; validation selects best.pt, never test."""
import argparse
import json
import platform
import shutil
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
import yaml
from config import ROOT, MODEL_PATH, METADATA_PATH, DATASET_YAML, DATASET_ID, DATASET_NAMES
from model.dataset import audit_dataset, read_config, image_directory
from model.predict import sha256, checkpoint_info


def resolved_yaml(data, target):
    config, names, root = read_config(data)
    safe = {split: str(image_directory(config, root, split)) for split in ["train", "val", "test"]}
    safe["path"] = str(root)
    safe["names"] = names
    target.write_text(yaml.safe_dump(safe, sort_keys=False))
    return target


def validation_operating_point(box):
    """Choose a supported UI threshold by macro F1 on validation only."""
    thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    curve = np.asarray(box.f1_curve).mean(axis=0)
    values = np.interp(thresholds, box.px, curve)
    best = int(values.argmax())
    return {"confidence": float(thresholds[best]), "macro_f1": float(values[best])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET_YAML)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--size", choices=["n", "s", "m", "l", "x"], default="n")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu, mps, or 0 for a CUDA GPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze", type=int, default=0, help="Number of initial layers to freeze; 0 fine-tunes all layers")
    parser.add_argument("--initial-weights", type=Path, help="Continue fine-tuning a registered railway checkpoint; metadata.json must be beside it")
    parser.add_argument("--compare-weights", type=Path, help="Keep this registered baseline unless the candidate wins on validation; may use a different YOLOv8 size")
    parser.add_argument("--selection-metric", choices=["map50", "map50_95"], default="map50_95")
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--minimum-map-gain", type=float, default=0.0)
    parser.add_argument("--minimum-f1-gain", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch, args.patience) < 1 or args.freeze < 0 or args.imgsz % 32 or not 0 < args.lr0 <= 0.01 or not 0 <= args.minimum_map_gain <= 1 or not 0 <= args.minimum_f1_gain <= 1:
        parser.error("Use positive epochs/batch/patience, 0 < lr0 <= 0.01, nonnegative freeze, and an image size divisible by 32.")
    try:
        audit = audit_dataset(args.data, args.groups)
        if not audit["passed"]:
            raise ValueError("Dataset audit failed. Run model.dataset for the complete report.\n" + "\n".join(audit["errors"][:15]))
        source_config, _, _ = read_config(args.data)
        if audit["names"] != DATASET_NAMES or source_config.get("dataset_id") != DATASET_ID:
            raise ValueError("This RailGuard version uses the documented RSD-YOLO release. Run model.prepare_rsd first; class IDs and names must match the source.")
        for warning in audit["warnings"]:
            print("WARNING:", warning)
        from ultralytics import YOLO, __version__
        import torch
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        run = ROOT / "runs" / stamp
        run.mkdir(parents=True)
        safe_data = resolved_yaml(args.data, run / "resolved-data.yaml")
        (run / "audit.json").write_text(json.dumps(audit, indent=2))
        baseline = None
        baseline_path = args.compare_weights or args.initial_weights
        if args.initial_weights:
            initial = checkpoint_info(args.initial_weights, args.initial_weights.parent / "metadata.json")
            if initial["dataset_signature"] != audit["signature"]:
                raise ValueError("Fine-tuning must use the original dataset signature.")
            if initial["architecture"] != f"YOLOv8{args.size}":
                raise ValueError("Keep --size consistent with initial weights. To try YOLOv8s, omit --initial-weights and use --compare-weights for the nano baseline.")
        if baseline_path:
            baseline = checkpoint_info(baseline_path, baseline_path.parent / "metadata.json")
            if baseline["dataset_signature"] != audit["signature"]:
                raise ValueError("The comparison baseline must use the same dataset signature.")
        model = YOLO(str(args.initial_weights) if args.initial_weights else f"yolov8{args.size}.pt")
        baseline_score = None
        baseline_point = None
        if baseline:
            reference = YOLO(str(baseline_path))
            before = reference.val(data=str(safe_data), split="val", imgsz=baseline["imgsz"], batch=args.batch,
                               device=args.device, workers=0, plots=False, project=str(run), name="baseline-validation")
            baseline_score = float(before.box.map50 if args.selection_metric == "map50" else before.box.map)
            baseline_point = validation_operating_point(before.box)
            del reference
        model.train(data=str(safe_data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    device=args.device, seed=args.seed, deterministic=True, workers=0, optimizer="AdamW",
                    freeze=args.freeze, project=str(run), name="training", patience=args.patience,
                    lr0=args.lr0, cos_lr=True, warmup_bias_lr=args.lr0,
                    plots=True, save=True, val=True, pretrained=True, exist_ok=False)
        best = Path(model.trainer.best)
        if not best.is_file():
            raise ValueError("Training did not produce a best checkpoint.")
        trained = YOLO(str(best))
        trained_names = [str(trained.names[i]) for i in range(len(trained.names))]
        if trained.task != "detect" or trained_names != audit["names"]:
            raise ValueError("Trained checkpoint class mapping does not match the audited dataset.")
        candidate = trained.val(data=str(safe_data), split="val", imgsz=args.imgsz, batch=args.batch,
                                device=args.device, workers=0, plots=True, project=str(run), name="candidate-validation")
        candidate_score = float(candidate.box.map50 if args.selection_metric == "map50" else candidate.box.map)
        candidate_point = validation_operating_point(candidate.box)
        selected_candidate = baseline_score is None or (
            candidate_score > baseline_score + args.minimum_map_gain
            and candidate_point["macro_f1"] >= baseline_point["macro_f1"] + args.minimum_f1_gain)
        comparison = {"selection_metric": "validation " + args.selection_metric, "baseline": baseline_score,
                      "candidate": candidate_score, "selected": "candidate" if selected_candidate else "baseline",
                      "baseline_architecture": baseline["architecture"] if baseline else None,
                      "baseline_imgsz": baseline["imgsz"] if baseline else None,
                      "candidate_architecture": f"YOLOv8{args.size}", "candidate_imgsz": args.imgsz,
                      "baseline_operating_point": baseline_point, "candidate_operating_point": candidate_point,
                      "minimum_map_gain": args.minimum_map_gain, "minimum_f1_gain": args.minimum_f1_gain,
                      "run_dir": str(run), "test_used_for_selection": False}
        (run / "selection.json").write_text(json.dumps(comparison, indent=2))
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        (MODEL_PATH.parent / "improvement.json").write_text(json.dumps(comparison, indent=2))
        print(json.dumps(comparison, indent=2))
        if not selected_candidate:
            if baseline_path.resolve() != MODEL_PATH.resolve():
                shutil.copy2(baseline_path, MODEL_PATH)
            METADATA_PATH.write_text(json.dumps(baseline, indent=2))
            print("Candidate did not improve the selected validation metric. Original checkpoint retained; no improvement is claimed.")
            return
        info = {"task": "detect", "architecture": f"YOLOv8{args.size}", "names": audit["names"],
                "dataset_id": DATASET_ID,
                "label_semantics": source_config.get("label_semantics", "supplied_names"),
                "class_name_note": source_config.get("class_name_note", "Names taken from the supplied dataset configuration."),
                "checkpoint_sha256": sha256(best), "dataset_signature": audit["signature"],
                "dataset_yaml": str(args.data.resolve()), "groups_file": str(args.groups.resolve()) if args.groups else None,
                "created_utc": datetime.now(timezone.utc).isoformat(), "imgsz": args.imgsz,
                "seed": args.seed, "epochs_requested": args.epochs, "batch": args.batch,
                "device": args.device, "freeze": args.freeze, "optimizer": "AdamW",
                "lr0": args.lr0, "cos_lr": True, "patience": args.patience,
                "initial_checkpoint_sha256": initial["checkpoint_sha256"] if args.initial_weights else None,
                "validation_map50_95": float(candidate.box.map), "validation_map50": float(candidate.box.map50),
                "recommended_confidence": candidate_point["confidence"],
                "validation_operating_point": candidate_point,
                "pretrained_source": "previous railway checkpoint (originally COCO)" if args.initial_weights else f"yolov8{args.size}.pt (COCO)", "run_dir": str(run),
                "ultralytics": __version__, "torch": torch.__version__, "python": platform.python_version(),
                "selection_split": "val", "test_evaluated": False}
        temporary = MODEL_PATH.with_suffix(".pt.tmp")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, temporary)
        temporary.replace(MODEL_PATH)
        METADATA_PATH.write_text(json.dumps(info, indent=2))
        print(f"Registered checkpoint: {MODEL_PATH}\nTraining curves and logs: {run}\nRun model.evaluate separately on the held-out test split.")
    except (ValueError, OSError, RuntimeError, ImportError, yaml.YAMLError) as error:
        parser.exit(1, f"Training stopped: {error}\n")


if __name__ == "__main__":
    main()
