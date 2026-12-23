"""Evaluate the registered checkpoint with an explicitly selected held-out split."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from config import ROOT, MODEL_DIR, DATASET_YAML, METADATA_PATH
from model.dataset import audit_dataset
from model.predict import load_detector
from model.train import resolved_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET_YAML)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch size must be positive.")
    try:
        detector, info = load_detector()
        audit = audit_dataset(args.data, args.groups)
        if not audit["passed"] or audit["signature"] != info["dataset_signature"]:
            raise ValueError("Dataset audit failed or data differs from the training manifest. Restore the original split and labels.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        run = ROOT / "runs" / f"{args.split}-{stamp}"
        run.mkdir(parents=True)
        data = resolved_yaml(args.data, run / "resolved-data.yaml")
        metrics = detector.val(data=str(data), split=args.split, imgsz=info["imgsz"], batch=args.batch,
                               device=args.device, workers=0, plots=True, project=str(run), name="evaluation")
        per_class = []
        evaluated = {int(c): i for i, c in enumerate(metrics.box.ap_class_index)}
        for index, name in enumerate(info["names"]):
            row = {"category": name, "objects": audit["splits"][args.split]["objects_per_class"][name],
                   "precision": None, "recall": None, "map50": None, "map50_95": None}
            if index in evaluated:
                p, r, ap50, ap = metrics.box.class_result(evaluated[index])
                row.update(precision=float(p), recall=float(r), map50=float(ap50), map50_95=float(ap))
            per_class.append(row)
        result = {"split": args.split, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "dataset_id": info["dataset_id"],
                  "checkpoint_sha256": info["checkpoint_sha256"], "dataset_signature": audit["signature"],
                  "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                  "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
                  "per_class": per_class, "speed_ms_per_image": {k: float(v) for k, v in metrics.speed.items()},
                  "device": args.device, "imgsz": info["imgsz"], "batch": args.batch,
                  "plots_dir": str(metrics.save_dir),
                  "note": "P/R use Ultralytics F1 operating point; inference slider is separate. Timing excludes UI and storage."}
        (run / "metrics.json").write_text(json.dumps(result, indent=2))
        (MODEL_DIR / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2))
        if args.split == "test":
            info["test_evaluated"] = True
            info["test_evaluated_utc"] = result["timestamp_utc"]
            METADATA_PATH.write_text(json.dumps(info, indent=2))
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Evaluation stopped: {error}\n")


if __name__ == "__main__":
    main()
