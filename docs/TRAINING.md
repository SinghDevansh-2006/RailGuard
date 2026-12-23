# Training and evaluation

## Prepare the detector dataset

Download the pinned [RSD-YOLO release archive](https://github.com/camellia6497/RSD-YOLO-Dataset/releases/download/v1.0.0/RSD-YOLO-Dataset-v1.0.zip). The checksum and label mapping are in dataset/source.json. From the repository root, run:

```bash
python -m model.prepare_rsd --archive /path/to/RSD-YOLO-Dataset-v1.0.zip
```

This creates dataset/rsd_yolo/data.yaml and the audit/manifest. A full copy of the raw dataset is unnecessary to use the app's included trained weights.

## Recorded final training recipe

The accepted model started from COCO-pretrained YOLOv8s. A frozen-backbone phase ran for 8 epochs at image size 416, batch 4 and learning rate 0.001. A second phase loaded that phase's best railway checkpoint and fine-tuned for 32 epochs at learning rate 0.0003 with the backbone unfrozen. Both phases used AdamW. The selected checkpoint and dataset signature are in model/metadata.json, and final second-phase logs are in evidence/training.

To run a separate experiment after preparing data, open RailGuard_Recovery.ipynb from the repository root. Its code cell executes RECOVER_ON_GPU.py. This requires a usable CUDA or MPS GPU, preserves a baseline under experiments/recovery and can take hours. It uses the included final model as the baseline for a new experiment. It installs a candidate only after validation mAP@50 and macro F1 improve by the configured amounts.

This new experiment is compared against the included final checkpoint. The original historical 61.18% nano baseline is documented in the model card and improvement.json.

## Benchmark a matching checkpoint

```bash
python -m model.evaluate --split val --device cpu --batch 4
# Run after finalizing model and inference choices.
python -m model.evaluate --split test --device cpu --batch 4
```

Use `--device mps` on an available Apple GPU or `--device 0` for CUDA. A benchmark validates the prepared dataset signature before evaluating. Running evaluation creates reports under runs/ and may update the paired metrics and metadata under model/. Preserve the shipped checkpoint and reports when experimenting.

## Screening reproduction

The separate Kaggle release is pinned in dataset/health_source.json. With its archive downloaded:

```bash
python -m model.train_health --archive /path/to/healthy-rtfd-v2.zip
```

The code downloads ImageNet initialization if needed, freezes MobileNet features, computes features and trains only a binary linear head. This command writes screening weights and matching metadata. RailGuard_Healthy_Screening.ipynb exposes the same optional workflow, with retraining disabled by default.

## Historical Colab notebook

notebooks/Historical_Nano_Colab.ipynb documents the earlier 640-pixel YOLOv8n fine-tuning experiment, including Colab uploads and Drive storage. It requires a matching nano baseline archive. The included final YOLOv8s checkpoint has a different architecture and input size, so it fails that notebook's baseline compatibility check. Use the final recovery recipe above for subsequent small-model experiments.
