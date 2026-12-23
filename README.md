# RailGuard

Railway surface defect detection and human inspection review, built with YOLOv8s, MobileNetV3-small, Streamlit and SQLite.

Upload a railway photograph to locate suspected **spalling**, **wheel burn** and **squat** defects. Save the annotated result, review each detection and export an inspection report. A separate image classifier provides a cautious condition screening result when the detector returns no box above the chosen threshold.

## Run locally

Use **Python 3.11** in a fresh virtual environment. Both final trained checkpoints are included, so the application can run without downloading the training datasets or training again.

```bash
git clone https://github.com/SinghDevansh-2006/RailGuard.git
cd RailGuard
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. Open the local URL printed by Streamlit. The first saved inspection creates `storage/railguard.db` on your computer.

## Application

| Page | Function |
|---|---|
| Home | Landing page, quick inspection form and recent activity |
| Inspect | Upload JPEG/PNG photos, select a confidence threshold and run or save an inspection |
| Records | Search saved inspections, view annotated results and download PNG, CSV and PDF reports |
| Review | Confirm or reject individual detections, request further inspection and save review notes |
| Analytics | Explore saved inspection counts and trends, then expand model details for measured evaluation results |

Uploads support up to 20 images per batch, 15 MB and 20 megapixels per image. The detector defaults to confidence **0.30**. Review decisions persist in SQLite.

## Final models and measured results

| Model | Task | Validation | Test |
|---|---|---|---|
| YOLOv8s | Three-class bounding-box detection | **74.18% mAP@50**, 34.41% mAP@50–95 | **74.01% mAP@50**, 36.57% mAP@50–95 |
| MobileNetV3-small features + linear head | Defective/non-defective image screening | **75.81% top-1 accuracy** | **72.73% top-1 accuracy** on 55 images |

The saved validation and test files identify the exact detector checkpoint and prepared dataset signature. The UI displays a report only when both identifiers match. The included YOLOv8s checkpoint is `model/best.pt`. The optional screening checkpoint is `model/health.pt`.

When YOLO returns zero above-threshold boxes, MobileNet can return **Healthy-looking**, **Defect suspected; type not localized** or **Inconclusive; review required**. Screening uses its own 0.80 score cutoff. All predictions require human interpretation.

See the [model card](docs/MODEL_CARD.md) for the metrics, training recipe and evidence limits. The small external-image challenge showed weak transfer to different imagery. This repository presents an academic visual inspection prototype.

## Datasets

- **RSD-YOLO v1.0.0** supplies 4,020 defect images and existing YOLO annotations for spalling, wheel burn and squat. After grouping detected visually similar images, the split contains **3,231 training / 392 validation / 397 test** photos. See the [dataset report](docs/DATASET_REPORT.md) and [publisher release](https://github.com/camellia6497/RSD-YOLO-Dataset/releases/tag/v1.0.0).
- **Railway Track Fault Detection Resized v2** supplies 384 image-level Defective / Non defective labels. The grouped split contains **267 training / 62 validation / 55 test** photos. See the [screening report](docs/HEALTH_SCREENING.md) and [Kaggle source](https://www.kaggle.com/datasets/gpiosenka/railway-track-fault-detection-resized-224-x-224).

The dataset profiles retain source links, label definitions and archive checksums. Download full datasets from their publishers if you wish to reproduce training or evaluation. Preparation commands are in the [training guide](docs/TRAINING.md).

## Project structure

```text
app.py                         Streamlit pages and inspection workflow
config.py                      Model/storage paths and upload limits
assets/                        Final UI styling and attributed site photography
model/                         Training, preparation, prediction and both checkpoints
utils/                         SQLite, report generation, UI helpers and analytics
model/*_metrics.json            Matching validation and test results
evidence/                      Final training logs and aggregate evaluation plots
tests/                         Software and workflow checks
docs/                          Model card, data provenance and training guide
RailGuard_Recovery.ipynb        Optional separate GPU experiment against the final baseline
RailGuard_Healthy_Screening.ipynb  Optional screening reproduction
notebooks/                     Historical nano Colab workflow
```

The original detector was YOLOv8n. The final accepted model is YOLOv8s, trained in frozen-backbone and full-fine-tuning phases. The historical nano notebook records the earlier experiment. Use the training guide to understand the final recipe.

## Software checks

Run tests in disposable storage from the repository root. The test fixture deliberately isolates model availability from the packaged real checkpoints.

```bash
python -m pip install -r requirements-dev.txt
RAILGUARD_DATA_DIR=.test-storage python -m pytest -q
```

## GitHub and hosting

A GitHub clone runs locally with the included models. Hosting a live demo is optional. Streamlit Community Cloud can deploy the repository with `app.py` as the entry point and Python 3.11. A public demo should use disposable example photos and a separate storage directory. The application currently shares a local SQLite database between sessions; authentication and durable storage need separate design for a multi-user service.

For a self-hosted demo, override the local server binding with `python -m streamlit run app.py --server.address 0.0.0.0`. A host may also need system libraries for OpenCV. Complete a clean-host smoke test before sharing a live demo link.

## Acknowledgments

Ultralytics supplies YOLOv8 and its training engine. PyTorch/torchvision supply MobileNetV3-small. Dataset publishers supply the training annotations, and Unsplash supplies the decorative site photography. Source and license notices are collected in [third-party notices](docs/THIRD_PARTY.md) and [asset attribution](assets/README.md).
