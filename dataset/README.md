# Dataset provenance

Use the included final checkpoints to run the application. For training or evaluation, download data directly from the publishers.

## Detector

[RSD-YOLO v1.0.0](https://github.com/camellia6497/RSD-YOLO-Dataset/releases/tag/v1.0.0) supplies 4,020 photos with YOLO boxes and names in the order spalling, wheel burn, squat. The release archive is RSD-YOLO-Dataset-v1.0.zip. Its SHA-256 is 64163ac9b276576c9f27656774257bf95c5f4cbfc9c38e264cd031aa3b1c4415.

Run `python -m model.prepare_rsd --archive /path/to/RSD-YOLO-Dataset-v1.0.zip`. Preparation retains all images and labels, converts dataset paths and groups detected similar images across splits. The prepared image counts are 3,231 train, 392 validation and 397 test. The original publisher metadata is retained in publisher/ for attribution.

## Screening

[Railway Track Fault Detection Resized v2](https://www.kaggle.com/datasets/gpiosenka/railway-track-fault-detection-resized-224-x-224) supplies 384 Defective / Non defective images. The grouped split counts are 267/62/55. The checksum and source mapping are in health_source.json.

See ../docs/TRAINING.md for reproduction, ../docs/DATASET_REPORT.md for the detector audit and ../docs/HEALTH_SCREENING.md for screening evidence and source limitations.
