# Final model card

## Intended use

An academic assistant for human review of visible surface defects in railway photographs. The current detector supports spalling, wheel burn and squat. Its output includes a category, a confidence score and a bounding box. Image screening can also suggest a visually healthy appearance or uncertainty.

Internal rail integrity, physical severity and safety clearance require additional inspection evidence. Original capture/site IDs are absent from the training releases. Similarity grouping reduces detected overlap while leaving full site independence unverified.

## Accepted detector

- Architecture YOLOv8s with three output categories.
- Initialization COCO-pretrained YOLOv8s.
- First phase 8 epochs, input 416, batch 4, first 10 backbone blocks frozen, learning rate 0.001.
- Second phase 32 epochs, input 416, batch 4, backbone trainable, learning rate 0.0003, AdamW, cosine schedule, seed 42 and patience 8.
- Hardware in the recorded final run Apple GPU through MPS.
- Selection used validation. The candidate beat the YOLOv8n baseline by more than 3 points of mAP@50 and at least 3 points of macro F1.
- Baseline validation mAP@50 61.18%. Accepted validation mAP@50 74.18%.
- Recommended confidence 0.30, selected from supported thresholds using validation macro F1.
- Checkpoint SHA-256 `4b7a36b03c4421fc5d5670f1f6b6eef5e4933e6add5fb0baeb9985c6d193dd90`.

| Metric | Validation, 392 images | Test, 397 images |
|---|---:|---:|
| mAP@50 | 74.18% | 74.01% |
| mAP@50–95 | 34.41% | 36.57% |
| Precision | 71.82% | 73.55% |
| Recall | 73.46% | 69.36% |

The test split had been evaluated in earlier project iterations and was benchmarked again after model selection. Precision and recall above use the Ultralytics evaluation operating point. UI threshold changes have their own precision/recall tradeoff.

Test AP@50 is 75.37% for spalling, 80.18% for wheel burn and 66.48% for squat. The source contains one annotated object per image and zero verified healthy negative images. The observed benchmark cannot establish false-alarm performance on healthy track at new locations.

## Optional image classifier

MobileNetV3-small ImageNet features are frozen. A linear head maps 576 normalized pooled features into two logits. Only the head's 1,154 parameters are optimized. Training selected the lowest validation cross-entropy, reaching its best state at epoch 15 and stopping at epoch 35. The source has 384 images, with split counts 267/62/55.

Validation top-1 accuracy is 75.81%, and test accuracy is 72.73%. The application's conservative decision cutoff is 0.80. On the small test set, seven of 25 non-defective images received a healthy-looking call and zero of 30 defective images received one. Those counts are limited-sample observations. All source non-defective photos share one capture date. The model's softmax scores are uncalibrated.

YOLO boxes take precedence. Screening runs after the detector returns zero boxes above the selected threshold. Its outcome is stored with the model hash in the inspection record.

## Generalization and rejected experiments

At confidence 0.30, the accepted model matched the source category on 1 of 18 exploratory reference photos, returned another category on 4 and returned zero boxes on 13. These are caption comparisons without independent box ground truth. They cannot establish external mAP. See EXTERNAL_IMAGE_AUDIT.md for the full protocol.

A nine-class candidate was investigated later. Its 78.46% RSD validation mAP@50 measured the original three categories. Class-level and external acceptance checks failed. Crack-source review also found repeated or augmented scenes across splits and ambiguous annotation semantics. That candidate was rejected. Both deployed weights in this repository remain the accepted three-class detector and binary screening classifier.

## Reproducibility

Machine-specific paths in the published metadata and experiment settings were converted to repository-relative paths. Weights, identifiers, metric values and training records were preserved. The original run used Python 3.14.6, torch 2.15.0 and Ultralytics 8.3.221. The supplied installation pins torch 2.8.0 and torchvision 0.23.0 for Python 3.11-compatible inference. Exact scores and training trajectories can vary with hardware and runtime versions.
