# Healthy-looking image screening

## What is implemented

The final YOLOv8s detector and its three source classes remain. A separate lightweight binary CNN now screens an image when the detector returns no boxes above the chosen threshold. It uses publisher-labeled Defective / Non defective examples; it does not infer healthy from an empty detection result. Detection boxes take precedence. The output can be Healthy-looking (image screening), Defect suspected; type not localized, or Inconclusive; review required. A fixed 0.80 softmax score threshold is used for either confident condition. Scores are not calibrated probabilities of track safety.

The completed classifier is included as model/health.pt with matching health_metadata.json. It uses MobileNetV3-small ImageNet features, frozen during training, and a trained linear two-class head. This additional classifier is justified by the user's request for a healthy/non-defective output. It is not a fourth YOLO bounding-box category and does not add new fine-grained defect types. CNN features plus a classification head connect more directly to the supplied classification notebook, while pretrained MobileNet/PyTorch remain explicit extensions.

## Data and actual checks

Source: gpiosenka's resized Railway Track Fault Detection dataset, Kaggle version 2, 384 images: 192 Defective and 192 Non defective. rails.csv provides the class mapping and labels. Source labels and image bytes remain unchanged. Download details and SHA256 are pinned in dataset/health_source.json. The catalog declares CC BY-SA 4.0; credit the Kaggle publisher and original data authors Salman Ibne Eunus and collaborators. No fabricated healthy images or pseudo-labels were used.

Original split files include related capture times. Preparation groups same-minute filenames and dHash distance <=3 connected components before assigning new class-balanced splits. Train: 267 images; validation: 62; test: 55. Split assignment seed was chosen using class-count balance only. The linear head was selected by validation cross entropy after 35 optimization steps/epochs with early stopping; the ImageNet backbone was frozen. Test images were not used for checkpoint selection.

Binary top-one validation accuracy: 75.81%. Binary top-one test accuracy: 72.73% on 55 images. At the conservative 0.80 healthy-score threshold, seven of 25 non-defective test images received a healthy call, and zero of 30 defective test images did. Other images can be inconclusive or classified defective. These small-sample results are not evidence of zero future error.

A separate cross-source challenge used all 187 RSD-YOLO validation images with annotated defects but no box above the current UI default 0.40. Screening returned 186 defect-suspected and one inconclusive, with zero healthy calls. This was an additional validation diagnostic, not new independent test accuracy, and did not change the trained classifier. Do not combine this with the defect detector's mAP or claim that binary accuracy improved box detection.

## Important evidence limits

All source Non defective photographs share the same capture date. Minute buckets and visual-similarity groups are heuristic; true site/recording independence and generalization across healthy locations remain unverified. The source class is a visible image condition, not an engineering safety assessment. Objects outside the training domain, obscured or internal defects and unusual lighting may produce wrong or overconfident results. The UI therefore says Healthy-looking, and never certifies safe track. No additional named defect categories were invented.

## Application behavior and persistence

The existing pages, navigation, styling and photographs remain. The upload result's existing status message includes the condition, and the existing no-detections result box shows the screening label and score. History, CSV and PDF retain the condition and screening-model hash. SQLite is migrated non-destructively with an optional JSON column. Old records remain readable. The screening model never creates fake bounding boxes and never overrides a detected defect.

If screening weights are missing or invalid, the app explicitly leaves health unassessed. Both model/health.pt and model/health_metadata.json must be kept when copying or packaging the application.

## Reproducing

Run `python -m model.train_health --archive /path/to/healthy-rtfd-v2.zip` from the updated application. It downloads ImageNet initialization on first execution and trains a linear head locally; no full detector retraining is required. The exact source download URL is in dataset/health_source.json. Run the supplied healthy-screening notebook for the same commands. The large raw dataset and pretrained cache are not bundled in the application ZIP; the trained screening weights and metadata are included.
