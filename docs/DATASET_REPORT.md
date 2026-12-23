# Dataset evidence and preparation

## Verified source

RSD-YOLO v1.0.0 release asset `RSD-YOLO-Dataset-v1.0.zip` was downloaded and fully inspected. The source checksum, byte count and links are pinned in `dataset/source.json`. The actual archive data.yaml supplies `names: [spalling, wheel burn, squat]`, matching the repository YAML and class table. No labels were assigned by RailGuard. The source classes.txt is empty. Publisher metadata is retained verbatim in `dataset/publisher/`.

The archive contains 4,020 JPG images and 4,020 valid matching YOLO annotations, one box per image, with class totals 1,104 spalling, 962 wheel burn and 1,954 squat. Images decode successfully and boxes have valid normalized coordinates. The published split has 3,216 train, 402 validation and 402 test images. Its hard-coded `/root/later-data/` paths are replaced locally.

## Split adjustment fixed before model training

The source audit found no exact duplicate images, 50 possible near-duplicate pairs (dHash distance <=3), including 16 pairs across published splits. Connected visual-similarity components are placed entirely in their majority original split. Ties use train, then validation, then test. This rule uses no model predictions or test metrics. It moves 16 images and retains all images/label bytes. Original split placement and hashes are recorded in the generated manifest.

| Prepared split | Images | Spalling | Wheel burn | Squat |
|---|---:|---:|---:|---:|
| train | 3231 | 890 | 776 | 1565 |
| val | 392 | 101 | 97 | 194 |
| test | 397 | 113 | 89 | 195 |

The prepared full audit passes with no detected cross-split exact/near matches at the configured threshold. Run preparation again in Colab to reproduce and verify the prepared signature. `docs/DATASET_AUDIT.json` records the local full-data check; the large image dataset is not bundled in the application ZIP.

## Limitations

These groups describe pixel similarity, not original recording IDs. True video/site provenance and the precise upstream Roboflow version are absent. Hashing can miss rotated, cropped or otherwise transformed duplicates and can group different similar images. Complete sequence/site independence is not established. Report this when presenting final metrics, and do not describe this as a verified independent railway field trial.

Source images include rotations/augmentation. There are no verified healthy negative images; a lack of predictions cannot certify healthy track. Labels are used as published and are not independently certified by rail engineers. The three categories represent surface defects, not every crack type, internal defect or physical severity. Do not infer severity from confidence or box size.

Publisher declares CC BY 4.0. Credit the repository and its release; preserve source attribution. The source ZIP remains unchanged. RailGuard modifies preparation paths, generated filenames and split placement only.

The accepted checkpoint and matching validation/test reports are included under model/. See MODEL_CARD.md for measured results and benchmark limitations.
