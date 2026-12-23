# External image audit - 16 December 2026

## Result and decision

The accepted YOLOv8s checkpoint remains unchanged, at image size 416 and confidence 0.30. No tested inference variant demonstrated better results on the external photos. Do not claim this run fixed internet-image generalisation. The existing 74.01% test mAP50 measures the prepared RSD test split, not arbitrary internet images.

## External stress test

18 source-captioned photos: 9 squat, 5 wheel-burn and 4 spalling examples. At baseline settings, 1/18 had a predicted category matching the source caption; 4/18 returned other categories; 13/18 returned no boxes. These are image-level caption comparisons, not localisation accuracy or external mAP. Source defect terms can overlap and bounding-box ground truth is unavailable.

No 64-bit dHash match within distance 5 was found against the 4,020 prepared RSD images, including mirrored/180-degree variants. This does not prove complete independence from training/pretraining or exclude transformed duplicates. Images are from few sources, often old, low-resolution and tightly cropped. This is an exploratory stress test, not a representative sample of all internet imagery.

Both baseline and TTA416 matched the captioned category in 1/18 and returned no boxes in 13/18. Neither labelled these known-defect photos healthy. A separate gauge-corner-crack challenge returned no detections and Inconclusive; review required. That is an abstention, not successful crack detection.

## Validation-only inference comparisons

| Setting | mAP50 | mAP50-95 | Macro F1 | Selected confidence | CPU inference ms/image |
|---|---:|---:|---:|---:|---:|
| baseline416 | 74.18% | 34.41% | 72.59% | 0.30 | 73.1 |
| larger640 | 69.88% | 31.97% | 66.15% | 0.30 | 165.5 |
| larger832 | 53.73% | 21.28% | 57.20% | 0.25 | 252.3 |
| tta640 | 71.81% | 33.76% | 68.66% | 0.35 | 541.8 |
| tta416 | 75.11% | 35.58% | 72.61% | 0.45 | 355.5 |

The larger-input candidates were rejected for validation regression. TTA416 was the best eligible validation candidate but did not improve external caption matching, so was not installed. Timings were collected on CPU and some experiments overlapped; they are approximate, not an isolated hardware benchmark. No settings were tuned against the existing test set.

## What can add crack detection

The three documented detector classes remain spalling, wheel burn and squat. An unseen defect cannot be introduced by renaming a class. A replacement or expanded detector needs real annotations for the additional categories and another training/validation cycle. The existing UI uses model metadata and can retain its current layout.

The [RF100-VL railway subset](https://universe.roboflow.com/rf100-vl/l10ul502-6ann9-yumi) lists 1,493 images and explicitly includes Rail Crack, Rail Screw Break, Rail Surface Break, Splice Bar Missing Screw, Wood Crossties Break and e-Clip Break, plus component/visibility classes. It is a candidate for a broader detector, not an audited merged release. Do not automatically merge Rail Surface Break with spalling; check the actual annotation definitions. Do not use intact-component boxes to assert an entire photograph is healthy. Partially annotated images can incorrectly teach other visible defects as background when datasets are naively combined.

[Mendeley Railway crack dataset](https://data.mendeley.com/datasets/9ht2zvs795/1) explicitly describes cracked/non-cracked images with labels, but its actual archive and annotation format have not been verified here.

## Sources and per-image predictions

The photos were used locally for evaluation; copyrighted handbook and RailTechnology images are not redistributed in the application ZIP. No external photos were added to training.

- [RailCorp TMC 226 Rail Defects Handbook](https://standards.transport.nsw.gov.au/_entity/annotation/ab3d119d-a135-ed11-9db2-000d3ae019e0): figures 36-39, 41-44 and 75-79. Copyright RailCorp.
- [Dr Stuart Grassie, Railhead Damage](https://www.railtechnology.com/rm-raihead-damage/): section 5 spalling photographs. Copyright remains with the respective owners.
- [Wikimedia Rail squat](https://commons.wikimedia.org/wiki/File:Rail_squat.png): US DOT public-domain reference photograph.
- [Wikimedia Gauge Corner Cracking](https://commons.wikimedia.org/wiki/File:Gauge_Corner_Cracking.png): US DOT public-domain reference photograph.

| Photo | Source-captioned category | Baseline detections at 0.30 |
|---|---|---|
| handbook_fig36 | squat | None |
| handbook_fig37 | squat | spalling 0.52, spalling 0.47 |
| handbook_fig38 | squat | wheel burn 0.53 |
| handbook_fig39 | squat | None |
| handbook_fig41 | squat | None |
| handbook_fig42 | squat | None |
| handbook_fig43 | squat | None |
| handbook_fig44 | squat | None |
| handbook_fig75 | wheel burn | wheel burn 0.71 |
| handbook_fig76 | wheel burn | None |
| handbook_fig77 | wheel burn | None |
| handbook_fig78 | wheel burn | squat 0.63 |
| handbook_fig79 | wheel burn | None |
| railtech_spall2 | spalling | None |
| railtech_spall3 | spalling | None |
| railtech_spall4 | spalling | None |
| railtech_spall6 | spalling | squat 0.62 |
| commons_squat | squat | None |

## Package and interface

RailGuard.zip has been refreshed to contain the accepted YOLOv8s checkpoint and matching validation/test reports; its previous version still contained the older YOLOv8n checkpoint. The active installed model was already YOLOv8s and was not changed. UI source, layout, CSS and image assets were not edited. The model weights checksum is `4b7a36b03c4421fc5d5670f1f6b6eef5e4933e6add5fb0baeb9985c6d193dd90`.

Machine-readable evidence is in model/external_image_audit.json. Source captions are evidence about the reference image; they are not instructions for the application.

## Software verification

54 of 55 existing software tests passed in isolated storage using the Anaconda Python 3.14 environment. The populated Analytics page test failed with a dependency compatibility error: `_TypedDictMeta.__new__() got an unexpected keyword argument closed`. It also reproduced when running the UI tests alone without the temporary PDF dependencies. No UI/application source was changed in this audit. This result does not certify every UI function in that Python environment. The ZIP checkpoint SHA256 and matching test report were verified; current UI source/assets hashes match the pre-audit snapshot.
