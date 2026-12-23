# Third-party notices

- Ultralytics YOLOv8 supplies the detector architecture, COCO-pretrained initialization and training/inference library. Ultralytics publishes AGPL-3.0 and enterprise licensing terms. See https://github.com/ultralytics/ultralytics and https://www.ultralytics.com/license.
- PyTorch and torchvision supply the tensor runtime, MobileNetV3-small architecture and ImageNet-pretrained weights. See https://github.com/pytorch/pytorch and https://github.com/pytorch/vision for their source and license notices.
- RSD-YOLO v1.0.0 supplies the three detection classes and training annotations. The publisher declares CC BY 4.0 and a Roboflow origin. See https://github.com/camellia6497/RSD-YOLO-Dataset, dataset/source.json and the retained publisher notices. Preparation changes paths, filenames and split placement.
- The screening source is gpiosenka's Railway Track Fault Detection Resized v2, with original data credited to Salman Ibne Eunus and collaborators. Its catalog declares CC BY-SA 4.0. The source and checksum are retained in dataset/health_source.json.
- Decorative railway photos come from Unsplash. Their image URLs and attribution are retained in assets/README.md.
- Reference photos discussed in EXTERNAL_IMAGE_AUDIT.md were used for local evaluation. Their original publishers retain the image rights. The source photos are omitted from this repository.

The final detector and screening checkpoints are included so the application can run after cloning. Each checkpoint has matching metadata and a SHA-256 identifier. Dependency, dataset, model and image attribution remains with the respective authors.
