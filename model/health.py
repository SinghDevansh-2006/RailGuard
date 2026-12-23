"""Optional image-level screening; defect boxes take priority over this classifier."""
import json
from functools import lru_cache
from pathlib import Path
from config import MODEL_DIR
from model.predict import sha256


def build_classifier(weights=None):
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v3_small
    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = mobilenet_v3_small(weights=weights).features
            self.head = nn.Linear(576, 2)
        def forward(self, x):
            x = self.features(x).mean(dim=(2, 3))
            return self.head(torch.nn.functional.normalize(x, dim=1))
    return Classifier()


def transform_image():
    from torchvision import transforms
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@lru_cache(maxsize=2)
def load_screening(model_hash, folder):
    import torch
    folder = Path(folder)
    if sha256(folder / 'health.pt') != model_hash:
        raise ValueError('Screening checkpoint checksum mismatch.')
    model = build_classifier()
    model.load_state_dict(torch.load(folder / 'health.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model


def screen(image, detections, folder=MODEL_DIR):
    if detections:
        return {'label': 'Defect detected', 'confidence': None, 'model_hash': None}
    folder = Path(folder)
    if not (folder / 'health.pt').is_file() or not (folder / 'health_metadata.json').is_file():
        return {'label': 'No detected defect; health unassessed', 'confidence': None, 'model_hash': None}
    import torch
    info = json.loads((folder / 'health_metadata.json').read_text())
    if info.get('names') != ['Defective', 'Non defective']:
        raise ValueError('Screening class mapping is invalid.')
    model = load_screening(info['checkpoint_sha256'], str(folder))
    with torch.inference_mode():
        probabilities = model(transform_image()(image).unsqueeze(0)).softmax(1)[0]
    index = int(probabilities.argmax()); confidence = float(probabilities[index])
    if confidence < info['decision_threshold']:
        label = 'Inconclusive; review required'
    elif index == 1:
        label = 'Healthy-looking (image screening)'
    else:
        label = 'Defect suspected; type not localized'
    return {'label': label, 'confidence': confidence, 'model_hash': info['checkpoint_sha256'],
            'source_class': info['names'][index], 'note': 'Image-level screening only; does not certify track safety.'}
