import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
DEVICE = "cpu"

_norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    _norm,
])


class ObjectDetector(nn.Module):
    """Colab'deki egitim notebook'uyla birebir ayni mimari."""

    def __init__(self, base, num_classes):
        super().__init__()
        self.base = base
        n = base.fc.in_features
        self.base.fc = nn.Identity()
        self.regressor = nn.Sequential(
            nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(n, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, num_classes))

    def forward(self, x):
        f = self.base(x)
        return self.regressor(f), self.classifier(f)


def load_model():
    with open(MODEL_DIR / "lb.pickle", "rb") as f:
        encoder = pickle.load(f)
    model = ObjectDetector(models.resnet50(weights=None), len(encoder.classes_))
    state = torch.load(MODEL_DIR / "detector.pth", map_location=DEVICE)
    model.load_state_dict(state)
    return model.to(DEVICE).eval(), encoder


def predict(model, encoder, image: Image.Image):
    x = _preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        _, logits = model(x)
    prob = F.softmax(logits, dim=1)[0]
    idx = int(prob.argmax())
    return str(encoder.classes_[idx]), float(prob[idx])
