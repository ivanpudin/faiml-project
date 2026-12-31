import sys

import joblib

from PySide6.QtWidgets import QApplication

import ui
from models import CustomCNN

import numpy as np

import torch
from torchvision import transforms

from pathlib import Path
from PIL import Image

CLASS_NAMES = [
    "20 km/h speed limit",
    "30 km/h speed limit",
    "50 km/h speed limit",
    "60 km/h speed limit",
    "70 km/h speed limit",
    "80 km/h speed limit",
    "End of 80 km/h zone",
    "100 km/h speed limit",
    "120 km/h speed limit",
    "Overtaking forbidden",
    "Overtaking forbidden for heavy trucks (>3.5t)",
    "Priority at upcoming junction",
    "Main priority road",
    "Give way / Yield",
    "Full stop required",
    "All vehicles forbidden",
    "Heavy trucks (>3.5t) forbidden",
    "Do not enter",
    "General danger warning",
    "Sharp left bend ahead",
    "Sharp right bend ahead",
    "Winding road / double bend",
    "Uneven or bumpy surface",
    "Slippery surface warning",
    "Road narrows from the right",
    "Construction / roadworks",
    "Traffic lights ahead",
    "Pedestrian crossing warning",
    "Children / school zone crossing",
    "Cyclist crossing warning",
    "Ice or snow hazard",
    "Wild animal crossing",
    "All speed and passing restrictions lifted",
    "Mandatory right turn ahead",
    "Mandatory left turn ahead",
    "Straight ahead only",
    "Straight ahead or right turn only",
    "Straight ahead or left turn only",
    "Pass on the right side",
    "Pass on the left side",
    "Mandatory roundabout",
    "End of no-overtaking zone",
    "End of heavy truck no-overtaking zone"
]


transform = transforms.Compose([
    # values are from preprocessing/dataset.py
    transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),

    # values from splits/stats.json
    transforms.Normalize(
        mean=[
          0.3554526575316721,
          0.3146156529243541,
          0.3325731663983617
        ],
        std=[
          0.269114117955738,
          0.25241164925713844,
          0.2622198911281912
        ]),
])

def classify(model, image_path):
    with Image.open(Path(image_path)) as img:
        rgb_image = img.convert("RGB")

    if isinstance(model, torch.nn.Module):
        device = next(model.parameters()).device
        tensor = transform(rgb_image).unsqueeze(0).to(device)
        model.eval()

        with torch.inference_mode():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        pred_id = int(probs.argmax().item())
        confidence = probs[pred_id].item() * 100

    else:
        resized = rgb_image.resize((32, 32), resample=Image.Resampling.BILINEAR)
        features = np.asarray(resized).flatten().reshape(1, -1)
        probs = model.predict_proba(features)[0]

        best_idx = int(np.argmax(probs))
        pred_id = int(model.classes_[best_idx])
        confidence = float(probs[best_idx]) * 100

    label = CLASS_NAMES[pred_id] if 0 <= pred_id < len(CLASS_NAMES) else f"Class {pred_id}"
    return f"{label}\n\nConfidence: {confidence:.2f}%"



if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_root = Path(__file__).resolve().parent.parent
    models = {"CustomCNN": CustomCNN()}

    cnn_weight_path = project_root / "cnn.pth"
    cnn_state_dict = torch.load(cnn_weight_path, map_location=device, weights_only=True)
    models["CustomCNN"].load_state_dict(cnn_state_dict)
    models["CustomCNN"].to(device)
    models["CustomCNN"].eval()

    rf_weight_path = project_root / "rf.joblib"
    if rf_weight_path.exists():
        models["RandomForest"] = joblib.load(rf_weight_path)

    app = QApplication([])
    window = ui.ProjectUI(models, classify)
    window.show()
    sys.exit(app.exec())
