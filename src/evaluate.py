import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from torch.utils.data import DataLoader
from models import CustomCNN
from preprocessing.dataset import SignDataset, load_image, read_split



rows = read_split("test")
y_test = rows["ClassId"]

model = CustomCNN()
model.load_state_dict(torch.load("cnn.pth"))
model.eval()

test_loader = DataLoader(SignDataset("test"), batch_size=64)
y_pred_cnn = []

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        y_pred_cnn.extend(predicted.tolist())

X_test = []

for _, row in rows.iterrows():
    image = np.array(load_image(row))
    X_test.append(image.flatten())

rf = joblib.load("rf.joblib")
y_pred_rf = rf.predict(np.array(X_test))

predictions = {"CNN": y_pred_cnn, "Random Forest": y_pred_rf}

for name, y_pred in predictions.items():
    print(name)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=3))

    fig, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, include_values=False, cmap="Blues", ax=ax, normalize="true", xticks_rotation="vertical")
    plt.title(f"Confusion Matrix ({name})")
    plt.savefig(f"confusion_matrix_{name}.png", bbox_inches="tight")
