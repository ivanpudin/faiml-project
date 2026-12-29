import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from preprocessing.dataset import load_image, read_split



# images are passed as flattened rows
def load_data(split):
    rows = read_split(split)
    X = []

    for _, row in rows.iterrows():
        image = np.array(load_image(row))
        X.append(image.flatten())

    return np.array(X), rows["ClassId"]


X_train, y_train = load_data("train")
X_val, y_val = load_data("val")

rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred_train = rf.predict(X_train)
y_pred_val = rf.predict(X_val)

print("Train accuracy:", accuracy_score(y_train, y_pred_train))
print("Validation accuracy:", accuracy_score(y_val, y_pred_val))

joblib.dump(rf, "rf.joblib")
