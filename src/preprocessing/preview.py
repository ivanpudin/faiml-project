"""NOT needed for the final system. Only for checking how the transformed images
look, and for a figure in the report.

Saves a picture of the preprocessing steps: splits/preprocessing_preview.png
It shows 4 signs from different classes. Normalization is not shown.

Run from the project folder (after data_split.py, no input needed):
    python src/preprocessing/preview.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from dataset import AUGMENT, DATA_DIR, SPLIT_DIR, load_image, read_split

rows = read_split("train").sample(4, random_state=1)
titles = ["Original", "Cropped", "Resized 32x32", "Augmented 1", "Augmented 2", "Augmented 3"]
figure, axes = plt.subplots(len(rows), len(titles), figsize=(12, 8))

for line, (_, row) in zip(axes, rows.iterrows()):
    original = Image.open(DATA_DIR / row["Path"]).convert("RGB")
    cropped = original.crop((row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"], row["Roi.Y2"]))
    small = load_image(row)
    for axis, image, title in zip(line, [original, cropped, small] + [AUGMENT(small) for _ in range(3)], titles):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(title)
        axis.axis("off")

plt.tight_layout()
plt.savefig(SPLIT_DIR / "preprocessing_preview.png", dpi=150)
print("Saved splits/preprocessing_preview.png")
