"""Image preprocessing for the traffic sign dataset.

What it does: crops each image to the sign, resizes it to 32x32, augments
training images in memory (adds random rotation ±15°, shift 10%, zoom 90–110%, random brightness and contrast ±30%) and normalizes all images.

Run once, after data_split.py, from the project folder:
    python src/preprocessing/dataset.py
This calculates the mean, std and class weights from the training images and
saves them to splits/stats.json.

Use in training code inside src:
    from torch.utils.data import DataLoader
    from preprocessing.dataset import SignDataset
    loader = DataLoader(SignDataset("train"), batch_size=64, shuffle=True)
Use "val" or "test" (without shuffle) for the other sets.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "data"
SPLIT_DIR = PROJECT / "splits"
STATS_FILE = SPLIT_DIR / "stats.json"
SIZE = 32
NUM_CLASSES = 43

# Random changes, used on training images only. No flips.
AUGMENT = transforms.Compose([
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
])


def read_split(name):
    """name is 'train', 'val' or 'test'."""
    return pd.read_csv(SPLIT_DIR / f"{name}.csv")


def resize(image):
    return image.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)


def load_image(row):
    """Open one image, crop to the sign, resize."""
    box = (row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"], row["Roi.Y2"])
    with Image.open(DATA_DIR / row["Path"]) as image:
        return resize(image.crop(box))


def compute_stats():
    """Mean, std and class weights, from the TRAINING set only."""
    train = read_split("train")
    pixels = np.stack([np.asarray(load_image(r)) for _, r in train.iterrows()]) / 255.0
    counts = train["ClassId"].value_counts().reindex(range(NUM_CLASSES))
    stats = {
        "mean": pixels.mean(axis=(0, 1, 2)).tolist(),
        "std": pixels.std(axis=(0, 1, 2)).tolist(),
        "class_weights": (len(train) / (NUM_CLASSES * counts)).tolist(),
    }
    STATS_FILE.write_text(json.dumps(stats, indent=2))
    return stats


class SignDataset(Dataset):
    """Gives (image tensor, class number). Augments the training split only."""

    def __init__(self, split):
        stats = json.loads(STATS_FILE.read_text())
        self.rows = read_split(split)
        self.augment = split == "train"
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(stats["mean"], stats["std"]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        image = load_image(row)
        if self.augment:
            image = AUGMENT(image)
        return self.normalize(image), int(row["ClassId"])


if __name__ == "__main__":
    stats = compute_stats()
    print("Mean:", np.round(stats["mean"], 3))
    print("Std: ", np.round(stats["std"], 3))
    image, label = SignDataset("train")[0]
    print("One training image:", tuple(image.shape), "class", label)
