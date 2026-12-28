"""Splits the traffic sign images into training, validation and test sets.
The split is already saved in splits/, so should NOT be run again.

NOT needed when the final system runs, just for creating (and documenting) the split.
What it does: keeps the official test set and divides the official training
images into 85% training and 15% validation, keeping each track (photos
of the same physical sign) together. No images are moved or changed.

Run from the project folder:
    python src/preprocessing/data_split.py data
("data" is the folder with the three unzipped GTSRB folders.)

Creates in splits/: train.csv, val.csv, test.csv, class_counts.csv and class_distribution.png
Needs: pip install pandas matplotlib
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SEED = 42
VAL_SHARE = 0.15


def read_csv(csv_path, image_dir, root):
    df = pd.read_csv(csv_path, sep=";")
    df["Path"] = [(image_dir / name).relative_to(root).as_posix() for name in df["Filename"]]
    return df


def main(root):
    # Training: one GT-xxxxx.csv per class folder
    train_csvs = sorted(root.rglob("GT-[0-9][0-9][0-9][0-9][0-9].csv"))
    test_csvs = sorted(root.rglob("GT-final_test.csv"))
    test_images = sorted(root.rglob("Final_Test/Images"))
    if not (train_csvs and test_csvs and test_images):
        sys.exit("Files not found. Unzip all three archives inside the folder you gave.")

    full = pd.concat([read_csv(p, p.parent, root) for p in train_csvs], ignore_index=True)
    test = read_csv(test_csvs[0], test_images[0], root)

    # File 00003_00012.ppm = track 3, frame 12 (track numbers repeat in every class)
    full["Track"] = full["Filename"].str.split("_").str[0]

    # Put 15% of the whole tracks of every class into validation
    is_val = pd.Series(False, index=full.index)
    for _, group in full.groupby("ClassId"):
        tracks = pd.Series(sorted(group["Track"].unique()))
        n_val = max(1, round(len(tracks) * VAL_SHARE))
        chosen = tracks.sample(n=n_val, random_state=SEED)
        is_val[group.index[group["Track"].isin(chosen)]] = True

    train, val = full[~is_val], full[is_val]

    out = Path("splits")
    out.mkdir(exist_ok=True)
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df.to_csv(out / f"{name}.csv", index=False)

    counts = pd.DataFrame({
        name: df["ClassId"].value_counts() for name, df in
        [("train", train), ("val", val), ("test", test)]
    }).fillna(0).astype(int).sort_index()
    counts.to_csv(out / "class_counts.csv", index_label="ClassId")

    counts.plot.bar(stacked=True, figsize=(14, 5))
    plt.xlabel("Class")
    plt.ylabel("Images")
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)

    print(f"Classes:    {full['ClassId'].nunique()}")
    print(f"Train:      {len(train)}")
    print(f"Validation: {len(val)}")
    print(f"Test:       {len(test)}")
    print(f"Image width:  {full['Width'].min()} to {full['Width'].max()}")
    print(f"Image height: {full['Height'].min()} to {full['Height'].max()}")
    print("Results saved in the 'splits' folder.")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
