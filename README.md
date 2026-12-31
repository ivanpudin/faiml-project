# Traffic Sign Recognition System
## Data and preprocessing 

**Dataset:** German Traffic Sign Recognition Benchmark (GTSRB), 43 classes. The images are not stored in this repository.

### Setup
1. Download from the [official page](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html):
   `GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip`
2. Extract each zip into `data/`, keeping the folder names:
   ```
   data/
     GTSRB_Final_Test_GT/
     GTSRB_Final_Test_Images/
     GTSRB_Final_Training_Images/
   ```
3. From the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate.bat
   pip install torch torchvision pillow numpy pandas matplotlib scikit-learn PySide6
   ```
   In PowerShell, activate with `.venv\Scripts\Activate.ps1`.

### Split
| Set | File | Images |
|---|---|---|
| Training | `splits/train.csv` | 33,359 |
| Validation | `splits/val.csv` | 5,850 |
| Test (official) | `splits/test.csv` | 12,630 |

Training and validation were split once, by whole tracks within each class (about 85/15, seed 42).
**Do not run `data_split.py` again.** Use the test set only for final evaluation.

### Preprocessing
Crop to the sign (ROI), resize to 32x32, normalize with the training mean and std (`splits/stats.json`).
Training images are also randomly rotated, shifted, zoomed and changed in brightness and contrast. No flips.

### Usage (code inside `src`)
```python
from torch.utils.data import DataLoader
from preprocessing.dataset import SignDataset

train_loader = DataLoader(SignDataset("train"), batch_size=64, shuffle=True)
val_loader = DataLoader(SignDataset("val"), batch_size=64)
```
For a traditional model, use `read_split` and `load_image` from the same file.

## Models and results

Both models use the same data split and were evaluated once on the official test set (`GTSRB_Final_Test_Images.zip`, 12,630 images).

| | CNN | Random Forest |
|---|---|---|
| Accuracy | 96.4% | 80.6% |
| Macro precision | 0.951 | 0.795 |
| Macro recall | 0.953 | 0.702 |
| Macro F1-score | 0.948 | 0.726 |
| Misclassified images | 455 | 2,446 |

### Missed signs

| Model | Sign (class) | Missed | Mostly predicted as |
|---|---|---|---|
| CNN | Ice or snow (30) | 57 of 150 | Slippery road, curve right |
| CNN | Curve left (19) | 16 of 60 | Slippery road |
| CNN | End of no passing (41) | 15 of 60 | No passing |
| CNN | General caution (18) | 48 of 390 | Pedestrians |
| CNN | 60 km/h (3) | 50 of 450 | 80 km/h |
| Random Forest | Pedestrians (27) | 60 of 60 | General caution, bumpy road |
| Random Forest | End of all limits (32) | 47 of 60 | 30 km/h, end of 80 km/h |
| Random Forest | 20 km/h (0) | 46 of 60 | 30 km/h |
| Random Forest | Double curve (21) | 64 of 90 | 30 km/h, wild animals |
| Random Forest | Ice or snow (30) | 96 of 150 | Wild animals |

Most mistakes are between signs with a similar shape and color but a different symbol.

Full metrics and plots: [results/](results/). Tuning runs: [tuning/](tuning/).

### Run

    python src/train_cnn.py    # creates cnn.pth (already in the repo)
    python src/train_rf.py     # creates rf.joblib (not included, too large)
    python src/evaluate.py     # needs both files
    python src/main.py         # starts the app, needs both files

### Tuning

All versions were compared on the validation set.

| Folder | Settings | Validation accuracy |
|---|---|---|
| `cnn_scenario_1` | 3 conv layers, 3x3 filters | 98.4% |
| `cnn_scenario_2` | 2 conv layers, 3x3 filters | 96.4% |
| **`cnn_scenario_3` (final)** | 3 conv layers, 3x3 filters, dropout | 98.6% |
| `cnn_scenario_4` | 3 conv layers, 5x5 filters, dropout | 99.0% |
| `rf_scenario_1` | 100 trees | 82.0% |
| **`rf_scenario_2` (final)** | 200 trees | 82.9% |
| `rf_scenario_3` | 100 trees, max depth 20 | 82.6% |

CNN scenario 4 scored slightly higher, but the difference is small. Scenario 3 was chosen because its validation loss was more stable and it had fewer weights.
