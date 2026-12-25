#Traffic Sign Recognition System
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
   pip install torch torchvision pillow numpy pandas matplotlib
   ```
   In PowerShell, activate with `.venv\Scripts\Activate.ps1`.

### Split
| Set | File | Images |
|---|---|---|
| Training | `splits/train.csv` | 35,219 |
| Validation | `splits/val.csv` | 3,990 |
| Test (official) | `splits/test.csv` | 12,630 |

Training and validation were split once, by whole tracks within each class (about 90/10, seed 42).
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