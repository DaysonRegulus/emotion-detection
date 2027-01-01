## Emotion Detection (FER2013, Keras/TensorFlow + OpenCV)

Real‑time facial emotion recognition using a CNN trained on FER2013 and OpenCV Haar cascades for face detection. Supports training from the FER2013 CSV and a webcam “display mode” that overlays predicted emotions live.

### Features
- **Train** a CNN on FER2013 (`48×48` grayscale images)
- **Real‑time inference** from webcam with overlaid emotion labels
- **Saved weights** to `model.h5`; optional training curves to `plot.png`

## Project structure
```
Emotion-detection/
  emotions.py                   # main script (train/display)
  dataset_prepare.py            # converts fer2013.csv into image folders
  fer2013.csv                   # dataset CSV (≈287MB) (Please procure a copy of your own)
  haarcascade_frontalface_default.xml
  model.h5                      # trained weights (provided/created after train)
  data/
    train/<7 class folders>
    test/<7 class folders>
  train/, test/                 # optional: may exist depending on your preparation step
  accuracy.png                  # example accuracy plot
  venv/                         # optional local virtual environment
```

## Getting started

### Requirements
- Python 3.8–3.10 (tested with Python 3.9)
- TensorFlow 2.x (tested with 2.10)
- OpenCV, NumPy, Matplotlib, Pandas, Pillow, TQDM

Install in a virtual environment (recommended):

```bash
# Windows (PowerShell)
python -m venv venv
./venv/Scripts/Activate.ps1

# macOS/Linux
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install tensorflow==2.10.1 opencv-python numpy matplotlib pandas pillow tqdm
```

### Data preparation (FER2013)
You have two options:

- **Option A: Use prepared folders** if `data/train` and `data/test` already contain 7 class subfolders (`angry, disgusted, fearful, happy, neutral, sad, surprised`).

- **Option B: Generate images from `fer2013.csv`**
  **Known issue on a fresh checkout:** the script creates class directories under `data/train` and `data/test`, but its `img.save(...)` calls use root-level `train/` and `test/` paths. Before running it, correct those save paths in your local copy to `data/train/...` and `data/test/...` respectively. Otherwise the first save may fail. If you already generated root-level images, copy the class contents into the matching `data/` folders instead of nesting another `train` or `test` directory.

  After correcting the paths, run:
  ```bash
  python dataset_prepare.py
  ```

  The script also splits the CSV by row position (first 28,709 rows for training, remaining rows for validation), not by the `Usage` column. Do not shuffle the CSV before using this preparation script.

Expected directory layout for training:
```
data/
  train/
    angry/ disgusted/ fearful/ happy/ neutral/ sad/ surprised/
  test/
    angry/ disgusted/ fearful/ happy/ neutral/ sad/ surprised/
```

## Usage

### Train
```bash
python emotions.py --mode train
```
- Saves weights to `model.h5`
- Saves training curves to `plot.png`

### Display (webcam inference)
```bash
python emotions.py --mode display
```
- The current script initializes both directory generators before checking `--mode`, so `display` still needs the `data/train` and `data/test` paths in addition to `model.h5` and the Haar cascade file.
- Press `q` to quit
- If the webcam window doesn’t appear on Windows, switch to the DirectShow backend in `emotions.py`:
  ```python
  cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
  ```
  Try indices `1` or `2` if you have multiple cameras.

## Model
- Keras `Sequential` CNN with Conv/MaxPool blocks and Dropout
- Input: `48×48×1` grayscale
- Output: 7-way softmax (`Angry, Disgusted, Fearful, Happy, Neutral, Sad, Surprised`)

## Results
Example accuracy curve (your results may vary):

![Accuracy](accuracy.png)

### Reproducibility and evaluation limitations
- Training rescales pixel values by `1/255`, while webcam inference currently passes the cropped grayscale pixel values directly to the model. For a comparable inference pipeline, match that normalization and re-evaluate the predictions before reporting webcam performance.
- The script treats all 7,178 rows after the training split as validation data; the plotted validation accuracy is not an independently held-out test result.
- These are findings from reading the current scripts, not a new training or webcam evaluation.

## Troubleshooting
- **GPU warnings on Windows (cudart64_110.dll, cublas64_11.dll, etc.)**
  - These are informational if you don’t have CUDA/CuDNN installed; TensorFlow will run on CPU.
  - Suppress logs by placing this at the very top of `emotions.py` (before importing TensorFlow):
    ```python
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    ```
- **Enable GPU acceleration (optional)**
  - TensorFlow 2.10 on Windows expects CUDA 11.2 and cuDNN 8.x. Install matching versions and add their `bin` folders to your PATH. See the official guide: `https://www.tensorflow.org/install/gpu`.
- **Webcam doesn’t open**
  - Check Windows Camera privacy permissions for “Desktop apps”.
  - Use `cv2.CAP_DSHOW` or try another camera index.
- **No faces detected**
  - Make sure `haarcascade_frontalface_default.xml` is in the project root (it is referenced by relative path).
- **`model.h5` missing in display mode**
  - First run training, or provide a compatible `model.h5` in the project root.

## Scripts
- `emotions.py`: main entry point (train/display)
- `dataset_prepare.py`: converts FER2013 CSV into image folders
- `gputest.py`: prints number of GPUs TensorFlow sees

## Acknowledgements
- FER2013 dataset (originally from the ICML 2013 Challenges in Representation Learning)
- OpenCV Haar cascade: `haarcascade_frontalface_default.xml`



