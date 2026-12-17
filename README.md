# AI License Plate Recognition and Parking Management System

**English** | [简体中文 (Chinese README)](README.zh.md)

A six-member group project for **AIT102: Python and TensorFlow Programming** at Xiamen University Malaysia. This desktop application segments and recognizes uppercase alphanumeric characters (`0–9`, `A–Z`) from cropped single-line license plate images using **OpenCV** and a custom 36-class **TensorFlow / Keras CNN**, provides manual verification with low-confidence and look-alike character alerts, and manages vehicle entry, exit, parking duration, and persistent CSV history.

> **Status: End-to-End Working Prototype (Demo-Ready).** Run `python main.py` to launch the complete integrated application with live CNN recognition and CSV parking persistence.

---

## Key Features

- **Image Upload & Manual Cropping (`Tkinter` + `Pillow`)**: Upload plate or car images (`.png`, `.jpg`, `.jpeg`, `.bmp`) and drag to crop the license plate region when needed.
- **OpenCV Character Segmentation (`preprocess.py`)**: Grayscale conversion, Gaussian blur, Otsu thresholding, automatic polarity inversion, multi-stage contour filtering (height, aspect ratio, vertical alignment, nested-box removal), left-to-right sorting, and aspect-ratio-preserving padding to `32×32` grayscale character patches.
- **36-Class CNN Recognition (`recgnize.py` + `character_model.keras`)**: TensorFlow/Keras convolutional neural network trained on 36 character classes (`0–9`, `A–Z`), outputting the full plate string and per-character confidence scores.
- **Human-in-the-Loop Verification (`main.py`)**: Displays average recognition confidence, flags low-confidence (`< 80%`) and visually confusable characters (`O/0`, `I/1`, `B/8`, `S/5`, `Z/2`), and lets users confirm or edit the plate before logging.
- **Parking Management & Persistence (`parking.py`)**: Enforces plate normalization and length validation (`4–10` characters), prevents duplicate check-ins, calculates parking duration on check-out, tracks live parked vehicle count, supports keyword search, and persists records to a local `records.csv` automatically created at runtime.

---

## System Pipeline

```text
Upload / Crop Plate Image (main.py)
        │
        ▼
OpenCV Character Segmentation (preprocess.py -> segment_characters)
        │  List of 32×32 grayscale character patches (left-to-right)
        ▼
TensorFlow/Keras 36-Class CNN (recgnize.py + character_model.keras)
        │  Recognized plate string + per-character confidence
        ▼
Manual Review & Confirmation (main.py)
        │  Low-confidence & confusable-character alerts
        ▼
Parking Check-In / Check-Out & CSV Persistence (parking.py -> records.csv)
```

---

## Quick Start

### 1. Prerequisites & Installation

- Python **3.9+** (with standard-library `tkinter` enabled)

```bash
pip install -r requirements.txt
```

### 2. Launch the Integrated Application (Recommended)

```bash
python main.py
```

1. Click **Upload Image** and pick a sample plate from `test_plates/` (for example `penang_PLA2968.jpg`, `malacca_plate.jpg`, or `taxi_white_bg.jpg`).
2. If the image includes surrounding car body or background, click **Crop Plate** and drag tightly around the single-line plate.
3. Click **Recognize / Retry** to run OpenCV segmentation and CNN inference.
4. Review or edit the plate number, click **Confirm**, then click **Vehicle Entry** or **Vehicle Exit**.
5. Use the search bar to filter parking history by plate keyword; records are persisted automatically in `records.csv`.

### 3. Additional Commands

```bash
# Run the automated unit & end-to-end test suite
python -m unittest discover -s tests -v

# Run the standalone simplified GUI MVP (demo placeholder without backend)
python gui.py

# Inspect dataset or retrain the 36-class CNN offline
# (Requires a local raw_data/ directory containing 36 class folders: 0-9 and A-Z)
python dataset.py
python main.py --train --output_dir training_output --epochs 30 --batch_size 32
```

---

## Sample Recognition Results (`test_plates/`)

Verified end-to-end via `main.run_recognition_pipeline()` on clean cropped single-line Malaysian plates included in `test_plates/` (covering both white-on-black and black-on-white plates):

| Sample Image | Ground Truth | Predicted Plate | Avg. Confidence | Result |
| --- | --- | --- | --- | --- |
| `test_plates/kl_plate_01.jpg` | `HWD 378` | `HWD378` | 99.1% | Exact Match |
| `test_plates/malacca_plate.jpg` | `MAR 5052` | `MAR5052` | 100.0% | Exact Match |
| `test_plates/penang_PLA2968.jpg` | `PLA 2968` | `PLA2968` | 100.0% | Exact Match |
| `test_plates/penang_front.jpg` | `PFQ 5217` | `PFQ5217` | 100.0% | Exact Match |
| `test_plates/perak_plate.jpg` | `AFL 163` | `AFL163` | 100.0% | Exact Match |
| `test_plates/taxi_white_bg.jpg` | `H 6245` | `H6245` | 100.0% | Exact Match |

### Scope & Known Limitations

- **Intended input**: Cropped, relatively upright, single-line license plates (`A–Z`, `0–9`).
- **Known edge cases** (also included in `test_plates/` for failure analysis):
  - **Localized glare / uneven illumination** (`kl_plate_02.jpg`): Global Otsu thresholding can drop characters washed out by bright reflection.
  - **Uncropped bright car body or frame borders** (`sarawak_QAB4838E.jpg`, `sarawak_QBD7436.jpg`): Large white backgrounds can invert global polarity or introduce border artifacts; using **Crop Plate** mitigates this.
  - **Two-line square plates** (`sarawak_QAF6229.jpg`): Current single-line contour alignment targets single-line plates only.
- **Planned future improvements**: Local adaptive thresholding + CLAHE for glare resistance, deskew / perspective correction, and two-row character clustering.

---

## Team Modules & Responsibilities

| Module | File(s) | Core Implementation & Interfaces |
| --- | --- | --- |
| Integrated Entry | `main.py` | Wires `preprocess.py`, `recgnize.py`, `character_model.keras`, and `parking.py` into a unified Tkinter desktop app (`python main.py`) and offline training entry (`--train`) |
| Dataset Preparation | `dataset.py` | Loads local `raw_data/` (36 classes: `0–9`, `A–Z`), aspect-ratio resizes and pads to `32×32` grayscale, performs stratified 70% / 15% / 15% split, and applies brightness augmentation (`load_data()`) |
| Model Training | `train.py`, `character_model.keras` | Builds and trains a 36-class CNN (`Rescaling(1/255)` + light random rotation/translation/zoom + 3 Conv2D/MaxPool blocks + Dense 128 + Dropout 0.30); exports `.keras` model, curves, confusion matrix, `test_metrics.json`, and `model_interface.json` |
| Plate Preprocessing | `preprocess.py` | `segment_characters(image)` takes a `uint8` BGR image and returns left-to-right `32×32` black-background grayscale character patches |
| Character Recognition | `recgnize.py` | `load_interface()`, `load_model()`, `predict_char()`, and `recognize_plate(char_images)` returning `(plate_str, [(char, confidence), ...])` |
| GUI Prototype | `gui.py` | Beginner-friendly standalone MVP Tkinter demo (upload, crop, placeholder recognition, in-memory entry/exit) |
| Parking Management | `parking.py` | `ParkingManager` (`check_in()`, `check_out()`, `query()`, `list_in_parking()`, `current_count()`, `format_duration()`) backed by runtime `records.csv` |

---

## Repository Structure

```text
.
├── main.py                     # Integrated end-to-end application entry (recommended)
├── gui.py                      # Standalone simplified MVP GUI demo
├── dataset.py                  # 36-class character dataset preprocessing & splitting
├── train.py                    # CNN training & evaluation script
├── character_model.keras       # Pre-trained 36-class TensorFlow/Keras CNN model
├── preprocess.py               # OpenCV single-line plate character segmentation
├── recgnize.py                 # Keras model inference & plate assembly module
├── parking.py                  # Parking check-in/out manager & CSV persistence
├── requirements.txt            # Python package dependencies
├── test_plates/                # Sample license plate images (normal & edge cases)
├── tests/                      # Automated unit & end-to-end pipeline tests
├── docs/                       # Team task allocation, GUI design spec & code walkthrough
├── archive/
│   ├── gui_versions/           # Archived GUI iterations (gui_v1.py, gui_v2.py)
│   └── 废稿/                   # Early project drafts & planning notes
├── 作业说明/                    # AIT102 coursework specifications & cover template
├── README.md                   # English documentation (GitHub landing page)
└── README.zh.md                # Chinese documentation
```

> Runtime files (`records.csv`), IDE settings (`.idea/`), local training datasets (`raw_data/`), and training outputs (`training_output/`) are excluded via `.gitignore`.
