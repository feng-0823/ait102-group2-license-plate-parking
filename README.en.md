# AI License Plate Recognition and Parking Management System

[中文 README](README.md)

A six-person group project for **AIT102 (Python and TensorFlow Programming)** at Xiamen University Malaysia. This project builds a Python desktop application that segments and recognizes characters (`A–Z` and `0–9`) from single-line license plate images, lets users verify or edit the plate number, logs vehicle entry/exit, calculates parking duration, and queries parking history.

> **Project status: Core modules implemented; end-to-end integration in progress.** All six core modules and the trained model (`character_model.keras`) are committed in this repository. The root `gui.py` is currently a simplified MVP demo (image upload, manual drag-to-crop, simulated recognition, and in-memory entry/exit); wiring it end-to-end with `preprocess.py`, `recgnize.py`, and `parking.py` is the next milestone.

## Features

- **Image Upload & Manual Cropping**: Upload license plate images through Tkinter, optionally drag to crop the plate region, and convert the image into a BGR NumPy array.
- **Character Segmentation (OpenCV)**: Converts a cropped single-line plate to grayscale, applies Gaussian blur, Otsu thresholding, automatic color inversion, multi-stage contour filtering (height, aspect ratio, vertical alignment, nested-box removal), and left-to-right sorting to output `32×32` black-background grayscale character images.
- **Character Recognition (TensorFlow / Keras)**: Runs a 36-class (`0–9`, `A–Z`) CNN classifier on each segmented character, assembles the full plate string, and returns per-character confidence scores.
- **Manual Review & Parking Management**: Allows manual confirmation/editing of recognized plates. `ParkingManager` provides plate normalization and length validation (4–10 characters), duplicate-entry prevention, parking duration calculation, live parked-vehicle counts, and CSV persistence (`records.csv`) across restarts.

## Processing Pipeline

1. **Upload & Crop (`gui.py`)**: The user selects a license plate image in the Tkinter UI and optionally drags to crop a single-line plate region.
2. **Character Segmentation (`preprocess.py`)**: `segment_characters(image)` extracts a left-to-right list of `32×32` grayscale character images.
3. **Model Inference (`recgnize.py` + `character_model.keras`)**: `recognize_plate(char_images)` classifies each character and returns the plate string together with `(char, confidence)` pairs.
4. **Confirmation & Parking Log (`gui.py` + `parking.py`)**: After confirming or correcting the plate number, the user records entry or exit, persists records to CSV, and searches parking history.

## Team Modules & Responsibilities

| Module | Repository Files | Key Interfaces & Implementation | Status |
| --- | --- | --- | --- |
| Dataset Preparation | `dataset.py` | Loads local `raw_data/` (36 classes: `0–9`, `A–Z`), aspect-ratio resizes and centers into `32×32` grayscale, performs stratified 70% / 15% / 15% split, and applies brightness augmentation (`load_data()`) | Implemented |
| Model Training | `train.py`, `character_model.keras` | Trains and evaluates a 36-class CNN (with built-in `Rescaling(1/255)` and light random geometric augmentation); exports the model, training curves, confusion matrix, `test_metrics.json`, and `model_interface.json` | Implemented (trained model included) |
| Plate Preprocessing | `preprocess.py` | Provides `segment_characters(image)`: takes a non-empty `uint8` BGR image and returns left-to-right `32×32` black-background grayscale character images | Implemented |
| Character Recognition | `recgnize.py` | Provides `load_interface()`, `load_model()`, `predict_char()`, and `recognize_plate(char_images)` returning `(plate, [(char, conf), ...])` | Implemented (currently named `recgnize.py`) |
| Graphical Interface | `gui.py` | Simplified MVP Tkinter + Pillow + NumPy desktop UI: upload, manual crop, demo recognition (`VAB1234`), confirmation, in-memory entry/exit, and search | Standalone demo implemented; backend integration pending |
| Parking Management | `parking.py`, `records.csv` | `ParkingManager` with `check_in()`, `check_out()`, `query()`, `list_in_parking()`, `current_count()`, and `format_duration()`, backed by CSV | Implemented |

## Requirements

- Python 3.9+ (with standard-library `tkinter`)
- Minimal dependencies to run the current `gui.py` demo:

```bash
pip install pillow numpy
```

- Full dependencies for OpenCV preprocessing, TensorFlow/Keras inference, and model training:

```bash
pip install pillow numpy opencv-python tensorflow scikit-learn matplotlib
```

## Quick Start

### 1. Run the GUI (Current MVP Demo)

```bash
python gui.py
```

The current root `gui.py` is a lightweight standalone demo supporting image upload, drag-to-crop, simulated recognition, manual confirmation, entry/exit registration, and record filtering (stored in memory and cleared when the window closes).

### 2. Inspect Dataset & Retrain the Model (Optional)

A pre-trained `character_model.keras` is already included at the repository root. To retrain locally, place your dataset under `raw_data/` with 36 class folders named `0`–`9` and `A`–`Z` (at least 7 valid images per class):

```bash
python dataset.py
python train.py --output_dir training_output --epochs 30 --batch_size 32
```

Training outputs are saved to `training_output/`, including `character_model.keras`, `model_interface.json`, `test_metrics.json`, `confusion_matrix.csv`, `training_history.csv`, and accuracy/loss curves.

### 3. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

> Note: `tests/test_archive_layout.py` validates the archived GUI versions. `tests/test_gui.py` targets an earlier GUI API and needs to be updated to match the simplified `gui.py` (or the upcoming integrated entry point).

## Repository Structure

```text
.
├── gui.py                      # GUI entry point (currently simplified MVP demo)
├── dataset.py                  # 36-class character dataset preparation & split
├── train.py                    # CNN training and evaluation script
├── character_model.keras       # Pre-trained Keras 36-class character classifier
├── preprocess.py               # OpenCV plate character segmentation module
├── recgnize.py                 # Keras model loader & full-plate recognition module
├── parking.py                  # Parking entry/exit management & CSV persistence
├── records.csv                 # Parking records file (do not commit local runtime data)
├── docs/                       # Six-member task allocation & GUI design doc
├── tests/                      # Archive layout checks & GUI unit tests
├── archive/
│   ├── gui_versions/           # Archived GUI versions (gui_v1.py, gui_v2.py)
│   └── 废稿/                   # Early project drafts & task notes
├── 作业说明/                    # AIT102 coursework specs & cover template
├── README.md                   # Chinese README
└── README.en.md                # English README
```

## Next Integration Milestones

- Connect `preprocess.py`, `recgnize.py`, `character_model.keras`, and `parking.py` into the desktop UI to complete the full end-to-end flow: upload → crop → segment → recognize → manual review → check-in/out → CSV lookup.
- Align segmented character scale/margins with the training distribution and surface review warnings for low-confidence or easily confused characters (`O/0`, `I/1`, `B/8`).
- Test edge cases: segmentation failure, low-confidence predictions, invalid plate length, duplicate check-in, check-out without check-in, and CSV recovery after restart.
- Evaluate per-character accuracy and full-plate exact-match accuracy on held-out test plates, and prepare the coursework submission `README.txt`.

---

This README is for GitHub team collaboration. Team members will produce the final coursework `README.txt` once end-to-end integration is finalized.
