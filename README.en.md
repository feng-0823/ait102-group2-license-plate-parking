# AI License Plate Recognition and Parking Management System

[中文 README](README.md)

This is a six-person group project for AIT102 (Python and TensorFlow Programming) at Xiamen University Malaysia. We plan to build a Python desktop application that reads license plate numbers from cropped, single-line images. Users can review the recognized number, record vehicle entry or exit, and look up parking history.

**Project status: Planning.** The repository currently contains project plans and team assignments. Dataset suitability, individual character accuracy, and exact-match accuracy for full plates still need to be evaluated.

## Planned Features

- **License plate recognition.** Upload a cropped, single-line plate image. The application segments and recognizes characters from left to right, covering uppercase letters A–Z and digits 0–9.
- **Manual review.** Display the recognized plate number, flag characters that need review, and let the user edit and confirm the result.
- **Vehicle entry and exit.** Record entry and exit using the confirmed plate number, prevent duplicate entry records for vehicles already parked, and calculate parking duration.
- **Parking history.** Store records in a CSV file, look up past visits by plate number, and show how many vehicles are currently parked. The team will consider adding available-space counts once the core workflow is working.

## Workflow

1. The user uploads a license plate image through the Tkinter interface.
2. OpenCV converts the image to grayscale, applies thresholding, and segments and sorts the characters from left to right.
3. A TensorFlow/Keras model classifies each character. The application joins the predictions into a plate number.
4. The user reviews the plate number and selects vehicle entry or exit. The parking module saves the record, and the interface displays the result.

## Team Responsibilities

| Module | Planned files | Responsibilities |
| --- | --- | --- |
| Dataset preparation | `dataset.py` | Prepare labeled images for 36 character classes, check labels, and split the data into training, validation, and test sets. |
| Model training | `train.py`, `character_model.keras` | Train and evaluate the character classifier, then export the model and its class-to-character mapping. |
| Plate image preprocessing | `preprocess.py` | Preprocess plate images, segment individual characters, and format them for the model. |
| Character recognition | `recognize.py` | Load the model, decode and assemble predictions, and return confidence scores and review prompts. |
| Graphical interface | `gui.py` | Use Tkinter and Pillow to support image previews, recognition and review, entry and exit, and record lookup. |
| Parking management | `parking.py`, `records.csv` | Record vehicle entry and exit, calculate parking duration, and save and reload parking history. |

## Integration Goals

- Use a sample image to test the full workflow: upload, recognition, manual confirmation, entry, exit, and history lookup.
- Test failed character segmentation, low-confidence predictions, duplicate entry attempts, and recovery of records after a restart.
- Use held-out test data to measure individual character accuracy and exact-match accuracy for full plates separately.

This README is for team collaboration. Team members will write the coursework `README.txt` based on the implemented application.

## Directory and commands

- `gui.py`: root entry point (`python gui.py`). The current working copy is a simple parking demo based on v2, with image upload, simulated recognition, plate confirmation, entry/exit and history lookup. Records are cleared when the application closes.
- `docs/`: GUI design and team assignments.
- `作业说明/`: coursework requirements and cover template.
- `tests/`: parking GUI regression tests (`python -m unittest discover -s tests -v`). These cover parking operations and error handling in root `gui.py`.
- `archive/gui_versions/` — Distinct historical versions. The identical v1, v2 and v4 sources are archived once as `gui_v2.py`.
- `archive/废稿/`: early project drafts.

Recognition and persistent parking data still require integration.
