AI License Plate Recognition and Parking Management System
==========================================================

A six-member group project for AIT102: Python and TensorFlow Programming at
Xiamen University Malaysia. This desktop application segments and recognizes
uppercase alphanumeric characters (0–9, A–Z) from cropped single-line license
plate images using OpenCV and a custom 36-class TensorFlow / Keras CNN,
provides manual verification with low-confidence and look-alike character
alerts, and manages vehicle entry, exit, parking duration, and persistent CSV
history.

Quick Start
-----------

Project folder: main.py, requirements.txt

1. Prerequisites & Installation
  Python 3.9+ (with standard-library tkinter enabled)
  pip install -r requirements.txt

2. Launch the Integrated Application (Recommended)
  python main.py

Sample Recognition Results (test_plates/)
----------------------------------------
  test_plates/penang_front.jpg  |  PFQ 5217 -> PFQ5217

  1. Click Upload Image and pick a sample plate from test_plates/.
     test_plates/penang_front.jpg
  2. If the image includes surrounding car body or background, click Crop
     Plate and drag tightly around the single-line plate.
     Click Confirm Crop.
  3. Click Recognize / Retry to run OpenCV segmentation and CNN inference.
  4. Review or edit the plate number. Click Confirm.
  5. Click Vehicle Entry.
  6. Click Vehicle Exit.
  7. Use the search bar to filter parking history by plate keyword; records
     are persisted automatically in records.csv.
