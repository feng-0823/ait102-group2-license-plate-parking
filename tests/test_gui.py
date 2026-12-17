"""Regression tests for GUI entry points, parking management, and recognition pipeline.

Run with:
    python -m unittest discover -s tests -v
"""

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

import main as app_main
from parking import ParkingManager, format_duration
from preprocess import segment_characters


ROOT_DIR = Path(__file__).resolve().parents[1]


class GuiSourceTests(unittest.TestCase):
    def test_gui_and_main_sources_compile_cleanly(self):
        for filename in ("gui.py", "main.py"):
            source = ROOT_DIR / filename
            with self.subTest(source=filename):
                self.assertTrue(source.exists())
                compile(source.read_text(encoding="utf-8"), str(source), "exec")


class PlateValidationTests(unittest.TestCase):
    def test_clean_plate_and_validation(self):
        self.assertEqual(app_main.clean_plate(" vab-1234 "), "VAB1234")
        self.assertTrue(app_main.is_valid_plate("VAB1234"))
        self.assertTrue(app_main.is_valid_plate("H6245"))
        self.assertFalse(app_main.is_valid_plate("AB1"))
        self.assertFalse(app_main.is_valid_plate("PLATE!123"))


class ParkingManagerTests(unittest.TestCase):
    def test_check_in_out_duplicate_and_csv_persistence(self):
        current_time = [datetime(2026, 12, 17, 10, 0, 0)]

        def fake_clock():
            return current_time[0]

        with tempfile.TemporaryDirectory() as directory:
            csv_path = str(Path(directory) / "records.csv")
            manager = ParkingManager(csv_path=csv_path, clock=fake_clock)

            res_in = manager.check_in(" pla 2968 ")
            self.assertTrue(res_in["ok"])
            self.assertEqual(manager.current_count(), 1)

            res_dup = manager.check_in("PLA2968")
            self.assertFalse(res_dup["ok"])

            current_time[0] += timedelta(minutes=75)
            res_out = manager.check_out("PLA2968")
            self.assertTrue(res_out["ok"])
            self.assertEqual(res_out["data"]["duration_minutes"], 75)
            self.assertEqual(format_duration(75), "1 hours 15 mins")
            self.assertEqual(manager.current_count(), 0)

            # Reload from CSV to verify persistence
            reloaded = ParkingManager(csv_path=csv_path, clock=fake_clock)
            hits = reloaded.query("PLA2968")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["duration_minutes"], 75)


class RecognitionPipelineTests(unittest.TestCase):
    def test_segment_characters_handles_invalid_inputs(self):
        self.assertEqual(segment_characters(None), [])
        self.assertEqual(segment_characters(np.array([], dtype=np.uint8)), [])
        self.assertEqual(segment_characters(np.zeros((32, 32), dtype=np.uint8)), [])

    def test_end_to_end_sample_plate_recognition(self):
        sample = ROOT_DIR / "test_plates" / "penang_PLA2968.jpg"
        if not sample.exists():
            self.skipTest("Sample plate image not found.")
        bgr = cv2.imread(str(sample))
        self.assertIsNotNone(bgr)
        result = app_main.run_recognition_pipeline(bgr)
        self.assertTrue(result["ok"])
        self.assertEqual(result["plate"], "PLA2968")
        self.assertGreater(result["avg_conf"], 0.90)


if __name__ == "__main__":
    unittest.main()
