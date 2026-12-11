"""停车场 GUI 的交互回归测试：python -m unittest discover -s tests -v。"""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


class ParkingGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "gui.py"
        if not path.exists():
            raise AssertionError("尚未创建停车场 gui.py")
        spec = importlib.util.spec_from_file_location("parking_gui", path)
        cls.gui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.gui)
        cls.gui.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.gui.root.destroy()

    def setUp(self):
        self.gui.parked.clear()
        self.gui.records.clear()
        self.gui.query.set("")
        self.gui.clear()
        self.gui.refresh()
        self.enterContext(patch.object(self.gui.messagebox, "showinfo"))
        self.enterContext(patch.object(self.gui.messagebox, "showwarning"))

    def test_confirm_normalizes_plate_and_rejects_invalid_input(self):
        self.gui.plate.set(" vab-1234 ")
        self.gui.confirm()
        self.assertEqual(self.gui.confirmed, "VAB1234")
        self.gui.plate.set("车牌!")
        self.gui.confirm()
        self.gui.register("车辆进入")
        self.assertEqual(self.gui.records, [])

    def test_entry_exit_and_duplicate_operations(self):
        self.gui.plate.set("VAB1234")
        self.gui.confirm()
        for action in ("车辆进入", "车辆进入", "车辆离开", "车辆离开"):
            self.gui.register(action)
        self.assertEqual(self.gui.records, [("VAB1234", "车辆进入"), ("VAB1234", "车辆离开")])
        self.assertEqual(self.gui.parked, set())

    def test_edited_plate_requires_confirmation(self):
        self.gui.plate.set("VAB1234")
        self.gui.confirm()
        self.gui.plate.set("VAB1235")
        self.gui.register("车辆进入")
        self.assertEqual(self.gui.records, [])

    def test_case_insensitive_search_and_show_all(self):
        for book in ("VAB1234", "ABC5678"):
            self.gui.plate.set(book)
            self.gui.confirm()
            self.gui.register("车辆进入")
        self.gui.query.set("vab")
        self.gui.refresh()
        rows = self.gui.table.get_children()
        self.assertEqual(len(rows), 1)
        self.assertEqual(self.gui.table.item(rows[0], "values"), ("VAB1234", "车辆进入"))
        self.gui.query.set("")
        self.gui.refresh()
        self.assertEqual(len(self.gui.table.get_children()), 2)

    def test_image_upload_recognize_and_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "book.png")
            Image.new("RGB", (800, 400), "white").save(path)
            with patch.object(self.gui.filedialog, "askopenfilename", return_value=path):
                self.gui.choose()
            self.assertEqual(self.gui.image_path, path)
            self.gui.recognize()
            self.assertEqual(self.gui.plate.get(), "VAB1234")
            self.gui.confirm()
            self.gui.recognize()
            self.assertEqual(self.gui.confirmed, "")
            self.gui.clear()
            self.assertIsNone(self.gui.photo)
            self.assertEqual(self.gui.image_path, "")
            self.assertEqual(self.gui.plate.get(), "")

    def test_recognition_without_image_does_not_fill_plate(self):
        self.gui.recognize()
        self.assertEqual(self.gui.plate.get(), "")

    def test_invalid_image_preserves_previous_state(self):
        self.gui.plate.set("VAB1235")
        self.gui.confirm()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.png"
            path.write_text("invalid", encoding="utf-8")
            with patch.object(self.gui.filedialog, "askopenfilename", return_value=str(path)):
                self.gui.choose()
        self.assertEqual(self.gui.confirmed, "VAB1235")


if __name__ == "__main__":
    unittest.main()
