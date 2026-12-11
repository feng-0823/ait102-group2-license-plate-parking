"""图书馆 GUI 的交互回归测试：python -m unittest -v。"""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


class LibraryGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("gui.py")
        if not path.exists():
            raise AssertionError("尚未创建图书馆 gui.py")
        spec = importlib.util.spec_from_file_location("library_gui", path)
        cls.gui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.gui)
        cls.gui.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.gui.root.destroy()

    def setUp(self):
        self.gui.borrowed.clear()
        self.gui.records.clear()
        self.gui.query.set("")
        self.gui.clear()
        self.gui.refresh()
        self.enterContext(patch.object(self.gui.messagebox, "showinfo"))
        self.enterContext(patch.object(self.gui.messagebox, "showwarning"))

    def test_confirm_normalizes_number_and_rejects_invalid_input(self):
        self.gui.number.set(" bk-001 ")
        self.gui.confirm()
        self.assertEqual(self.gui.confirmed, "BK001")
        self.gui.number.set("图书!")
        self.gui.confirm()
        self.gui.register("借出")
        self.assertEqual(self.gui.records, [])

    def test_borrow_return_and_duplicate_operations(self):
        self.gui.number.set("BK001")
        self.gui.confirm()
        for action in ("借出", "借出", "归还", "归还"):
            self.gui.register(action)
        self.assertEqual(self.gui.records, [("BK001", "借出"), ("BK001", "归还")])
        self.assertEqual(self.gui.borrowed, set())

    def test_edited_number_requires_confirmation(self):
        self.gui.number.set("BK001")
        self.gui.confirm()
        self.gui.number.set("BK002")
        self.gui.register("借出")
        self.assertEqual(self.gui.records, [])

    def test_case_insensitive_search_and_show_all(self):
        for book in ("BK001", "AB002"):
            self.gui.number.set(book)
            self.gui.confirm()
            self.gui.register("借出")
        self.gui.query.set("bk")
        self.gui.refresh()
        rows = self.gui.table.get_children()
        self.assertEqual(len(rows), 1)
        self.assertEqual(self.gui.table.item(rows[0], "values"), ("BK001", "借出"))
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
            self.assertEqual(self.gui.number.get(), "BK001")
            self.gui.confirm()
            self.gui.recognize()
            self.assertEqual(self.gui.confirmed, "")
            self.gui.clear()
            self.assertIsNone(self.gui.photo)
            self.assertEqual(self.gui.image_path, "")
            self.assertEqual(self.gui.number.get(), "")

    def test_recognition_without_image_does_not_fill_number(self):
        self.gui.recognize()
        self.assertEqual(self.gui.number.get(), "")

    def test_invalid_image_preserves_previous_state(self):
        self.gui.number.set("BK002")
        self.gui.confirm()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.png"
            path.write_text("invalid", encoding="utf-8")
            with patch.object(self.gui.filedialog, "askopenfilename", return_value=str(path)):
                self.gui.choose()
        self.assertEqual(self.gui.confirmed, "BK002")


if __name__ == "__main__":
    unittest.main()
