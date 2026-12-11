from pathlib import Path
import unittest


class ArchiveLayoutTests(unittest.TestCase):
    def test_archived_gui_sources_compile_without_running_windows(self):
        archive = Path(__file__).resolve().parents[1] / "archive" / "gui_versions"
        for source in archive.glob("*.py"):
            with self.subTest(source=source.name):
                compile(source.read_text(encoding="utf-8"), str(source), "exec")

    def test_archived_gui_sources_have_distinct_contents(self):
        archive = Path(__file__).resolve().parents[1] / "archive" / "gui_versions"
        sources = list(archive.glob("*.py"))
        self.assertTrue({"gui_v1.py", "gui_v2.py"}.issubset(p.name for p in sources))
        self.assertEqual(len(sources), len({p.read_bytes() for p in sources}))
