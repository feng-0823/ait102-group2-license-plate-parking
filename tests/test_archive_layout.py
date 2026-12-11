from pathlib import Path
import unittest


class ArchiveLayoutTests(unittest.TestCase):
    def test_archived_gui_sources_have_distinct_contents(self):
        archive = Path(__file__).resolve().parents[1] / "archive" / "gui_versions"
        sources = list(archive.glob("*.py"))
        self.assertTrue(sources)
        self.assertEqual(len(sources), len({p.read_bytes() for p in sources}))
