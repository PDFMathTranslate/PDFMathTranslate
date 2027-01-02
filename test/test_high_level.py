import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdf2zh import high_level


class TestBatchTranslation(unittest.TestCase):
    def test_colliding_output_names_preserve_each_translation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = []
            names = ("a/paper.pdf", "b/paper.pdf", "c/Paper-3.pdf", "a/paper.docx")
            for name in names:
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(name.encode())
                files.append(str(path))

            with (
                patch.object(high_level, "convert_to_pdf", side_effect=lambda p: p),
                patch.object(
                    high_level,
                    "translate_stream",
                    side_effect=lambda data, **kw: (data, data),
                ),
            ):
                results = high_level.translate(files, output=folder)

            stems = ("paper", "paper-2", "Paper-3", "paper-4")
            self.assertEqual(len(results), len(files))
            for source, stem, pair in zip(names, stems, results):
                expected = tuple(
                    str(root / f"{stem}-{kind}.pdf") for kind in ("mono", "dual")
                )
                self.assertEqual(pair, expected)
                for output in pair:
                    self.assertEqual(Path(output).read_bytes(), source.encode())
