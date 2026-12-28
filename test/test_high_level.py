import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdf2zh import high_level


class TestInputCleanup(unittest.TestCase):
    def test_preserves_local_pdf_on_translation_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            original = Path(folder) / "original.pdf"
            original.write_bytes(b"original")
            with patch.object(high_level, "translate_stream", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    high_level.translate([str(original)], output=folder)
            self.assertEqual(original.read_bytes(), b"original")

    @patch.object(high_level, "translate_stream", return_value=(b"mono", b"dual"))
    @patch.object(high_level, "convert_to_pdf")
    @patch.object(high_level.requests, "get")
    def test_removes_generated_pdfs_only(self, get, convert, translate_stream):
        get.return_value.status_code = 200
        get.return_value.content = b"download"
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder) / "inputs"
            inputs.mkdir()
            word = inputs / "source.docx"
            word.touch()
            converted = inputs / "source.pdf"
            converted.touch()
            convert.return_value = str(converted)
            local = inputs / "local.pdf"
            local.touch()
            with patch.object(tempfile, "tempdir", str(inputs)):
                high_level.translate(
                    ["https://example.org/file.pdf", str(word), str(local)],
                    output=folder,
                )
            self.assertCountEqual(inputs.iterdir(), [word, local])
