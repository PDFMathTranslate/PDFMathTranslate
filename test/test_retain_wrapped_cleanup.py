import tempfile
import unittest
from pathlib import Path

import fitz
import pikepdf

from pdf2zh.retain_text_cleanup import cleanup_covered_source_text


def _make_source(path):
    document = fitz.open()
    page = document.new_page(width=595, height=792)
    page.insert_text((50, 100), "Unique ASCII sentence", fontname="helv", fontsize=12)
    document.save(path)
    document.close()


def _line_item(source_path):
    with fitz.open(source_path) as document:
        page = document[0]
        block = next(
            block for block in page.get_text("dict")["blocks"] if block.get("type") == 0
        )
        line = block["lines"][0]
        text = "".join(span["text"] for span in line["spans"])
        bbox = list(line["bbox"])
    cover = fitz.Rect(bbox) + (-2, -2, 2, 2)
    item = {
        "source_text": text,
        "translated_text": "已翻译",
        "bbox": list(cover),
        "lines": [
            {"bbox": bbox, "spans": [{"type": "text", "content": text, "bbox": bbox}]}
        ],
        "inline_math": [],
    }
    return text, cover, item


def _make_covered_mono(source_path, mono_path, cover, *, wrapper=None):
    with fitz.open(source_path) as document:
        page_height = document[0].rect.height
    x0, y0, x1, y1 = cover
    overlay = (
        f"q {x0} {page_height - y1} {x1 - x0} {y1 - y0} re " "1 1 1 rg f Q"
    ).encode("ascii")
    with pikepdf.open(source_path) as pdf:
        page = pdf.pages[0]
        contents = page.get("/Contents")
        roots = list(contents) if isinstance(contents, pikepdf.Array) else [contents]
        cover_stream = pdf.make_stream(overlay)
        if wrapper is None:
            page["/Contents"] = pikepdf.Array(roots + [cover_stream])
        else:
            before, after = wrapper
            page["/Contents"] = pikepdf.Array(
                [pdf.make_stream(before), *roots, pdf.make_stream(after), cover_stream]
            )
        pdf.save(mono_path)


class WrappedCoveredTextCleanupTests(unittest.TestCase):
    def test_exact_q_source_Q_wrapper_maps_and_removes_source_text(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pdf"
            mono = Path(directory) / "mono.pdf"
            _make_source(source)
            text, cover, item = _line_item(source)
            _make_covered_mono(source, mono, tuple(cover), wrapper=(b"q\n", b"\nQ\n"))

            report = cleanup_covered_source_text(
                source, mono, {0: [item]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["changed_pages"], [0])
            self.assertEqual(len(report["removed"]), 1)
            with fitz.open(mono) as document:
                self.assertNotIn(text, document[0].get_text())
                drawing = next(
                    d
                    for d in document[0].get_drawings()
                    if d["fill"] == (1.0, 1.0, 1.0)
                )
                self.assertIsNotNone(drawing)
            with pikepdf.open(mono) as pdf:
                streams = list(pdf.pages[0]["/Contents"])
                self.assertEqual(streams[0].read_bytes(), b"q\n")
                self.assertEqual(streams[2].read_bytes(), b"\nQ\n")

    def test_noncanonical_q_wrapper_is_rejected_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pdf"
            mono = Path(directory) / "mono.pdf"
            _make_source(source)
            text, cover, item = _line_item(source)
            _make_covered_mono(source, mono, tuple(cover), wrapper=(b"q \n", b"\nQ\n"))
            before = mono.read_bytes()

            report = cleanup_covered_source_text(
                source, mono, {0: [item]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["changed_pages"], [])
            self.assertEqual(
                report["skipped_pages"]["0"], "source_stream_prefix_mismatch"
            )
            self.assertEqual(mono.read_bytes(), before)
            with fitz.open(mono) as document:
                self.assertIn(text, document[0].get_text())


if __name__ == "__main__":
    unittest.main()
