import tempfile
import unittest
import warnings
from pathlib import Path
import shutil
import os
from unittest.mock import patch

import fitz
import pikepdf

from pdf2zh.retain_text_cleanup import cleanup_covered_source_text


def _text_spans(page):
    result = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [span for span in line["spans"] if span.get("text")]
            if spans:
                result.append(
                    (
                        "".join(span["text"] for span in spans),
                        fitz.Rect(line["bbox"]),
                        spans,
                    )
                )
    return result


def _items_for(lines):
    line_records = []
    source_lines = []
    for text, box, spans in lines:
        source_lines.append(text)
        line_records.append(
            {
                "bbox": list(box),
                "spans": [{"type": "text", "content": text, "bbox": list(box)}],
            }
        )
    item_box = fitz.Rect(line_records[0]["bbox"])
    for line in line_records[1:]:
        item_box |= fitz.Rect(line["bbox"])
    return {
        "source_text": " ".join(source_lines),
        "translated_text": "translated",
        "bbox": list(item_box),
        "lines": line_records,
        "inline_math": [],
    }


def _append_white_cover(source, mono, box):
    with fitz.open(source) as document:
        height = document[0].rect.height
    x0, y0, x1, y1 = box
    stream = f"q {x0} {height - y1} {x1 - x0} {y1 - y0} re 1 1 1 rg f Q".encode()
    with pikepdf.open(source) as pdf:
        page = pdf.pages[0]
        contents = page.get("/Contents")
        streams = list(contents) if isinstance(contents, pikepdf.Array) else [contents]
        page["/Contents"] = pikepdf.Array(streams + [pdf.make_stream(stream)])
        pdf.save(mono)


def _standard_source(path, texts):
    document = fitz.open()
    page = document.new_page(width=595, height=792)
    for index, text in enumerate(texts):
        page.insert_text((50, 100 + 24 * index), text, fontname="helv", fontsize=12)
    document.save(path)
    document.close()


def _add_link(source, box):
    linked = source.with_suffix(".linked.pdf")
    with fitz.open(source) as document:
        document[0].insert_link(
            {"kind": fitz.LINK_URI, "from": box, "uri": "https://example.org/"}
        )
        document.save(linked)
    linked.replace(source)


def _custom_font_source(path, content):
    document = fitz.open()
    document.new_page(width=595, height=792)
    document.save(path)
    document.close()
    with pikepdf.open(path) as pdf:
        page = pdf.pages[0]
        fonts = pikepdf.Dictionary()
        for name, base in (("F1", "Helvetica"), ("F2", "Courier")):
            fonts[pikepdf.Name(f"/{name}")] = pikepdf.Dictionary(
                {
                    "/Type": pikepdf.Name("/Font"),
                    "/Subtype": pikepdf.Name("/Type1"),
                    "/BaseFont": pikepdf.Name(f"/{base}"),
                    "/Encoding": pikepdf.Name("/WinAnsiEncoding"),
                }
            )
        page["/Resources"] = pikepdf.Dictionary({"/Font": fonts})
        page["/Contents"] = pdf.make_stream(content.encode("ascii"))
        changed = path.with_suffix(".changed.pdf")
        pdf.save(changed)
    changed.replace(path)


class CoveredTextCleanupTests(unittest.TestCase):
    def test_marked_content_remains_protected_across_root_streams(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["Tagged source content"])
            tagged = Path(directory) / "tagged.pdf"
            with pikepdf.open(source) as pdf:
                page = pdf.pages[0]
                page["/Contents"] = pikepdf.Array(
                    [
                        pdf.make_stream(b"/Span BMC\n"),
                        *page.Contents,
                        pdf.make_stream(b"\nEMC\n"),
                    ]
                )
                pdf.save(tagged)
            with fitz.open(tagged) as document:
                line = _text_spans(document[0])[0]
            cover = line[1] + (-2, -2, 2, 2)
            _append_white_cover(tagged, mono, tuple(cover))

            report = cleanup_covered_source_text(
                tagged, mono, {0: [_items_for([line])]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["removed"], [])
            self.assertEqual(report["skipped_pages"], {"0": "no_safe_candidates"})
            with fitz.open(mono) as document:
                self.assertIn("Tagged source content", document[0].get_text())

    def test_staging_failure_removes_partial_temporary_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["Unique ASCII sentence"])
            shutil.copy2(source, mono)
            original = mono.read_bytes()

            with patch(
                "pdf2zh.retain_text_cleanup.shutil.copy2",
                side_effect=OSError("injected staging failure"),
            ):
                report = cleanup_covered_source_text(source, mono, {}, {})

            self.assertIn("staging_failed", report["error"])
            self.assertEqual(mono.read_bytes(), original)
            self.assertEqual(list(Path(directory).glob(".mono.pdf.cleanup-*.pdf")), [])

    def test_source_path_is_never_used_as_the_mono_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pdf"
            _standard_source(source, ["Unique ASCII sentence"])
            original = source.read_bytes()
            report = cleanup_covered_source_text(source, source, {0: []}, {0: []})

            self.assertEqual(report["error"], "source_must_remain_read_only")
            self.assertEqual(source.read_bytes(), original)

    def test_unique_covered_line_is_removed_without_pixel_or_glyph_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pdf"
            mono = Path(directory) / "mono.pdf"
            _standard_source(source, ["Unique ASCII sentence"])
            with fitz.open(source) as document:
                text, box, _ = _text_spans(document[0])[0]
            cover = fitz.Rect(box) + (-2, -2, 2, 2)
            _append_white_cover(source, mono, tuple(cover))
            mono_before = Path(directory) / "mono-before-cleanup.pdf"
            shutil.copy2(mono, mono_before)
            report = cleanup_covered_source_text(
                source, mono, {0: [_items_for([(text, box, [])])]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["changed_pages"], [0])
            self.assertEqual(len(report["removed"]), 1)
            with fitz.open(mono_before) as before, fitz.open(mono) as after:
                self.assertIn(text, before[0].get_text())
                self.assertNotIn(text, after[0].get_text())
                first = before[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                second = after[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                self.assertEqual(first.samples, second.samples)

    def test_repeated_same_label_is_not_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["ATM", "ATM"])
            with fitz.open(source) as document:
                lines = _text_spans(document[0])
            cover = fitz.Rect(lines[0][1]) | fitz.Rect(lines[1][1])
            cover += (-2, -2, 2, 2)
            _append_white_cover(source, mono, tuple(cover))
            report = cleanup_covered_source_text(
                source, mono, {0: [_items_for(lines)]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["changed_pages"], [])
            self.assertEqual(report["skipped_pages"]["0"], "no_safe_candidates")
            with fitz.open(mono) as document:
                self.assertEqual(document[0].get_text().count("ATM"), 2)

    def test_inline_math_on_another_item_blocks_overlapping_line(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["Unique ASCII sentence", "Other item"])
            with fitz.open(source) as document:
                line = _text_spans(document[0])[0]
            text, box, _ = line
            cover = fitz.Rect(box) + (-2, -2, 2, 2)
            _append_white_cover(source, mono, tuple(cover))
            other_item = {
                "source_text": "Other item",
                "lines": [],
                "inline_math": [{"bbox": list(box)}],
            }
            report = cleanup_covered_source_text(
                source, mono, {0: [_items_for([line]), other_item]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["changed_pages"], [])
            with fitz.open(mono) as document:
                self.assertIn(text, document[0].get_text())

    def test_empty_translation_does_not_authorize_source_text_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["Unique ASCII sentence"])
            with fitz.open(source) as document:
                line = _text_spans(document[0])[0]
            text, box, _ = line
            cover = fitz.Rect(box) + (-2, -2, 2, 2)
            _append_white_cover(source, mono, tuple(cover))
            item = _items_for([line])
            item["translated_text"] = ""

            report = cleanup_covered_source_text(
                source, mono, {0: [item]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["changed_pages"], [])
            with fitz.open(mono) as document:
                self.assertIn(text, document[0].get_text())

    def test_publish_failure_keeps_mono_and_clears_staged_removal_report(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["Unique ASCII sentence"])
            with fitz.open(source) as document:
                line = _text_spans(document[0])[0]
            text, box, _ = line
            cover = fitz.Rect(box) + (-2, -2, 2, 2)
            _append_white_cover(source, mono, tuple(cover))
            original = mono.read_bytes()
            replace = os.replace

            def fail_final_publish(src, dst):
                if Path(dst) == mono:
                    raise OSError("injected publish failure")
                return replace(src, dst)

            with patch(
                "pdf2zh.retain_text_cleanup.os.replace", side_effect=fail_final_publish
            ):
                report = cleanup_covered_source_text(
                    source, mono, {0: [_items_for([line])]}, {0: [tuple(cover)]}
                )

            self.assertEqual(report["changed_pages"], [])
            self.assertEqual(report["removed"], [])
            self.assertIn("publish_failed", report["error"])
            self.assertEqual(mono.read_bytes(), original)
            with fitz.open(mono) as document:
                self.assertIn(text, document[0].get_text())

    def test_clickable_link_over_line_keeps_source_text(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["Unique ASCII sentence"])
            with fitz.open(source) as document:
                line = _text_spans(document[0])[0]
            text, box, _ = line
            _add_link(source, box)
            cover = fitz.Rect(box) + (-2, -2, 2, 2)
            _append_white_cover(source, mono, tuple(cover))
            report = cleanup_covered_source_text(
                source, mono, {0: [_items_for([line])]}, {0: [tuple(cover)]}
            )

            self.assertEqual(report["changed_pages"], [])
            with fitz.open(source) as original, fitz.open(mono) as output:
                self.assertEqual(len(original[0].get_links()), 1)
                self.assertEqual(len(output[0].get_links()), 1)
                self.assertIn(text, output[0].get_text())

    def test_stream_parser_warning_falls_back_without_mutating_mono(self):
        with tempfile.TemporaryDirectory() as directory:
            source, mono = Path(directory) / "source.pdf", Path(directory) / "mono.pdf"
            _standard_source(source, ["Unique ASCII sentence"])
            with fitz.open(source) as document:
                line = _text_spans(document[0])[0]
            text, box, _ = line
            cover = fitz.Rect(box) + (-2, -2, 2, 2)
            _append_white_cover(source, mono, tuple(cover))
            before = mono.read_bytes()

            def parser_warning(_stream):
                warnings.warn("Unexpected end of stream", UserWarning)

            with patch("pikepdf.parse_content_stream", side_effect=parser_warning):
                report = cleanup_covered_source_text(
                    source, mono, {0: [_items_for([line])]}, {0: [tuple(cover)]}
                )

            self.assertEqual(report["changed_pages"], [])
            self.assertEqual(mono.read_bytes(), before)
            with fitz.open(mono) as document:
                self.assertIn(text, document[0].get_text())

    def test_font_split_and_unreset_text_shows_are_not_removed(self):
        for case, content, displayed in (
            (
                "font split",
                "BT /F1 12 Tf 1 0 0 1 50 690 Tm (AT) Tj /F2 12 Tf (M) Tj T* ET",
                "ATM",
            ),
            (
                "relative show",
                "BT /F1 12 Tf 1 0 0 1 50 690 Tm (UniqueLine) Tj (Tail) Tj T* ET",
                "UniqueLineTail",
            ),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                source, mono = (
                    Path(directory) / "source.pdf",
                    Path(directory) / "mono.pdf",
                )
                _custom_font_source(source, content)
                with fitz.open(source) as document:
                    lines = _text_spans(document[0])
                    self.assertTrue(lines)
                    box = fitz.Rect(lines[0][1])
                cover = box + (-2, -2, 2, 2)
                _append_white_cover(source, mono, tuple(cover))
                item = {
                    "source_text": displayed,
                    "translated_text": "translated",
                    "bbox": list(box),
                    "lines": [
                        {
                            "bbox": list(box),
                            "spans": [
                                {
                                    "type": "text",
                                    "content": displayed,
                                    "bbox": list(box),
                                }
                            ],
                        }
                    ],
                    "inline_math": [],
                }
                report = cleanup_covered_source_text(
                    source, mono, {0: [item]}, {0: [tuple(cover)]}
                )

                self.assertEqual(report["changed_pages"], [])
                with fitz.open(mono) as document:
                    self.assertIn(displayed, "".join(document[0].get_text().split()))

    def test_attested_raw_mixed_font_line_uses_source_evidence_before_normalization(
        self,
    ):
        content = "BT /F1 12 Tf 1 0 0 1 50 690 Tm (Raw source text ) Tj /F2 12 Tf (normalized tail) Tj 0 Tc T* ET"
        for complete_cover in (True, False):
            with (
                self.subTest(complete_cover=complete_cover),
                tempfile.TemporaryDirectory() as directory,
            ):
                source, mono = (
                    Path(directory) / "source.pdf",
                    Path(directory) / "mono.pdf",
                )
                _custom_font_source(source, content)
                with fitz.open(source) as document:
                    text, box, spans = _text_spans(document[0])[0]
                    self.assertEqual(len(spans), 2)
                    item = _items_for([(text, box, spans)])
                    item["source_text"] = "Raw source text normalized β-tail"
                    item["source_nodes"] = [
                        {
                            "disposition": "translate",
                            "original": text,
                            "bbox": list(box),
                        }
                    ]
                    item["lines"][0]["spans"] = [
                        {
                            "type": "text",
                            "content": span["text"],
                            "bbox": list(span["bbox"]),
                        }
                        for span in spans
                    ]
                cover = box if complete_cover else fitz.Rect(spans[0]["bbox"])
                cover += (-2, -2, 2, 2)
                _append_white_cover(source, mono, tuple(cover))

                report = cleanup_covered_source_text(
                    source, mono, {0: [item]}, {0: [tuple(cover)]}
                )

                self.assertEqual(len(report["removed"]), 2 if complete_cover else 0)
                with fitz.open(mono) as output:
                    extracted = output[0].get_text()
                    self.assertEqual("Raw source text" in extracted, not complete_cover)
                    self.assertEqual("normalized tail" in extracted, not complete_cover)


if __name__ == "__main__":
    unittest.main()
