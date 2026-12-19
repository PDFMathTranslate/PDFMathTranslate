import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import pikepdf

from pdf2zh.retain_audit import preserved_horizontal_rules
from pdf2zh.retain_backend import extract_local_items
from pdf2zh.retain_geometry import (
    choose_rotation_work_pages,
    make_rotation_work_copy,
    make_unrotated_pdf_copy,
    restore_pdf_page_rotations,
    restore_retain_links,
    restore_rotation_work_output,
    unrotated_document_copy,
)


class RetainRotationTests(unittest.TestCase):
    def test_restore_explicit_visible_link_style_without_special_destinations(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            output = Path(temporary) / "output.pdf"
            with fitz.open() as document:
                page = document.new_page(width=200, height=300)
                page.insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(25, 40, 150, 55),
                        "uri": "https://example.org/visible-link",
                    }
                )
                ((xref, *_),) = page.annot_xrefs()
                document.xref_set_key(xref, "Border", "[0 0 1]")
                document.xref_set_key(xref, "BS", "null")
                document.xref_set_key(xref, "C", "[0 1 1]")
                document.xref_set_key(xref, "H", "/I")
                document.save(source)

            with fitz.open() as document:
                page = document.new_page(width=200, height=300)
                page.insert_text((25, 85), "Keep rendered Retain artwork")
                page.insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(25, 40, 150, 55),
                        "uri": "https://example.org/visible-link",
                    }
                )
                ((xref, *_),) = page.annot_xrefs()
                document.xref_set_key(xref, "Border", "null")
                document.xref_set_key(xref, "BS", "<</W 0>>")
                document.xref_set_key(xref, "C", "null")
                document.xref_set_key(xref, "H", "null")
                document.save(output)

            self.assertTrue(restore_retain_links(source, output))
            with fitz.open(output) as restored:
                self.assertIn("Keep rendered Retain artwork", restored[0].get_text())
                (link,) = restored[0].get_links()
                self.assertEqual(link["uri"], "https://example.org/visible-link")
                xref = link["xref"]
                self.assertEqual(
                    restored.xref_get_key(xref, "Border"), ("array", "[0 0 1]")
                )
                self.assertEqual(restored.xref_get_key(xref, "BS"), ("null", "null"))
                self.assertEqual(restored.xref_get_key(xref, "C"), ("array", "[0 1 1]"))
                self.assertEqual(restored.xref_get_key(xref, "H"), ("name", "/I"))

    def test_restore_named_citation_and_audit_its_display_position(self):
        from qa.layout_fidelity.audit_pdfs import compare_navigation, navigation

        with tempfile.TemporaryDirectory() as directory, fitz.open() as document:
            source = Path(directory) / "source.pdf"
            output = Path(directory) / "output.pdf"
            document.new_page(width=200, height=300)
            document.new_page(width=200, height=400)
            dest = f"[{document.page_xref(1)} 0 R /XYZ 35 350 0]"
            document.xref_set_key(
                document.pdf_catalog(),
                "Names",
                f"<</Dests <</Names [(fig.1) {dest}]>>>>",
            )
            page = document[0]
            page.insert_link(
                {
                    "kind": fitz.LINK_GOTO,
                    "from": fitz.Rect(20, 30, 60, 44),
                    "page": 1,
                    "to": fitz.Point(35, 50),
                }
            )
            ((xref, *_),) = page.annot_xrefs()
            document.xref_set_key(xref, "A/D", "(fig.1)")
            document.save(source)
            document.xref_set_key(page.xref, "Annots", "[]")
            page.insert_text((20, 70), "Translated text")
            document.save(output)

            with fitz.open(source) as original:
                expected = navigation(original[0])
            self.assertEqual(
                expected, [(fitz.LINK_GOTO, (1, (35, 50), 0), (20, 30, 60, 44))]
            )
            self.assertEqual(compare_navigation(expected, [])["missing"], expected)
            self.assertTrue(restore_retain_links(source, output))
            with fitz.open(output) as result:
                self.assertEqual(navigation(result[0]), expected)
                self.assertEqual(result[0].get_links()[0]["nameddest"], "fig.1")
                self.assertIn("Translated text", result[0].get_text())

    def test_restore_quads_on_unrotated_pages_without_replacing_rendered_artwork(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            output = Path(temporary) / "output.pdf"
            points = [25, 40, 35, 40, 35, 45, 25, 45, 30, 50, 55, 50, 55, 65, 30, 65]
            with fitz.open() as document:
                document.new_page(width=100, height=100)
                document.new_page(width=100, height=100)
                page = document[0]
                page.insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(20, 20, 80, 80),
                        "page": 1,
                        "to": fitz.Point(10, 10),
                    }
                )
                ((xref, *_),) = page.annot_xrefs()
                document.xref_set_key(
                    xref, "QuadPoints", "[" + " ".join(map(str, points)) + "]"
                )
                document.save(source)
                document.xref_set_key(xref, "QuadPoints", "null")
                page.insert_text((15, 25), "Translated")
                page.add_text_annot((40, 70), "Keep this output note")
                document.save(output)

            self.assertTrue(restore_retain_links(source, output))
            with pikepdf.open(output) as parsed:
                note, popup, link = parsed.pages[0].Annots
                self.assertEqual(str(note.Contents), "Keep this output note")
                self.assertEqual(popup.Parent.objgen, note.objgen)
                self.assertEqual(list(link.QuadPoints), points)
                self.assertEqual(link.A.D[0].objgen, parsed.pages[1].obj.objgen)
            with fitz.open(output) as parsed:
                self.assertIn("Translated", parsed[0].get_text())

    def test_annotated_display_pages_keep_original_field_and_popup_relationships(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            work = Path(temporary) / "work.pdf"
            output = Path(temporary) / "output.pdf"
            with fitz.open() as document:
                for angle in (90, 180, 270):
                    page = document.new_page(width=400, height=500)
                    page.set_rotation(angle)
                    inverse = page.derotation_matrix
                    page.set_rotation(0)
                    page.insert_text(
                        fitz.Point(40, 80) * inverse,
                        "This paragraph is readable after rotation.",
                        rotate=angle,
                    )
                    page.add_text_annot((220, 180), "Review the artwork")
                    page.add_highlight_annot(fitz.Rect(45, 120, 100, 133))
                    field = fitz.Widget()
                    field.rect = fitz.Rect(160, 110, 240, 130)
                    field.field_type = fitz.PDF_WIDGET_TYPE_TEXT
                    field.field_name = f"widget_{angle}"
                    field.field_value = "Confirmed"
                    page.add_widget(field)
                    page.set_rotation(angle)
                document.save(work)
            with pikepdf.open(work) as pdf:
                fields = pdf.Root.AcroForm.Fields
                parent = pdf.make_indirect(
                    pikepdf.Dictionary(
                        FT=pikepdf.Name.Tx,
                        T=pikepdf.String("review"),
                        V=pikepdf.String("Confirmed"),
                        Kids=fields,
                    )
                )
                for widget in fields:
                    widget.Parent = parent
                    del widget["/T"]
                    del widget["/V"]
                    del widget["/FT"]
                pdf.Root.AcroForm.Fields = pikepdf.Array([parent])
                pdf.save(source)

            with fitz.open(source) as document:
                selected = choose_rotation_work_pages(document)
            self.assertEqual(selected, {0, 1, 2})
            make_rotation_work_copy(source, work, display_pages=selected)
            with fitz.open(work) as working:
                for page in working:
                    self.assertFalse(page.first_annot)
                    self.assertFalse(page.first_widget)
                    page.insert_text((25, 260), "Translated artwork")
                working.save(output)
            self.assertTrue(
                restore_rotation_work_output(
                    source,
                    output,
                    display_pages=selected,
                    work_source=work,
                    translated_pages=selected,
                )
            )

            with fitz.open(output) as document:
                for page in document:
                    self.assertEqual(page.first_widget.field_value, "Confirmed")
                    self.assertIn("Translated artwork", page.get_text())
            with pikepdf.open(source) as original, pikepdf.open(output) as result:
                field = result.Root.AcroForm.Fields[0]
                self.assertEqual(str(field.T), "review")
                self.assertEqual(len(field.Kids), 3)
                for index, (before, after) in enumerate(
                    zip(original.pages, result.pages, strict=True)
                ):
                    records = {str(annot.Subtype): annot for annot in after.obj.Annots}
                    self.assertEqual(
                        records["/Popup"].Parent.objgen, records["/Text"].objgen
                    )
                    widget = records["/Widget"]
                    self.assertEqual(widget.Parent.objgen, field.objgen)
                    self.assertEqual(widget.objgen, field.Kids[index].objgen)
                    for annot in before.obj.Annots:
                        restored = records[str(annot.Subtype)]
                        self.assertEqual(list(annot.Rect), list(restored.Rect))
                        if "/AP" in annot:
                            self.assertEqual(
                                annot.AP.N.read_bytes(), restored.AP.N.read_bytes()
                            )

    def test_display_rotation_roundtrip_keeps_native_boxes_pixels_and_raw_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            work = Path(temporary) / "work.pdf"
            output = Path(temporary) / "output.pdf"
            with fitz.open() as document:
                for angle in (0, 90, 180, 270):
                    page = document.new_page(width=420, height=620)
                    page.set_mediabox(fitz.Rect(-15, -12, 405, 608))
                    page.set_cropbox(fitz.Rect(-5, 20, 395, 610))
                    page.set_trimbox(fitz.Rect(0, 24, 390, 603))
                    page.draw_rect(fitz.Rect(30, 55, 145, 70), color=(0.2, 0.6, 0.8))
                    page.insert_text(
                        (40, 95), "Preserve this vector and searchable text."
                    )
                    page.set_rotation(angle)
                for index, angle in enumerate((0, 90, 180)):
                    page = document[index]
                    page.set_rotation(0)
                    page.insert_link(
                        {
                            "kind": fitz.LINK_GOTO,
                            "page": (index + 1) % 4,
                            "from": fitz.Rect(30, 80, 170, 100),
                            "to": fitz.Point(75, 90),
                            "zoom": 1.25,
                        }
                    )
                    page.set_rotation(angle)
                document.save(source)

            make_rotation_work_copy(source, work, display_pages={1, 2, 3})
            output.write_bytes(work.read_bytes())
            self.assertTrue(
                restore_rotation_work_output(
                    source, output, display_pages={1, 2, 3}, work_source=work
                )
            )
            with fitz.open(source) as original, fitz.open(output) as restored:
                for a, b in zip(original, restored, strict=True):
                    self.assertEqual(a.rotation, b.rotation)
                    for key in ("mediabox", "cropbox", "trimbox", "bleedbox", "artbox"):
                        self.assertEqual(getattr(a, key), getattr(b, key))
                    for zoom in (1, 2, 3):
                        matrix = fitz.Matrix(zoom, zoom)
                        self.assertEqual(
                            a.get_pixmap(matrix=matrix).digest,
                            b.get_pixmap(matrix=matrix).digest,
                        )
            with pikepdf.open(source) as original, pikepdf.open(output) as restored:
                for index in range(3):
                    a = original.pages[index].obj.Annots[0]
                    b = restored.pages[index].obj.Annots[0]
                    self.assertEqual(list(a.Rect), list(b.Rect))
                    self.assertEqual(list(a.A.D)[1:], list(b.A.D)[1:])
                    self.assertEqual(
                        b.A.D[0].objgen, restored.pages[index + 1].obj.objgen
                    )
                self.assertNotIn("/Annots", restored.pages[3].obj)

    def _rotated_cropped_pdf(self, path):
        with fitz.open() as document:
            page = document.new_page(width=300, height=400)
            page.set_mediabox(fitz.Rect(-40, -20, 260, 380))
            page.insert_textbox(
                fitz.Rect(25, 60, 225, 115),
                "A rotated native page keeps its original text and vector figure.",
                fontsize=12,
            )
            page.draw_rect(fitz.Rect(50, 150, 180, 230), color=(0.1, 0.2, 0.8), width=2)
            page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "uri": "https://example.org/rotation",
                    "from": fitz.Rect(25, 60, 225, 115),
                }
            )
            document.reload_page(page)
            page = document[0]
            page.set_cropbox(fitz.Rect(-30, 15, 240, 375))
            page.set_rotation(90)
            document.save(path)

    def test_unrotated_copy_and_rotation_restore_keep_boxes_links_and_view(self):
        with tempfile.TemporaryDirectory() as temporary:
            source_path = Path(temporary) / "source.pdf"
            work_path = Path(temporary) / "work.pdf"
            self._rotated_cropped_pdf(source_path)
            with fitz.open(source_path) as source:
                source_page = source[0]
                original_media = tuple(source_page.mediabox)
                original_crop = tuple(source_page.cropbox)
                original_text_bbox = source_page.get_text("dict")["blocks"][0]["bbox"]
                original_view = source_page.get_pixmap(alpha=False).digest
                original_links = source_page.get_links()

            rotations = make_unrotated_pdf_copy(source_path, work_path)
            self.assertEqual(rotations, [90])
            with fitz.open(work_path) as work:
                page = work[0]
                self.assertEqual(page.rotation, 0)
                self.assertEqual(tuple(page.mediabox), original_media)
                self.assertEqual(tuple(page.cropbox), original_crop)
                self.assertEqual(
                    page.get_text("dict")["blocks"][0]["bbox"], original_text_bbox
                )
                self.assertEqual(len(page.get_links()), len(original_links))
                self.assertEqual(len(page.get_drawings()), 1)

            self.assertTrue(restore_pdf_page_rotations(source_path, work_path))
            with fitz.open(source_path) as source, fitz.open(work_path) as rendered:
                actual, expected = rendered[0], source[0]
                self.assertEqual(actual.rotation, expected.rotation)
                self.assertEqual(tuple(actual.mediabox), original_media)
                self.assertEqual(tuple(actual.cropbox), original_crop)
                self.assertEqual(actual.get_pixmap(alpha=False).digest, original_view)
                self.assertEqual(len(actual.get_links()), len(original_links))

    def test_local_extraction_uses_unrotated_coordinates_without_mutating_source(self):
        with fitz.open() as document:
            page = document.new_page(width=420, height=620)
            page.insert_textbox(
                fitz.Rect(45, 70, 360, 125),
                "This page has native selectable text and a rotation metadata entry.",
                fontsize=12,
            )
            document.reload_page(page)
            page = document[0]
            page.set_rotation(90)
            expected = page.get_text("dict")["blocks"][0]["bbox"]
            with (
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch(
                    "pdf2zh.retain_backend._page_has_large_background_image",
                    return_value=False,
                ),
            ):
                items, skipped = extract_local_items(document, [0])

            self.assertEqual(document[0].rotation, 90)
            self.assertTrue(items[0])
            self.assertFalse(
                any(record.get("reason") == "rotated_text" for record in skipped)
            )
            box = fitz.Rect(items[0][0]["bbox"])
            self.assertAlmostEqual(box.x0, expected[0], places=2)
            self.assertAlmostEqual(box.y0, expected[1], places=2)
            self.assertLessEqual(box.x1, 420)
            self.assertLessEqual(box.y1, 620)

    def test_text_counter_rotated_to_read_upright_is_preserved(self):
        with fitz.open() as document:
            page = document.new_page(width=420, height=620)
            page.insert_textbox(
                fitz.Rect(35, 45, 370, 95),
                "This horizontal paragraph remains eligible for translation.",
                fontsize=12,
            )
            page.insert_text(
                (120, 220), "Upright after page rotation", fontsize=14, rotate=90
            )
            document.reload_page(page)
            page = document[0]
            page.set_rotation(270)
            raw_lines = [
                line
                for block in page.get_text("dict")["blocks"]
                if block.get("type") == 0
                for line in block["lines"]
            ]
            self.assertTrue(raw_lines)
            vertical_line = next(
                line for line in raw_lines if tuple(line["dir"]) != (1.0, 0.0)
            )
            zero = fitz.Point(0, 0) * page.rotation_matrix
            direction = fitz.Point(vertical_line["dir"]) * page.rotation_matrix - zero
            self.assertAlmostEqual(direction.y, 0.0, places=6)

            with (
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch(
                    "pdf2zh.retain_backend._page_has_large_background_image",
                    return_value=False,
                ),
            ):
                items, skipped = extract_local_items(document, [0])

            self.assertEqual(len(items.get(0, [])), 1)
            self.assertNotIn(
                "Upright", " ".join(item["source_text"] for item in items[0])
            )
            self.assertTrue(
                any(record.get("reason") == "rotated_text" for record in skipped)
            )
            self.assertEqual(document[0].rotation, 270)

    def test_reader_upright_text_is_extracted_in_display_coordinates(self):
        for angle in (90, 180, 270):
            with self.subTest(angle=angle), fitz.open() as document:
                page = document.new_page(width=420, height=620)
                page.set_rotation(angle)
                derotation = page.derotation_matrix
                display_box = page.rect
                page.set_rotation(0)
                sentences = (
                    "This source paragraph is upright in the published reading view.",
                    "A second line makes the reading direction explicit for the layout parser.",
                )
                for index, sentence in enumerate(sentences):
                    page.insert_text(
                        fitz.Point(32, 76 + 22 * index) * derotation,
                        sentence,
                        fontsize=10,
                        rotate=angle,
                    )
                page.draw_line(
                    fitz.Point(32, 136) * derotation, fitz.Point(220, 136) * derotation
                )
                page.set_rotation(angle)
                expected = [
                    fitz.Rect(block["bbox"]) * page.rotation_matrix
                    for block in page.get_text("dict")["blocks"]
                ]
                with patch("pdf2zh.retain_backend._regions", return_value=[]):
                    items, skipped = extract_local_items(document, [0])

                self.assertEqual(page.rotation, angle)
                self.assertEqual(page.rect, display_box)
                self.assertEqual(
                    preserved_horizontal_rules(page, display_frame=True),
                    [[32.0, 135.5, 220.0, 136.5]],
                )
                self.assertFalse(
                    any(entry["reason"] == "rotated_text" for entry in skipped)
                )
                self.assertEqual(
                    [item["source_text"] for item in items[0]], list(sentences)
                )
                for item, bounds in zip(items[0], expected, strict=True):
                    self.assertEqual(item["layout_frame"], "display")
                    self.assertTrue(display_box.contains(fitz.Rect(item["bbox"])))
                    for actual, target in zip(item["bbox"], bounds):
                        self.assertAlmostEqual(actual, target, delta=0.02)

    def test_in_memory_copy_aligns_raster_with_text_space(self):
        with fitz.open() as document:
            page = document.new_page(width=420, height=620)
            page.insert_text((50, 80), "native page text")
            document.reload_page(page)
            page = document[0]
            page.set_rotation(90)
            copy = unrotated_document_copy(document)
            self.assertIsNotNone(copy)
            try:
                work_page = copy[0]
                pixmap = work_page.get_pixmap(alpha=False)
                self.assertEqual(work_page.rotation, 0)
                self.assertEqual(pixmap.width, round(work_page.rect.width))
                self.assertEqual(pixmap.height, round(work_page.rect.height))
                self.assertEqual(
                    work_page.get_text("dict")["blocks"][0]["bbox"],
                    page.get_text("dict")["blocks"][0]["bbox"],
                )
            finally:
                copy.close()
            self.assertEqual(document[0].rotation, 90)


if __name__ == "__main__":
    unittest.main()
