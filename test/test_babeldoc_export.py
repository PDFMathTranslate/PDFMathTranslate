"""Verify the scoped BabelDOC final PDF export bridge."""

import io
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import fitz
import pikepdf

from pdf2zh.babeldoc_export import source_preserving_pdf_creator
from pdf2zh.babeldoc_resources import restore_moved_graphics_resources
from pdf2zh.pdf_geometry import display_panel


class BabeldocExportTests(unittest.TestCase):
    def test_moved_graphics_resources_require_a_unique_source_form_definition(self):
        from pikepdf import Array, Dictionary, Name

        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            target = Path(temporary) / "translated.pdf"
            with pikepdf.Pdf.new() as pdf:

                def form(alpha):
                    return pdf.make_stream(
                        b"/LocalAlpha gs 0 0 10 10 re f",
                        Type=Name.XObject,
                        Subtype=Name.Form,
                        BBox=Array([0, 0, 10, 10]),
                        Resources=Dictionary(
                            ExtGState=Dictionary(
                                LocalAlpha=Dictionary(Type=Name.ExtGState, ca=alpha),
                            )
                        ),
                    )

                for index in range(3):
                    page = pdf.add_blank_page()
                    page.obj.Resources = Dictionary(
                        XObject=Dictionary(Figure=form(0.4))
                    )
                    page.obj.Contents = pdf.make_stream(b"/Figure Do")
                    if index == 1:
                        page.obj.Resources.XObject.Other = form(0.6)
                        page.obj.Contents = pdf.make_stream(b"/Figure Do /Other Do")
                pdf.save(source)

            with pikepdf.open(source) as pdf:
                for page in pdf.pages:
                    page.obj.Contents = pdf.make_stream(
                        page.obj.Contents.read_bytes() + b" /LocalAlpha gs"
                    )
                pdf.save(target)

            self.assertTrue(restore_moved_graphics_resources(source, target, [0, 1]))
            with pikepdf.open(target) as pdf:
                self.assertAlmostEqual(
                    float(pdf.pages[0].obj.Resources.ExtGState.LocalAlpha.ca), 0.4
                )
                self.assertNotIn("/ExtGState", pdf.pages[1].obj.Resources)
                self.assertNotIn("/ExtGState", pdf.pages[2].obj.Resources)
            self.assertFalse(restore_moved_graphics_resources(source, target, [0, 1]))

    def test_final_save_preserves_streams_and_keeps_other_save_options(self):
        class Writer:
            @staticmethod
            def save_pdf_with_timeout(*args, **kwargs):
                return kwargs

        adapter = source_preserving_pdf_creator(Writer)
        for tag in ("mono", "dual"):
            with self.subTest(tag=tag):
                self.assertEqual(
                    adapter.save_pdf_with_timeout(
                        None,
                        "out.pdf",
                        None,
                        tag=tag,
                        clean=True,
                        garbage=1,
                        deflate=True,
                    ),
                    {"tag": tag, "clean": False, "garbage": 1, "deflate": True},
                )
        self.assertEqual(
            adapter.save_pdf_with_timeout(None, "out.pdf", None, clean=True),
            {"clean": True},
        )

    def test_side_by_side_notes_keep_independent_popups_and_native_appearances(self):
        from babeldoc.document_il.backend.pdf_creater import PDFCreater

        writer = object.__new__(source_preserving_pdf_creator(PDFCreater))
        config = SimpleNamespace(dual_translate_first=True, input_file="source.pdf")
        with fitz.open() as source, fitz.open() as mono:
            for doc, width, height, message, rotation in (
                (source, 300, 400, "Author note", 90),
                (mono, 320, 420, "Reviewer note", 0),
            ):
                page = doc.new_page(width=width, height=height)
                page.insert_text((40, 80), message)
                page.add_text_annot((80, 110), message)
                page.add_text_annot((170, 110), "Behind the square")
                square = page.add_rect_annot(fitz.Rect(165, 105, 195, 135))
                square.set_colors(fill=(0.8, 0.4, 0.2))
                square.update()
                page.set_rotation(rotation)

            with writer.create_side_by_side_dual_pdf(
                source, mono, "unused.pdf", config
            ) as dual:
                with pikepdf.open(io.BytesIO(dual.tobytes())) as combined:
                    page = combined.pages[0].obj
                    notes = {
                        str(annot.Contents): annot
                        for annot in page.Annots
                        if annot.Subtype == pikepdf.Name.Text
                    }
                    popups = {
                        annot.objgen: annot
                        for annot in page.Annots
                        if annot.Subtype == pikepdf.Name.Popup
                    }
                    self.assertEqual(set(notes), {"Author note", "Reviewer note"})
                    self.assertEqual(len(popups), 2)
                    names = [str(note.NM) for note in notes.values() if "/NM" in note]
                    self.assertEqual(len(names), len(set(names)))
                    for doc, message, offset in (
                        (source, "Author note", (320, 60)),
                        (mono, "Reviewer note", (0, 0)),
                    ):
                        original_page = doc[0]
                        original_note = original_page.first_annot
                        bounds = original_note.rect * original_page.rotation_matrix
                        x, y = offset
                        self.assertEqual(
                            tuple(notes[message].Rect),
                            (
                                bounds.x0 + x,
                                420 - (bounds.y1 + y),
                                bounds.x1 + x,
                                420 - (bounds.y0 + y),
                            ),
                        )
                        note = notes[message]
                        self.assertEqual(note.P.objgen, page.objgen)
                        self.assertEqual(note.F, original_note.flags)
                        popup = popups[note.Popup.objgen]
                        self.assertEqual(popup.Parent.objgen, note.objgen)
                        self.assertEqual(popup.P.objgen, page.objgen)
                        with pikepdf.open(io.BytesIO(doc.tobytes())) as original:
                            original_text = next(
                                a
                                for a in original.pages[0].Annots
                                if a.Subtype == pikepdf.Name.Text
                            )
                            self.assertEqual(
                                note.AP.N.read_bytes(), original_text.AP.N.read_bytes()
                            )

    def test_failed_appearance_save_does_not_produce_a_note_restore_plan(self):
        with fitz.open() as source, ExitStack() as resources:
            page = source.new_page(width=300, height=400)
            page.insert_text((40, 80), "Source page")
            page.add_text_annot((80, 110), "Keep original note")
            with patch.object(
                pikepdf.Pdf,
                "flatten_annotations",
                side_effect=pikepdf.PdfError("unreadable appearance"),
            ):
                view, notes = display_panel(source, resources)
            self.assertIs(view, source)
            self.assertIsNone(notes)
            self.assertEqual(page.first_annot.info["content"], "Keep original note")

    def test_stock_babel_compositor_preserves_interactive_links_with_the_bridge(self):
        from babeldoc.document_il.backend.pdf_creater import PDFCreater

        writer = object.__new__(source_preserving_pdf_creator(PDFCreater))
        uri = "mailto:author@example.org"
        config = SimpleNamespace(dual_translate_first=False, input_file="source.pdf")
        with fitz.open() as source, fitz.open() as mono:
            original = source.new_page(width=300, height=360)
            original.insert_text((10, 20), "original")
            original.insert_link(
                {"kind": fitz.LINK_URI, "uri": uri, "from": fitz.Rect(10, 10, 80, 25)}
            )
            source.reload_page(original)
            source.set_page_labels([{"startpage": 0, "style": "D", "firstpagenum": 7}])
            mono.new_page(width=300, height=400).insert_text((10, 20), "translated")
            with writer.create_side_by_side_dual_pdf(
                source, mono, "unused.pdf", config
            ) as dual:
                with fitz.open(stream=dual.tobytes(), filetype="pdf") as reopened:
                    (link,) = reopened[0].get_links()
                    self.assertEqual(link["uri"], uri)
                    # Stock BabelDOC centers the shorter source panel.
                    self.assertEqual(tuple(link["from"]), (10, 30, 80, 45))
                    self.assertEqual(reopened[0].get_label(), "7")

    def test_side_by_side_includes_screen_markup_and_widget_appearance(self):
        from babeldoc.document_il.backend.pdf_creater import PDFCreater

        writer = object.__new__(source_preserving_pdf_creator(PDFCreater))
        config = SimpleNamespace(dual_translate_first=False, input_file="source.pdf")
        with fitz.open() as source:
            page = source.new_page(width=300, height=400)
            page.insert_text((24, 38), "Page text")
            visible = page.add_rect_annot(fitz.Rect(100, 80, 155, 121))
            visible.set_colors(fill=(0.25, 0.65, 0.5))
            visible.update()
            print_only = page.add_rect_annot(fitz.Rect(100, 200, 155, 241))
            print_only.set_colors(fill=(1, 0, 1))
            print_only.set_flags(fitz.PDF_ANNOT_IS_NO_VIEW | fitz.PDF_ANNOT_IS_PRINT)
            print_only.update()
            field = fitz.Widget()
            field.rect = fitz.Rect(20, 140, 150, 160)
            field.field_name = "status"
            field.field_value = "Verified"
            field.field_type = fitz.PDF_WIDGET_TYPE_TEXT
            field.fill_color = (0.9, 0.9, 0.95)
            page.add_widget(field)
            page.set_rotation(90)

            with fitz.open(stream=source.tobytes(), filetype="pdf") as mono:
                expected = source[0].get_pixmap(alpha=False)
                with writer.create_side_by_side_dual_pdf(
                    source, mono, "unused.pdf", config
                ) as dual:
                    for offset in (0, source[0].rect.width):
                        clip = source[0].rect + (offset, 0, offset, 0)
                        self.assertEqual(
                            dual[0].get_pixmap(clip=clip).digest, expected.digest
                        )
                self.assertEqual(source[0].first_widget.field_value, "Verified")
                self.assertEqual(mono[0].first_widget.field_value, "Verified")
                self.assertEqual(len(list(source[0].annots())), 2)

    def test_stock_babel_alternating_preserves_labels_and_goto_coordinates(self):
        from babeldoc.document_il.backend.pdf_creater import PDFCreater

        writer = object.__new__(source_preserving_pdf_creator(PDFCreater))
        config = SimpleNamespace(dual_translate_first=False)
        with (
            TemporaryDirectory() as temporary,
            fitz.open() as source,
            fitz.open() as mono,
        ):
            path = Path(temporary) / "source.pdf"
            for document in (source, mono):
                document.new_page(width=300, height=360).insert_text((10, 20), "first")
                document.new_page(width=300, height=400).insert_text((10, 20), "second")
                first = document[0]
                first.insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "page": 1,
                        "to": fitz.Point(90, 120),
                        "from": fitz.Rect(10, 10, 80, 25),
                    }
                )
                document.reload_page(first)
            source.set_page_labels([{"startpage": 0, "style": "D", "firstpagenum": 7}])
            source.save(path)

            with writer.create_alternating_pages_dual_pdf(path, mono, config) as dual:
                with fitz.open(stream=dual.tobytes(), filetype="pdf") as reopened:
                    self.assertEqual(
                        [page.get_label() for page in reopened], ["7", "7", "8", "8"]
                    )
                    for page_index in (0, 1):
                        (link,) = reopened[page_index].get_links()
                        self.assertEqual(link["page"], 2 + page_index)
                        self.assertEqual(link["to"], fitz.Point(90, 120))

    @unittest.skipUnless(
        hasattr(fitz.Page, "remove_rotation"), "requires rotation normalization"
    )
    def test_rotated_cropped_pages_keep_the_displayed_orientation(self):
        from babeldoc.document_il.backend.pdf_creater import PDFCreater

        writer = object.__new__(source_preserving_pdf_creator(PDFCreater))
        config = SimpleNamespace(dual_translate_first=False, input_file="source.pdf")
        with fitz.open() as source, fitz.open() as mono:
            for rotation in (90, 180, 270):
                page = source.new_page(width=300, height=400)
                page.set_mediabox(fitz.Rect(-40, -20, 260, 380))
                page.insert_text((20, 100), "original text oriented by page rotation")
                page.set_cropbox(fitz.Rect(-30, 15, 240, 375))
                page.set_rotation(rotation)
            mono.insert_pdf(source)
            with writer.create_side_by_side_dual_pdf(
                source, mono, "unused.pdf", config
            ) as dual:
                for index, rotation in enumerate((90, 180, 270)):
                    with self.subTest(rotation=rotation):
                        original_page, mono_page, dual_page = (
                            source[index],
                            mono[index],
                            dual[index],
                        )
                        width = original_page.rect.width
                        self.assertEqual(dual_page.rect.width, width * 2)
                        original = original_page.get_pixmap()
                        self.assertEqual(
                            dual_page.get_pixmap(clip=original_page.rect).digest,
                            original.digest,
                        )
                        translated_clip = mono_page.rect + (width, 0, width, 0)
                        self.assertEqual(
                            dual_page.get_pixmap(clip=translated_clip).digest,
                            original.digest,
                        )
                        self.assertEqual(original_page.rotation, rotation)
                        self.assertEqual(mono_page.rotation, rotation)

    def test_writer_is_restored_when_a_translation_fails(self):
        import babeldoc.high_level as high_level
        from pdf2zh.local_backends import babeldoc_layout_compatibility

        original = high_level.PDFCreater
        with (
            patch(
                "pdf2zh.local_backends._publication_identifier_rectangles",
                return_value={},
            ),
            patch("pdf2zh.local_backends._orcid_byline_rectangles", return_value={}),
            patch(
                "pdf2zh.local_backends.repeated_running_header_slots", return_value={}
            ),
            self.assertRaisesRegex(RuntimeError, "translation failed"),
        ):
            with babeldoc_layout_compatibility("source.pdf"):
                self.assertIsNot(high_level.PDFCreater, original)
                raise RuntimeError("translation failed")

        self.assertIs(high_level.PDFCreater, original)


if __name__ == "__main__":
    unittest.main()
