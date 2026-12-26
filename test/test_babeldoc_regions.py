"""Protected BabelDOC regions retain source ink without duplicating text."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import fitz

from pdf2zh import babeldoc_regions
from pdf2zh.babeldoc_export import source_preserving_pdf_creator
from pdf2zh.babeldoc_regions import restore_native_regions


class BabeldocRegionTests(unittest.TestCase):
    region = fitz.Rect(20, 70, 180, 145)

    def _layout(self):
        box = SimpleNamespace(x=20, y=95, x2=180, y2=170)
        return [
            SimpleNamespace(
                page_number=0,
                page_layout=[
                    SimpleNamespace(class_name="table", box=box),
                ],
            )
        ]

    def _document(self, size, body, table="Table ID-27"):
        document = fitz.open()
        page = document.new_page(width=220, height=240)
        page.insert_text((24, 44), body)
        page.insert_text((25, 100), table, fontsize=size)
        page.draw_line((24, 110), (172, 110), width=1.5 if size == 11 else 0.5)
        page.insert_text((24, 168), "Caption below the table")
        return document

    def test_native_table_restoration_preserves_caption_and_text_multiplicity(self):
        with (
            TemporaryDirectory() as directory,
            self._document(11, "Original body") as source,
            self._document(8, "Translated body") as translated,
        ):
            source_path = Path(directory) / "source.pdf"
            source.save(source_path)
            with restore_native_regions(
                source_path, translated, self._layout()
            ) as output:
                page = output[0]
                self.assertEqual(
                    page.get_pixmap(clip=self.region).digest,
                    source[0].get_pixmap(clip=self.region).digest,
                )
                text = page.get_text()
                self.assertEqual(text.count("Table ID-27"), 1)
                self.assertIn("Translated body", text)
                self.assertIn("Caption below the table", text)
                self.assertNotIn("Original body", text)
                for xref, *_ in page.get_xobjects():
                    if output.xref_is_stream(xref):
                        stream = output.xref_stream(xref)
                        self.assertNotIn(b"Original body", stream)
                        self.assertNotIn(
                            b"Original body".hex().encode(), stream.lower()
                        )
                self.assertNotEqual(
                    translated[0].get_pixmap(clip=self.region).digest,
                    page.get_pixmap(clip=self.region).digest,
                )

    def test_matching_table_hotspot_keeps_its_annotation_and_native_rules(self):
        with (
            TemporaryDirectory() as directory,
            self._document(11, "Source") as source,
            self._document(8, "Translation") as translated,
        ):
            link = {
                "kind": fitz.LINK_URI,
                "from": fitz.Rect(25, 88, 80, 101),
                "uri": "https://example.org/citation",
            }
            for document in (source, translated):
                document[0].insert_link(link)
            path = Path(directory) / "source.pdf"
            source.save(path)
            with (
                fitz.open(stream=translated.tobytes(), filetype="pdf") as baseline,
                restore_native_regions(path, baseline, self._layout()) as restored,
            ):
                self.assertEqual(restored[0].get_links(), baseline[0].get_links())
                self.assertEqual(restored[0].get_text().count("Table ID-27"), 1)
                for k in (1, 2, 3):
                    matrix = fitz.Matrix(k, k)
                    self.assertEqual(
                        source[0].get_pixmap(matrix=matrix, clip=self.region).digest,
                        restored[0].get_pixmap(matrix=matrix, clip=self.region).digest,
                    )

    def test_display_equation_restores_vector_fraction_in_transparency_group(self):
        layout = self._layout()
        layout[0].page_layout[0].class_name = "isolate_formula"
        with (
            TemporaryDirectory() as directory,
            fitz.open() as source,
            fitz.open() as translated,
        ):
            for document, text in (
                (source, "Original text"),
                (translated, "Translated text"),
            ):
                page = document.new_page(width=220, height=240)
                document.xref_set_key(
                    page.xref, "Group", "<</S/Transparency/CS/DeviceRGB/I true>>"
                )
                page.insert_text((72, 98), "a + b", fontsize=11)
                page.insert_text((75, 113), "2.5", fontsize=11)
                page.insert_text((20, 165), text)
            source[0].draw_line((68.75, 101.125), (101.75, 101.125), width=0.398)
            path = Path(directory) / "equation.pdf"
            source.save(path)
            with (
                fitz.open(stream=translated.tobytes(), filetype="pdf") as baseline,
                restore_native_regions(path, baseline, layout) as restored,
            ):
                self.assertEqual(restored[0].get_text().count("a + b"), 1)
                self.assertIn("Translated text", restored[0].get_text())
                for scale in (1, 2, 3):
                    matrix = fitz.Matrix(scale, scale)
                    self.assertEqual(
                        source[0].get_pixmap(matrix=matrix, clip=self.region).digest,
                        restored[0].get_pixmap(matrix=matrix, clip=self.region).digest,
                    )
                    outside = fitz.Rect(0, 146, 220, 240)
                    self.assertEqual(
                        baseline[0].get_pixmap(matrix=matrix, clip=outside).digest,
                        restored[0].get_pixmap(matrix=matrix, clip=outside).digest,
                    )

    def test_cropped_page_does_not_embed_source_text_outside_the_crop(self):
        with (
            TemporaryDirectory() as directory,
            self._document(11, "Original body") as source,
            self._document(8, "Translated body") as translated,
        ):
            path = Path(directory) / "source.pdf"
            crop = fitz.Rect(10, 48, 205, 230)
            source[0].set_cropbox(crop)
            translated[0].set_cropbox(crop)
            source.save(path)
            layout = self._layout()
            # The detector coordinates are relative to the displayed CropBox.
            layout[0].page_layout[0].box = SimpleNamespace(x=10, y=85, x2=170, y2=160)
            with restore_native_regions(path, translated, layout) as output:
                self.assertEqual(output[0].cropbox, crop)
                self.assertEqual(output[0].get_text().count("Table ID-27"), 1)
                for xref, *_ in output[0].get_xobjects():
                    if output.xref_is_stream(xref):
                        stream = output.xref_stream(xref)
                        self.assertNotIn(b"Original body", stream)
                        self.assertNotIn(
                            b"Original body".hex().encode(), stream.lower()
                        )

    def test_textless_figure_cover_does_not_rewrite_the_translated_page(self):
        with (
            TemporaryDirectory() as directory,
            self._document(11, "Original body", table="") as source,
            self._document(8, "Translated body", table="") as translated,
        ):
            path = Path(directory) / "source.pdf"
            source.save(path)
            layout = self._layout()
            layout[0].page_layout[0].class_name = "figure"
            with patch.object(
                babeldoc_regions, "_redact_text", wraps=babeldoc_regions._redact_text
            ) as redact:
                with restore_native_regions(path, translated, layout) as output:
                    self.assertEqual(
                        output[0].get_pixmap(clip=self.region).digest,
                        source[0].get_pixmap(clip=self.region).digest,
                    )
                    self.assertEqual(output[0].get_text(), translated[0].get_text())
                # Only the isolated source used for the graft strips text.
                redact.assert_called_once()
                self.assertFalse(redact.call_args.kwargs["fill"])

    def test_rejected_page_does_not_discard_other_verified_pages(self):
        with (
            TemporaryDirectory() as directory,
            self._document(11, "Original body") as source,
            self._document(8, "Translated body") as translated,
        ):
            for document in (source, translated):
                with fitz.open(stream=document.tobytes(), filetype="pdf") as duplicate:
                    document.insert_pdf(duplicate)
                    document.insert_pdf(duplicate)
            translated.set_toc([[1, "Table details", 2]])
            path = Path(directory) / "source.pdf"
            source.save(path)
            layout = [
                SimpleNamespace(
                    page_number=i, page_layout=self._layout()[0].page_layout
                )
                for i in range(3)
            ]
            insert_native = babeldoc_regions._insert_native_region

            def fail_after_edit(target, source, index, rect):
                return insert_native(target, source, index, rect) and index != 1

            with patch.object(
                babeldoc_regions, "_insert_native_region", side_effect=fail_after_edit
            ):
                with restore_native_regions(path, translated, layout) as output:
                    for i in (0, 2):
                        self.assertEqual(
                            output[i].get_pixmap(clip=self.region).digest,
                            source[i].get_pixmap(clip=self.region).digest,
                        )
                    self.assertEqual(
                        output[1].get_pixmap().digest, translated[1].get_pixmap().digest
                    )
                    self.assertEqual(output[1].get_text(), translated[1].get_text())
                    self.assertEqual(output.get_toc(), translated.get_toc())

    def test_changed_text_straddling_caption_and_existing_redaction_are_excluded(self):
        for kind in (
            "translated table",
            "crossing caption",
            "pending redaction",
            "link",
        ):
            with (
                self.subTest(kind=kind),
                TemporaryDirectory() as directory,
                self._document(11, "Original body") as source,
                self._document(
                    8,
                    "Translated body",
                    table=(
                        "Different table"
                        if kind == "translated table"
                        else "Table ID-27"
                    ),
                ) as translated,
            ):
                source_path = Path(directory) / "source.pdf"
                source.save(source_path)
                page = translated[0]
                if kind == "crossing caption":
                    page.insert_text((25, 146), "Translated line intersects the table")
                if kind == "pending redaction":
                    page.add_redact_annot(fitz.Rect(20, 25, 105, 47))
                if kind == "link":
                    page.insert_link(
                        {
                            "kind": fitz.LINK_URI,
                            "from": fitz.Rect(25, 93, 65, 107),
                            "uri": "https://example.org/",
                        }
                    )
                    translated.reload_page(page)
                self.assertIsNone(
                    restore_native_regions(source_path, translated, self._layout())
                )

    def test_writer_reuses_one_restored_document_for_mono_and_dual(self):
        observed = []

        class Writer:
            def write(self, config):
                self.save_pdf_with_timeout(self.pdf, "mono.pdf", config, tag="mono")
                return self.create_side_by_side_dual_pdf(
                    [], self.pdf, "dual.pdf", config
                )

            @staticmethod
            def save_pdf_with_timeout(pdf, output_path, config, **options):
                observed.append(pdf)

            def create_side_by_side_dual_pdf(self, source, translated, output, config):
                observed.append(translated)
                return []

        bridge = source_preserving_pdf_creator(Writer)()
        bridge.docs = SimpleNamespace(page=self._layout())
        config = SimpleNamespace(input_file="source.pdf")
        with self._document(11, "Source") as fixture:
            bridge.pdf = fixture
            # Close ownership is exercised by the bridge; use a separate
            # document so the fixture's context manager still owns its input.
            restored = fitz.open(stream=fixture.tobytes(), filetype="pdf")
            with (
                patch(
                    "pdf2zh.babeldoc_export.restore_native_regions",
                    return_value=restored,
                ) as restore,
                patch(
                    "pdf2zh.babeldoc_export.display_panel_with_forms",
                    side_effect=lambda pdf, _, **kwargs: (pdf, None, None),
                ),
            ):
                bridge.write(config)
            restore.assert_called_once_with("source.pdf", fixture, bridge.docs.page)
            self.assertEqual(observed, [restored, restored])
            self.assertTrue(restored.is_closed)


if __name__ == "__main__":
    unittest.main()
