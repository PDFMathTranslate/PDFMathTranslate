"""Native AcroForm fields survive side-by-side page composition."""

from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path

import fitz
import pikepdf

from pdf2zh.pdf_geometry import display_panel_with_forms
from pdf2zh.pdf_panel_forms import restore_side_by_side_forms


def _write_repeated_field_pdf(path, value):
    flat_path = Path(path).with_name(f"{Path(path).stem}-flat.pdf")
    with fitz.open() as document:
        for index, rotation in enumerate((90, 0)):
            page = document.new_page(width=420, height=500)
            page.set_cropbox(fitz.Rect(20, 25, 400, 475))
            page.insert_text((38, 58), f"Panel page {index + 1}")
            page.draw_rect(
                fitz.Rect(48, 142, 220, 184),
                color=(0.1, 0.3, 0.7),
                fill=(0.9, 0.93, 0.98),
                width=1,
            )
            field = fitz.Widget()
            field.rect = fitz.Rect(55, 150, 210, 176)
            field.field_name = f"review_widget_{index}"
            field.field_type = fitz.PDF_WIDGET_TYPE_TEXT
            field.field_value = value
            field.text_color = (0.1, 0.1, 0.1)
            page.add_widget(field)
            page.set_rotation(rotation)
        document.save(flat_path)

    with pikepdf.open(flat_path) as document:
        children = list(document.Root.AcroForm.Fields)
        parent = document.make_indirect(
            pikepdf.Dictionary(
                T=pikepdf.String("review"),
                FT=pikepdf.Name.Tx,
                V=pikepdf.String(value),
                Kids=pikepdf.Array(children),
            )
        )
        for page, child in zip(document.pages, children, strict=True):
            child.Parent = parent
            child.P = page.obj
            for key in ("/T", "/FT", "/V"):
                del child[key]
        document.Root.AcroForm.Fields = pikepdf.Array([parent])
        document.Root.AcroForm.CO = pikepdf.Array([parent])
        document.save(path)
    flat_path.unlink()


def _compose_side_by_side(source_panel, translated_panel, *, translated_first):
    dual = fitz.open()
    for index in range(len(source_panel)):
        source_rect = source_panel[index].rect
        translated_rect = translated_panel[index].rect
        height = max(source_rect.height, translated_rect.height)
        width = source_rect.width + translated_rect.width
        page = dual.new_page(width=width, height=height)
        if translated_first:
            source_x = translated_rect.width
            translated_x = 0
        else:
            source_x = 0
            translated_x = source_rect.width
        page.show_pdf_page(
            fitz.Rect(source_x, 0, source_x + source_rect.width, source_rect.height),
            source_panel,
            index,
        )
        page.show_pdf_page(
            fitz.Rect(
                translated_x,
                0,
                translated_x + translated_rect.width,
                translated_rect.height,
            ),
            translated_panel,
            index,
        )
    return dual


def _widgets_by_language(document, translated_first):
    records = {"source": [], "translation": []}
    for page_index, page in enumerate(document):
        for widget in page.widgets() or ():
            midpoint = (widget.rect.x0 + widget.rect.x1) / 2
            if midpoint < page.rect.width / 2:
                if translated_first:
                    language = "translation"
                else:
                    language = "source"
            else:
                if translated_first:
                    language = "source"
                else:
                    language = "translation"
            records[language].append(
                (
                    page_index,
                    widget.field_name,
                    widget.field_value,
                    fitz.Rect(widget.rect),
                )
            )
    return records


class SideBySideFormTests(unittest.TestCase):
    def test_rotated_cropped_repeated_fields_remain_independent_and_editable(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.pdf"
            translated_path = Path(directory) / "translated.pdf"
            _write_repeated_field_pdf(source_path, "Source value")
            _write_repeated_field_pdf(translated_path, "Translated value")

            with (
                fitz.open(source_path) as source,
                fitz.open(translated_path) as translated,
            ):
                with ExitStack() as resources:
                    source_panel, source_notes, source_forms = display_panel_with_forms(
                        source,
                        resources,
                    )
                    (
                        translated_panel,
                        translated_notes,
                        translated_forms,
                    ) = display_panel_with_forms(translated, resources)
                    self.assertIsNone(source_notes)
                    self.assertIsNone(translated_notes)
                    self.assertIsNotNone(source_forms)
                    self.assertIsNotNone(translated_forms)

                    for translated_first in (False, True):
                        with self.subTest(translated_first=translated_first):
                            dual = _compose_side_by_side(
                                source_panel,
                                translated_panel,
                                translated_first=translated_first,
                            )
                            output = None
                            try:
                                output = restore_side_by_side_forms(
                                    source,
                                    translated,
                                    dual,
                                    (source_forms, translated_forms),
                                    translated_first=translated_first,
                                )
                                try:
                                    self.assertEqual(len(output), 2)
                                    for index in range(2):
                                        source_width = source_panel[index].rect.width
                                        translated_page = translated_panel[index]
                                        translated_width = translated_page.rect.width
                                        if translated_first:
                                            source_x = translated_width
                                            translated_x = 0
                                        else:
                                            source_x = 0
                                            translated_x = source_width
                                        for expected_document, x in (
                                            (source, source_x),
                                            (translated, translated_x),
                                        ):
                                            expected_page = expected_document[index]
                                            expected = expected_page.get_pixmap(
                                                alpha=False,
                                            )
                                            actual = output[index].get_pixmap(
                                                clip=fitz.Rect(
                                                    x,
                                                    0,
                                                    x + expected_page.rect.width,
                                                    expected_page.rect.height,
                                                ),
                                                alpha=False,
                                            )
                                            self.assertEqual(
                                                actual.digest,
                                                expected.digest,
                                                f"pixel mismatch on page {index + 1}",
                                            )

                                    records = _widgets_by_language(
                                        output,
                                        translated_first,
                                    )
                                    self.assertEqual(len(records["source"]), 2)
                                    self.assertEqual(len(records["translation"]), 2)
                                    names = {}
                                    for language, expected in (
                                        ("source", "Source value"),
                                        ("translation", "Translated value"),
                                    ):
                                        widgets = records[language]
                                        self.assertEqual(
                                            {
                                                page_index
                                                for page_index, _, _, _ in widgets
                                            },
                                            {0, 1},
                                        )
                                        self.assertEqual(
                                            {value for _, _, value, _ in widgets},
                                            {expected},
                                        )
                                        self.assertEqual(
                                            len({name for _, name, _, _ in widgets}),
                                            1,
                                        )
                                        names[language] = widgets[0][1]
                                    self.assertNotEqual(
                                        names["source"],
                                        names["translation"],
                                    )

                                    for language, value in (
                                        ("source", "Edited source"),
                                        ("translation", "Edited translation"),
                                    ):
                                        page = output[0]
                                        for widget in page.widgets() or ():
                                            midpoint = (
                                                widget.rect.x0 + widget.rect.x1
                                            ) / 2
                                            if midpoint < page.rect.width / 2:
                                                widget_language = (
                                                    "translation"
                                                    if translated_first
                                                    else "source"
                                                )
                                            else:
                                                widget_language = (
                                                    "source"
                                                    if translated_first
                                                    else "translation"
                                                )
                                            if widget_language == language:
                                                widget.field_value = value
                                                widget.update()
                                                break
                                        else:
                                            self.fail(
                                                f"missing {language} widget on page 1"
                                            )
                                    with fitz.open(
                                        stream=output.tobytes(),
                                        filetype="pdf",
                                    ) as reopened:
                                        reopened_records = _widgets_by_language(
                                            reopened,
                                            translated_first,
                                        )
                                        source_values = {
                                            value
                                            for _, _, value, _ in reopened_records[
                                                "source"
                                            ]
                                        }
                                        translated_values = {
                                            value
                                            for _, _, value, _ in reopened_records[
                                                "translation"
                                            ]
                                        }
                                        self.assertEqual(
                                            source_values,
                                            {"Edited source"},
                                        )
                                        self.assertEqual(
                                            translated_values,
                                            {"Edited translation"},
                                        )
                                finally:
                                    if output is not None:
                                        output.close()
                            finally:
                                if dual is not output:
                                    dual.close()


if __name__ == "__main__":
    unittest.main()
