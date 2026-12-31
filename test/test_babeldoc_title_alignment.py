from types import SimpleNamespace
import unittest

from babeldoc.document_il import Box

from pdf2zh.babeldoc_title import (
    center_translated_title,
    centered_title_source_anchor,
)
from pdf2zh.local_backends import _centered_caption_typesetting, _specific_layout_finder


class BabeldocTitleAlignmentTests(unittest.TestCase):
    @staticmethod
    def _character(x0, x1, baseline, *, visual=True, vertical=False):
        glyph_box = Box(x0, baseline, x1, baseline + 15.494)
        visual_bbox = None
        if visual:
            visual_bbox = SimpleNamespace(
                box=Box(x0 + 0.2, baseline, x1 - 0.2, baseline + 12.0)
            )
        return SimpleNamespace(
            box=glyph_box,
            visual_bbox=visual_bbox,
            vertical=vertical,
        )

    @staticmethod
    def _page(paragraphs=(), *, page_number=0):
        return SimpleNamespace(
            page_number=page_number,
            cropbox=SimpleNamespace(box=Box(0, 0, 612, 792)),
            pdf_paragraph=list(paragraphs),
        )

    @classmethod
    def _source_title(cls, *, x0=211.488, x1=399.8935, baseline=629.957):
        characters = [
            cls._character(x0, x0 + 12.43, baseline),
            cls._character(x0 + 12.43, x1, baseline),
        ]
        line = SimpleNamespace(
            box=Box(x0, baseline, x1, baseline + 17.215), pdf_character=characters
        )
        paragraph = SimpleNamespace(
            layout_label="title",
            vertical=False,
            box=line.box,
            pdf_paragraph_composition=[
                SimpleNamespace(pdf_line=line, pdf_formula=None)
            ],
        )
        return paragraph

    def test_captures_only_a_centered_single_line_horizontal_title_on_page_one(self):
        paragraph = self._source_title()
        page = self._page([paragraph])

        anchor = centered_title_source_anchor(paragraph, page)

        self.assertAlmostEqual(anchor.center_x, 305.69075, places=5)
        self.assertAlmostEqual(anchor.baseline_y, 629.957, places=3)
        self.assertIsNone(
            centered_title_source_anchor(
                paragraph, self._page([paragraph], page_number=1)
            )
        )
        self.assertIsNone(
            centered_title_source_anchor(self._source_title(x0=40, x1=180), page)
        )
        self.assertIsNone(
            centered_title_source_anchor(self._source_title(baseline=397.219), page)
        )

        multiple = self._source_title()
        second_line = SimpleNamespace(
            box=Box(100, 610, 200, 625),
            pdf_character=[self._character(100, 200, 610)],
        )
        multiple.pdf_paragraph_composition.append(
            SimpleNamespace(pdf_line=second_line, pdf_formula=None)
        )
        self.assertIsNone(
            centered_title_source_anchor(multiple, self._page([multiple]))
        )

        vertical = self._source_title()
        vertical.pdf_paragraph_composition[0].pdf_line.pdf_character[0].vertical = True
        self.assertIsNone(
            centered_title_source_anchor(vertical, self._page([vertical]))
        )

    def test_typesetting_moves_a_single_translation_line_to_source_center_and_baseline(
        self,
    ):
        source = self._source_title()
        page = self._page([source])
        anchor = centered_title_source_anchor(source, page)
        first = self._character(303, 311, 631.679)
        second = self._character(311, 321.7, 631.679)
        translated = SimpleNamespace(
            layout_label="title",
            vertical=False,
            pdf_paragraph_composition=[
                SimpleNamespace(pdf_character=first, pdf_formula=None),
                SimpleNamespace(pdf_character=second, pdf_formula=None),
            ],
        )
        page.pdf_paragraph = [translated]
        translated._pdfmath_centered_title_anchor = anchor

        class Typesetting:
            def render_paragraph(self, paragraph, _page, _fonts):
                return paragraph

        wrapper = _centered_caption_typesetting(Typesetting)()
        wrapper.render_paragraph(translated, page, None)

        self.assertAlmostEqual((first.box.x + second.box.x2) / 2, 305.69075, places=5)
        self.assertAlmostEqual(first.box.y, 629.957, places=3)
        self.assertAlmostEqual(first.visual_bbox.box.x, first.box.x + 0.2, places=3)
        self.assertAlmostEqual(first.visual_bbox.box.y, first.box.y, places=3)

    def test_refuses_multiline_or_colliding_translation(self):
        source = self._source_title()
        page = self._page([source])
        anchor = centered_title_source_anchor(source, page)
        first = self._character(303, 311, 631.679)
        second = self._character(311, 321.7, 615.0)
        multiline = SimpleNamespace(
            pdf_paragraph_composition=[
                SimpleNamespace(pdf_character=first),
                SimpleNamespace(pdf_character=second),
            ]
        )
        before = (first.box.x, first.box.y, second.box.x, second.box.y)
        self.assertIsNone(center_translated_title(multiline, page, anchor))
        self.assertEqual((first.box.x, first.box.y, second.box.x, second.box.y), before)

        first = self._character(303, 311, 631.679)
        second = self._character(311, 321.7, 631.679)
        translated = SimpleNamespace(
            pdf_paragraph_composition=[
                SimpleNamespace(pdf_character=first),
                SimpleNamespace(pdf_character=second),
            ]
        )
        obstacle = SimpleNamespace(
            pdf_paragraph_composition=[
                SimpleNamespace(
                    pdf_character=self._character(296, 298, 630.0, visual=False)
                )
            ]
        )
        collision_page = self._page([translated, obstacle])
        before = (first.box.x, first.box.y, second.box.x, second.box.y)
        self.assertIsNone(center_translated_title(translated, collision_page, anchor))
        self.assertEqual((first.box.x, first.box.y, second.box.x, second.box.y), before)

    def test_layout_finder_records_source_title_anchor(self):
        paragraph = self._source_title()

        class Finder:
            def process_page(self, page):
                page.pdf_paragraph = [paragraph]
                return page

        page = self._page()
        _specific_layout_finder(Finder)().process_page(page)

        self.assertAlmostEqual(
            paragraph._pdfmath_centered_title_anchor.center_x, 305.69075, places=5
        )


if __name__ == "__main__":
    unittest.main()
