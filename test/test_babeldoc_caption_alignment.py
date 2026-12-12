from types import SimpleNamespace
import unittest

from babeldoc.document_il import Box

from pdf2zh.local_backends import (
    _centered_caption_anchor,
    _centered_caption_typesetting,
    _specific_layout_finder,
)


class BabeldocCaptionAlignmentTests(unittest.TestCase):
    @staticmethod
    def _paragraph(text="Figure 1: The Transformer architecture.", box=None):
        box = box or Box(210, 377, 402, 390)
        characters = [SimpleNamespace(char_unicode=character) for character in text]
        line = SimpleNamespace(box=box, pdf_character=characters)
        composition = SimpleNamespace(pdf_line=line, pdf_formula=None)
        return SimpleNamespace(
            layout_label="figure_caption",
            box=box,
            pdf_paragraph_composition=[composition],
        )

    @staticmethod
    def _page(figure_box=None):
        figures = [] if figure_box is None else [SimpleNamespace(box=figure_box)]
        return SimpleNamespace(
            pdf_figure=figures,
            page_layout=[],
        )

    def test_finds_center_of_adjacent_figure_for_centered_caption(self):
        paragraph = self._paragraph()
        page = self._page(Box(196, 398, 416, 720))

        self.assertEqual(_centered_caption_anchor(paragraph, page), (306, 220))

    def test_leaves_left_aligned_caption_unchanged(self):
        paragraph = self._paragraph(box=Box(210, 377, 370, 390))
        page = self._page(Box(196, 398, 416, 720))

        self.assertIsNone(_centered_caption_anchor(paragraph, page))

    def test_finder_records_source_figure_center_for_typesetting(self):
        paragraph = self._paragraph()

        class Finder:
            def process_page(self, page):
                page.pdf_paragraph = [paragraph]
                return page

        page = self._page(Box(196, 398, 416, 720))
        _specific_layout_finder(Finder)().process_page(page)

        self.assertEqual(paragraph._pdfmath_centered_caption_x, 306)
        self.assertEqual(paragraph._pdfmath_centered_caption_max_width, 220)

    def test_typesetting_centers_each_output_line_on_figure(self):
        first = SimpleNamespace(box=Box(210, 377, 230, 389), visual_bbox=None)
        second = SimpleNamespace(box=Box(230, 377, 250, 389), visual_bbox=None)
        third = SimpleNamespace(box=Box(210, 365, 230, 377), visual_bbox=None)
        paragraph = SimpleNamespace(
            _pdfmath_centered_caption_x=306,
            _pdfmath_centered_caption_max_width=220,
            pdf_paragraph_composition=[
                SimpleNamespace(pdf_character=character)
                for character in (first, second, third)
            ],
        )

        class Typesetting:
            def render_paragraph(self, _paragraph, _page, _fonts):
                return "rendered"

        rendered = _centered_caption_typesetting(Typesetting)()
        self.assertEqual(rendered.render_paragraph(paragraph, None, None), "rendered")
        self.assertEqual((first.box.x, second.box.x, third.box.x), (286, 306, 296))

    def test_does_not_move_a_caption_wider_than_its_figure(self):
        character = SimpleNamespace(box=Box(210, 377, 330, 389), visual_bbox=None)
        paragraph = SimpleNamespace(
            _pdfmath_centered_caption_x=306,
            _pdfmath_centered_caption_max_width=100,
            pdf_paragraph_composition=[SimpleNamespace(pdf_character=character)],
        )

        class Typesetting:
            def render_paragraph(self, _paragraph, _page, _fonts):
                return None

        _centered_caption_typesetting(Typesetting)().render_paragraph(
            paragraph, None, None
        )
        self.assertEqual(character.box, Box(210, 377, 330, 389))


if __name__ == "__main__":
    unittest.main()
