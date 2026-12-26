import unittest
from types import SimpleNamespace as Obj

from babeldoc.document_il import Box

from pdf2zh.babeldoc_indent import (
    restore_indented_line,
    source_column_indents,
    source_indented_line,
)


class BabeldocIndentTests(unittest.TestCase):
    def setUp(self):
        self.source_lines = [
            Box(52, 600, 241, 609),
            Box(40, 588, 242, 597),
            Box(40, 576, 213, 585),
        ]
        self.paragraph = Obj(
            layout_label="plain text",
            first_line_indent=True,
            vertical=False,
            pdf_paragraph_composition=[
                Obj(pdf_line=Obj(box=b)) for b in self.source_lines
            ],
        )
        self.page = Obj(
            cropbox=Obj(box=Box(0, 0, 612, 792)), pdf_paragraph=[self.paragraph]
        )
        self.anchor = source_indented_line(self.paragraph)

    def translated_rows(self):
        chars = [
            Obj(
                box=Box(x, y, x + 9, y + 9),
                visual_bbox=Obj(box=Box(x, y, x + 8, y + 8)),
            )
            for x, y in [(58, 601), (67, 601), (40, 589)]
        ]
        self.paragraph.pdf_paragraph_composition = [Obj(pdf_character=c) for c in chars]
        return chars

    def test_continuation_lines_define_source_margin(self):
        self.assertEqual(self.anchor, (52, 600, 241, 609))
        self.source_lines[2].x = 47
        self.assertIsNone(source_indented_line(self.paragraph))

    def test_only_the_first_translated_row_and_its_visual_boxes_move(self):
        chars = self.translated_rows()
        self.page.pdf_figure = [Obj(box=Box(0.06, 0.06, 612.16, 792.12))]
        restore_indented_line(self.paragraph, self.page, self.anchor)
        self.assertEqual([c.box.x for c in chars], [52, 61, 40])
        self.assertEqual([c.visual_bbox.box.x for c in chars], [52, 61, 40])
        self.assertEqual([c.box.y for c in chars], [601, 601, 589])

    def test_short_source_and_scaled_glyphs_keep_the_column_indent(self):
        examples = source_column_indents([self.paragraph])
        self.paragraph.pdf_paragraph_composition.pop()
        self.assertIsNone(source_indented_line(self.paragraph))
        anchor = source_indented_line(self.paragraph, examples)
        self.assertEqual(anchor, self.anchor)
        chars = self.translated_rows()
        for c in chars[:2]:
            c.box.y = 604
        restore_indented_line(self.paragraph, self.page, anchor)
        self.assertEqual([c.box.x for c in chars], [52, 61, 40])
        self.assertEqual(chars[0].box.y, 604)

    def test_protected_ink_stops_a_horizontal_move(self):
        chars = self.translated_rows()
        self.page.pdf_figure = [Obj(box=Box(51, 602, 55, 606))]
        restore_indented_line(self.paragraph, self.page, self.anchor)
        self.assertEqual(chars[0].box.x, 58)
