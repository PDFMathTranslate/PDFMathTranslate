from types import SimpleNamespace as Obj
import unittest

import fitz
from babeldoc.document_il import Box

from pdf2zh.babeldoc_baseline import body_baseline_anchor, restore_body_baseline
from pdf2zh.retain_baseline import _shift


class BodyBaselineTests(unittest.TestCase):
    def test_babel_moves_all_rows_by_the_same_amount(self):
        first = Obj(box=Box(15, 81, 25, 89))
        paragraph = Obj(
            box=Box(10, 60, 70, 91),
            layout_label="plain text",
            pdf_paragraph_composition=[Obj(pdf_line=Obj(pdf_character=[first]))],
        )
        anchor = body_baseline_anchor(paragraph)
        paragraph.scale = 0.8
        chars = [
            Obj(box=Box(15, y, 23, y + 7), visual_bbox=Obj(box=Box(15, y, 22, y + 6)))
            for y in [83, 70]
        ]
        paragraph.pdf_paragraph_composition = [Obj(pdf_character=c) for c in chars]
        page = Obj(
            cropbox=Obj(box=Box(0, 0, 100, 100)),
            pdf_paragraph=[paragraph],
            pdf_figure=[Obj(box=Box(14, 68, 18, 70))],
        )
        restore_body_baseline(paragraph, page, anchor)
        self.assertEqual([c.box.y for c in chars], [83, 70])
        page.pdf_figure = []
        restore_body_baseline(paragraph, page, anchor)
        self.assertEqual([c.box.y for c in chars], [81, 68])
        self.assertEqual([c.visual_bbox.box.y2 for c in chars], [87, 74])

    def test_retain_requires_the_whole_translated_block_and_clear_ink(self):
        bounds = [10, 10, 60, 61]
        ink = [(10, 10, 59, 20), (10, 35, 58, 45)]
        anchor = (bounds, 15, ink, "首行正文")
        lines = [(ink[0], 17, "首行"), (ink[1], 42, "正文")]
        rect = fitz.Rect(0, 0, 100, 100)
        self.assertIsNone(_shift(lines[:1], anchor, [], [], rect))
        self.assertIsNone(_shift(lines, anchor, [*ink, (20, 8, 50, 9)], [], rect))
        self.assertIsNone(_shift(lines, anchor, [], [(10, 8, 11, 15)], rect))
        taken = []
        self.assertEqual(_shift(lines, anchor, ink, taken, rect), -2)
        self.assertEqual(taken, [(10, 8, 59, 45)])
        self.assertIsNone(_shift(lines + lines, anchor, ink, [], rect))
