import unittest

import fitz

from pdf2zh.retain_ink import apply_text_fill, source_text_fills


class RetainInkTests(unittest.TestCase):
    def test_only_matching_uniform_source_text_supplies_a_fill(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((20, 30), "Uniform", color=(1, 0, 0))
            page.insert_text((68, 30), "black", color=(0, 0, 0))
            item = dict(
                item_id="i",
                source_text="Uniform",
                translated_text="红色",
                bbox=[18, 12, 63, 36],
            )
            self.assertEqual(source_text_fills(page, [item]), {"i": "ff0000"})
            for extra in (
                dict(bbox=[18, 12, 110, 36], source_text="Uniform black"),
                dict(source_text="Different"),
                dict(bbox=[20, 20, 37, 36]),
            ):
                self.assertEqual(source_text_fills(page, [dict(item, **extra)]), {})

    def test_light_ink_on_dark_source_needs_a_matching_background(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.draw_rect((10, 8, 100, 45), fill=(0, 0, 0))
            page.insert_text((20, 30), "White", color=(1, 1, 1))
            item = dict(
                item_id="i",
                source_text="White",
                translated_text="白色",
                bbox=[10, 8, 100, 45],
            )
            self.assertEqual(source_text_fills(page, [item]), {})

    def test_style_is_local_to_the_placed_block(self):
        typ = "#let body = [hello]\n#context {\n  place(top + left, dx: 10pt, body)\n}"
        result = apply_text_fill(typ, "ff0000")
        self.assertIn('#context {\n  set text(fill: rgb("ff0000"))\n  place', result)
