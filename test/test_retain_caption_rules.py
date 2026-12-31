"""Regression tests for source-aligned caption clearance above publisher rules."""

from copy import deepcopy
import unittest

import fitz

from pdf2zh.retain_worker import caption_bottoms_above_rules


class RetainCaptionRuleTests(unittest.TestCase):
    def draw_rule(self, page, *, x0=42.52, x1=292.0):
        page.draw_rect(
            fitz.Rect(x0, 307.39, x1, 308.86),
            color=None,
            fill=(0, 0, 0),
        )

    @staticmethod
    def csr_caption():
        return {
            "item_id": "csr-p4-fig4-caption",
            "page_idx": 3,
            "layout_role": "caption",
            "bbox": [
                42.51969528198242,
                244.37086486816406,
                292.0033264160156,
                302.8719177246094,
            ],
            "source_font_size_pt": 7.47,
            "source_text": "Figure 4. Example caption text.",
        }

    def test_csr_figure_caption_receives_one_point_rule_clearance_without_geometry_edits(
        self,
    ):
        caption = self.csr_caption()
        items = [caption]
        source_items = deepcopy(items)
        with fitz.open() as document:
            page = document.new_page(width=600, height=800)
            self.draw_rule(page)

            bottoms = caption_bottoms_above_rules(page, items)

        self.assertEqual(items, source_items)
        self.assertAlmostEqual(bottoms[caption["item_id"]], 306.39, places=2)
        self.assertAlmostEqual(307.39 - bottoms[caption["item_id"]], 1.0, places=4)
        self.assertAlmostEqual(
            bottoms[caption["item_id"]] - caption["bbox"][1],
            62.01913513183594,
            places=4,
        )

    def test_far_rule_other_column_rule_and_nearby_source_text_are_rejected(self):
        caption = self.csr_caption()
        with fitz.open() as document:
            far_rule_page = document.new_page(width=600, height=800)
            self.draw_rule(far_rule_page)
            far_caption = {**caption, "bbox": [*caption["bbox"][:3], 298.0]}
            self.assertEqual(
                caption_bottoms_above_rules(far_rule_page, [far_caption]), {}
            )

            other_column_page = document.new_page(width=600, height=800)
            self.draw_rule(other_column_page, x0=315.0, x1=555.0)
            self.assertEqual(
                caption_bottoms_above_rules(other_column_page, [caption]), {}
            )

            nearby_text_page = document.new_page(width=600, height=800)
            self.draw_rule(nearby_text_page)
            neighbor = {
                "item_id": "csr-p4-nearby-source-text",
                "layout_role": "paragraph",
                "bbox": [291.5, 304.5, 350.0, 312.0],
            }
            items = [caption, neighbor]
            source_items = deepcopy(items)
            self.assertEqual(caption_bottoms_above_rules(nearby_text_page, items), {})
            self.assertEqual(items, source_items)

    def test_constrained_caption_font_floor_stays_within_native_seven_to_eight_points(
        self,
    ):
        from pdf2zh.retain_audit import caption_font_floor

        for source_size, expected in (
            (6.0, 7.0),
            (7.47, 7.47),
            (8.0, 8.0),
            (9.2, 8.0),
            (None, 8.0),
        ):
            with self.subTest(source_size=source_size):
                item = {**self.csr_caption(), "source_font_size_pt": source_size}
                self.assertEqual(caption_font_floor(item), expected)

    def test_caption_line_spacing_matches_source_lines(self):
        from pdf2zh.retain_worker import local_block_typography

        item = {
            **self.csr_caption(),
            "source_nodes": [
                {"bbox": [42.52, 611.117, 68.38, 618.589]},
                {"bbox": [75.86, 611.123, 291.94, 618.595]},
                {"bbox": [42.52, 621.101, 291.93, 629.316]},
            ],
        }
        actual_size, actual_leading = local_block_typography(item, 8.5, 0.35)
        self.assertEqual(actual_size, 8)
        self.assertAlmostEqual(actual_leading, 9.978 / 8 - 1, places=3)

    def test_caption_without_multiline_source_keeps_readable_fallback_leading(self):
        from pdf2zh.retain_worker import local_block_typography

        actual_size, actual_leading = local_block_typography(
            self.csr_caption(), 8.5, 0.2
        )
        self.assertEqual(actual_size, 8)
        self.assertEqual(actual_leading, 0.35)

    def test_single_line_caption_uses_source_page_centering_evidence(self):
        from pdf2zh.retain_worker import (
            has_typst_hanging_cjk_caption_terminator,
            is_centered_single_line_caption,
            typst_hanging_punctuation_center_shift_pt,
        )

        centered = {
            "item_id": "p3-b0-g0",
            "layout_role": "caption",
            "bbox": [210.011, 404.745, 401.990, 414.708],
            "lines": [{"bbox": [210.011, 404.745, 401.990, 414.708]}],
        }
        self.assertTrue(is_centered_single_line_caption(centered, 612.0))
        self.assertFalse(
            is_centered_single_line_caption(
                {**centered, "bbox": [200, 405, 390, 415]}, 612.0
            )
        )
        self.assertFalse(
            is_centered_single_line_caption(
                {
                    **centered,
                    "lines": [*centered["lines"], {"bbox": [210, 416, 402, 426]}],
                },
                612.0,
            )
        )

        self.assertTrue(
            has_typst_hanging_cjk_caption_terminator("图1:Transformer模型架构。")
        )
        self.assertTrue(has_typst_hanging_cjk_caption_terminator("图1:模型架构{v1}。"))
        self.assertFalse(
            has_typst_hanging_cjk_caption_terminator("图1:Transformer model.")
        )
        self.assertFalse(
            has_typst_hanging_cjk_caption_terminator("Transformer 模型架构")
        )
        self.assertAlmostEqual(
            typst_hanging_punctuation_center_shift_pt("模型架构。", 8.5656),
            2.1414,
            places=4,
        )
        self.assertEqual(
            typst_hanging_punctuation_center_shift_pt("model.", 8.5656), 0.0
        )


if __name__ == "__main__":
    unittest.main()
