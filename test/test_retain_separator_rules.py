"""Real PDF rules must survive flow planning and remain independently audited."""

import unittest
import fitz
from pdf2zh.retain_audit import preserved_horizontal_rules, page_quality
from pdf2zh.retain_worker import source_obstacles_with_rules


class SeparatorRuleTests(unittest.TestCase):
    def test_zero_height_stroke_is_an_obstacle_with_painted_thickness(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.draw_line((315, 460), (555, 460), width=0.5, color=(0, 0, 1))
            rules = preserved_horizontal_rules(page)
            self.assertEqual(rules, [[315.0, 459.75, 555.0, 460.25]])
            obstacles = source_obstacles_with_rules(page, [], [])
            self.assertEqual(obstacles, [(315.0, 458.75, 555.0, 461.25)])

    def test_filled_separator_survives_missing_clustered_drawings(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.draw_rect((315, 460, 555, 460.5), color=None, fill=(0, 0, 1))
            original = [(315, 100, 555, 375)]
            obstacles = source_obstacles_with_rules(
                page, [[315, 377, 555, 456], [315, 470, 555, 755]], original
            )
            self.assertEqual(len(obstacles), 2)
            self.assertEqual(obstacles[1], (315.0, 459.0, 555.0, 461.5))
            self.assertEqual(len(original), 1)

    def test_erased_or_short_drawing_does_not_block_flow(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.draw_line((315, 460), (555, 460), width=0.5)
            page.draw_line((10, 30), (20, 30), width=0.5)
            self.assertEqual(
                preserved_horizontal_rules(page, [[310, 450, 560, 470]]), []
            )

    def test_audit_flags_crossing_but_not_clearance(self):
        item = {
            "item_id": "p1-b0-g0",
            "page_idx": 0,
            "source_text": "Cells survived.",
            "translated_text": "细胞存活。",
            "bbox": [315, 470, 555, 755],
            "quality": {},
            "inline_math": [],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": [315, 458, 555, 755],
            "cover_bbox": item["bbox"],
            "actual_bbox": [315, 458, 555, 650],
            "font_size_pt": 10,
            "text": "细胞存活。",
        }
        rules = [[315, 460, 555, 460.5]]
        report = page_quality(
            1, fitz.Rect(0, 0, 600, 800), [item], [obs], preserved_rules=rules
        )
        self.assertIn("preserved_rule_collision", [i["type"] for i in report["issues"]])
        obs["actual_bbox"] = [315, 463, 555, 655]
        report = page_quality(
            1, fitz.Rect(0, 0, 600, 800), [item], [obs], preserved_rules=rules
        )
        self.assertNotIn(
            "preserved_rule_collision", [i["type"] for i in report["issues"]]
        )
