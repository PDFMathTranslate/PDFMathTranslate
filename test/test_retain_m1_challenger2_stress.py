"""Milestone 1 Iteration 2 Challenger 2 Stress Test Suite: Adaptive Leading & Bounded Repair.

Adversarial verification testing:
1. Paragraph overflowing into an obstacle that touches or slightly overlaps box.y1
   (e.g., box.y1 = 160.0, obstacle.y0 = 158.0, obstacle.y1 = 190.0):
   assert safe_gap == 0.0, content_bbox[3] <= 160.0, zero collision.
2. Paragraph overflowing near bottom page margin:
   assert content_bbox[3] <= page_bounds.y1 - TOLERANCE.
3. Single line text (N=1) with overflow:
   assert Round 1 makes zero adjustments, Round 2 triggers fallback preservation.
4. Multiline paragraph with excessive overflow (> physical leading compression capacity):
   assert Round 2 fallback preservation.
5. Ledger integrity and Document Quality Gate:
   assert 100% of nodes in ledger remain intact, zero critical defects, hard_failure == False.
6. Additional adversarial edge cases:
   - Caption and footnote role leading floors (0.35 / 0.30) under overlapping obstacle conditions.
   - Preserved region obstacles overlapping box.y1.
   - Zero-gap obstacle exactly at box.y1.
   - End-to-end document_quality with rendered layer PDF.
"""

from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
import fitz

from pdf2zh.retain_audit import (
    bounded_repair,
    document_quality,
    page_quality,
    _estimate_rendered_lines,
    area,
    TOLERANCE,
)


class TestChallenger2ObstacleCollisions(unittest.TestCase):
    """Adversarial stress testing of obstacles touching or overlapping box.y1."""

    def test_paragraph_overflow_into_overlapping_obstacle_zero_gap_and_zero_collision(
        self,
    ):
        """box.y1 = 160.0, obstacle.y0 = 158.0, obstacle.y1 = 190.0:

        assert safe_gap == 0.0, content_bbox[3] <= 160.0, zero collision with obstacle.
        """
        para_box = [50.0, 100.0, 250.0, 160.0]
        # Obstacle penetrates box.y1 by 2 pt (y0 = 158.0 < 160.0)
        obstacle_box = [50.0, 158.0, 250.0, 190.0]

        para_item = {
            "item_id": "p1-overlap-para",
            "page_idx": 0,
            "source_text": "Paragraph overflowing into slightly overlapping obstacle below.",
            "translated_text": "多行段落翻译文本，略微换行并向下溢出，下方障碍块轻微侵入当前边框（y0=158 vs y1=160）。包含多行正文内容。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [
                {"node_id": "n-ovl-1", "role": "paragraph", "original": "Source text."}
            ],
        }
        obs_item = {
            "item_id": "p1-overlap-obs",
            "page_idx": 0,
            "source_text": "Obstacle block overlapping upper boundary.",
            "translated_text": "障碍块，其顶部坐标为158，与段落底部160发生重叠。",
            "bbox": obstacle_box,
            "layout_role": "paragraph",
            "source_nodes": [
                {
                    "node_id": "n-obs-1",
                    "role": "paragraph",
                    "original": "Obstacle text.",
                }
            ],
        }

        # Actual bbox renders to 164.0 (4 pt overflow past box.y1 = 160.0)
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 164.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }
        obs_obs = {
            "paragraph_id": obs_item["item_id"],
            "content_bbox": obstacle_box,
            "cover_bbox": obstacle_box,
            "actual_bbox": obstacle_box,
            "text": obs_item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        page_rect = [0, 0, 300, 300]
        report = page_quality(1, page_rect, [para_item, obs_item], [para_obs, obs_obs])
        self.assertIn("text_overflow", {i["type"] for i in report["issues"]})

        spec = {
            "pages": {"0": [para_item, obs_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": para_item["item_id"],
                        "node_id": "n-ovl-1",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": obs_item["item_id"],
                        "node_id": "n-obs-1",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes), 1, "bounded_repair should propose adaptive leading adjustment"
        )
        self.assertEqual(changes[0]["action"], "adaptive_leading")

        override = revised["pages"]["0"][0]["render_override"]
        repaired_bbox = override["content_bbox"]

        # Assert content_bbox[3] <= 160.0 (no downward expansion into obstacle)
        self.assertLessEqual(
            repaired_bbox[3],
            160.0,
            f"content_bbox[3] {repaired_bbox[3]} expanded beyond box.y1 160.0",
        )

        # Leading must be compressed from 0.65 down towards floor >= 0.40
        self.assertLess(override["leading_em"], 0.65)
        self.assertGreaterEqual(override["leading_em"], 0.40)

        # Simulated re-audit: content fits within 160.0 without collision
        repaired_obs = dict(
            para_obs,
            content_bbox=repaired_bbox,
            actual_bbox=[50.0, 100.0, 250.0, 160.0],
        )
        post_report = page_quality(
            1, page_rect, [revised["pages"]["0"][0], obs_item], [repaired_obs, obs_obs]
        )
        post_issues = {i["type"] for i in post_report["issues"]}
        self.assertNotIn("text_overflow", post_issues)

    def test_paragraph_overflow_touching_obstacle_exactly_at_y1(self):
        """Obstacle directly touches box.y1 = 160.0 (obstacle.y0 = 160.0, obstacle.y1 = 190.0):

        safe_gap == 0.0, content_bbox[3] <= 160.0, zero collision (area == 0.0).
        """
        para_box = [50.0, 100.0, 250.0, 160.0]
        obstacle_box = [50.0, 160.0, 250.0, 190.0]  # y0 == 160.0 exactly

        para_item = {
            "item_id": "p1-touch-para",
            "page_idx": 0,
            "source_text": "Paragraph touching obstacle exactly at boundary.",
            "translated_text": "段落直接与下方障碍块零间隙贴合，y0=160.0恰好等于box.y1=160.0。多行正文内容。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-tch-1", "role": "paragraph"}],
        }
        obs_item = {
            "item_id": "p1-touch-obs",
            "page_idx": 0,
            "source_text": "Touching obstacle.",
            "translated_text": "贴合障碍块。",
            "bbox": obstacle_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-obs-tch", "role": "paragraph"}],
        }

        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 165.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }
        obs_obs = {
            "paragraph_id": obs_item["item_id"],
            "content_bbox": obstacle_box,
            "cover_bbox": obstacle_box,
            "actual_bbox": obstacle_box,
            "text": obs_item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, obs_item], [para_obs, obs_obs]
        )
        spec = {"pages": {"0": [para_item, obs_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)

        override = revised["pages"]["0"][0]["render_override"]
        repaired_bbox = override["content_bbox"]

        # Assert content_bbox[3] <= 160.0
        self.assertLessEqual(repaired_bbox[3], 160.0)
        # Assert area of intersection is strictly 0.0
        self.assertEqual(area(fitz.Rect(repaired_bbox) & fitz.Rect(obstacle_box)), 0.0)

    def test_preserved_region_obstacle_overlapping_box_y1(self):
        """Obstacle in preserved_regions overlapping box.y1 (e.g. figure or table):

        assert safe_gap == 0.0, content_bbox[3] <= box.y1.
        """
        para_box = [50.0, 100.0, 250.0, 160.0]
        preserved_fig = {
            "page": 1,
            "bbox": [50.0, 159.0, 250.0, 220.0],  # y0 = 159.0 overlaps 160.0
            "reason": "figure",
        }

        para_item = {
            "item_id": "p1-pres-obs-para",
            "page_idx": 0,
            "source_text": "Text above preserved figure.",
            "translated_text": "正文段落，下方紧邻保留的原图区域，该原图区域处于preserved_regions中。包含多行内容。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-pres-p", "role": "paragraph"}],
        }

        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 164.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }

        report = page_quality(1, [0, 0, 300, 300], [para_item], [para_obs])
        spec = {
            "pages": {"0": [para_item]},
            "preserved_regions": [preserved_fig],
        }

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        override = revised["pages"]["0"][0]["render_override"]
        self.assertLessEqual(override["content_bbox"][3], 160.0)
        self.assertLess(override["leading_em"], 0.65)


class TestChallenger2PageBottomMargin(unittest.TestCase):
    """Adversarial stress testing of paragraph overflow near bottom page margin."""

    def test_paragraph_overflow_near_bottom_margin_assert_boundary(self):
        """Paragraph overflowing near page bottom margin: assert content_bbox[3] <= page_bounds.y1 - TOLERANCE."""
        page_bounds = fitz.Rect(0, 0, 595.0, 800.0)
        para_box = [50.0, 750.0, 500.0, 792.0]  # Only 8pt space to page bottom 800.0

        multiline_text = (
            "页面底端多行段落，翻译文字较长，产生多行折行并向下超出页面边界。需要严格限制在页面底边距以内。包含多行内容。"
            * 2
        )

        para_item = {
            "item_id": "p1-margin-para",
            "page_idx": 0,
            "source_text": "Bottom margin paragraph.",
            "translated_text": multiline_text,
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-mar-1", "role": "paragraph"}],
        }
        # Actual renders to 804.0 (4pt past page bottom 800.0)
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 750.0, 500.0, 804.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }

        report = page_quality(1, list(page_bounds), [para_item], [para_obs])
        self.assertIn("page_overflow", {i["type"] for i in report["issues"]})

        spec = {
            "pages": {"0": [para_item]},
            "preserved_regions": [],
        }

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)

        override = revised["pages"]["0"][0]["render_override"]
        repaired_bbox = override["content_bbox"]

        # Assert content_bbox[3] <= page_bounds.y1 - TOLERANCE
        self.assertLessEqual(
            repaired_bbox[3],
            page_bounds.y1 - TOLERANCE,
            f"content_bbox[3] {repaired_bbox[3]} exceeded page_bounds.y1 - TOLERANCE ({page_bounds.y1 - TOLERANCE})",
        )
        self.assertLess(override["leading_em"], 0.65)
        self.assertGreaterEqual(override["leading_em"], 0.40)

    def test_paragraph_at_page_bottom_with_external_pdf_source(self):
        """When page_rect is not in page dictionary, verify bounded_repair resolves page_bounds from spec['source'] and enforces y1 <= page_bounds.y1 - TOLERANCE."""
        with tempfile.TemporaryDirectory() as temp:
            source_pdf = Path(temp) / "source_page.pdf"
            with fitz.open() as doc:
                doc.new_page(width=500, height=700)
                doc.save(str(source_pdf))

            para_box = [50.0, 660.0, 450.0, 695.0]  # 5pt to 700.0
            para_item = {
                "item_id": "p1-src-bot",
                "page_idx": 0,
                "source_text": "Source bottom text.",
                "translated_text": "段落测试从外部PDF源文件动态解析页面尺寸边界。包含多行内容以保证行数大于等于2行。多行段落。",
                "bbox": para_box,
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n-src-bot", "role": "paragraph"}],
            }
            # Overflow within compression capacity (actual.y1 = 702.0 vs limit 699.5)
            para_obs = {
                "paragraph_id": para_item["item_id"],
                "content_bbox": para_box,
                "cover_bbox": para_box,
                "actual_bbox": [50.0, 660.0, 450.0, 702.0],
                "text": para_item["translated_text"],
                "font_size_pt": 9.0,
                "actual_line_step_pt": 12.0,
                "requested_leading_em": 0.65,
                "formula_positions": [],
            }

            report = page_quality(1, [0, 0, 500, 700], [para_item], [para_obs])
            page_report = report.copy()
            page_report.pop("page_rect", None)  # Force lookup from spec['source']

            spec = {
                "source": str(source_pdf),
                "pages": {"0": [para_item]},
                "preserved_regions": [],
            }

            revised, changes = bounded_repair({"pages": [page_report]}, spec, round=1)
            self.assertEqual(len(changes), 1)
            override = revised["pages"]["0"][0]["render_override"]
            self.assertLessEqual(override["content_bbox"][3], 700.0 - TOLERANCE)


class TestChallenger2SingleLineOverflow(unittest.TestCase):
    """Adversarial stress testing of single-line text (N=1) with overflow:

    Round 1 makes zero adjustments, Round 2 triggers fallback preservation.
    """

    def test_single_line_with_math_round1_zero_changes_round2_fallback_preserve(self):
        """Single line (N=1) with math: Round 1 proposes 0 changes, Round 2 triggers fallback_preserve."""
        item = {
            "item_id": "p1-single-line-math",
            "page_idx": 0,
            "source_text": "Single formula $x = 1$ {v1}.",
            "translated_text": "单公式 {v1}。",
            "bbox": [50.0, 100.0, 200.0, 120.0],  # 20pt height
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v1}", "asset": "m-v1", "bbox": [60, 102, 75, 115]}
            ],
            "source_nodes": [
                {
                    "node_id": "n-sing-1",
                    "role": "paragraph",
                    "original": "Single formula $x = 1$ {v1}.",
                }
            ],
        }
        obstacle = {
            "item_id": "p1-sing-obs",
            "page_idx": 0,
            "source_text": "Obstacle",
            "bbox": [50.0, 122.0, 200.0, 150.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-sing-obs", "role": "paragraph"}],
        }

        # Actual bbox overflows downward into obstacle region
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [50.0, 100.0, 200.0, 135.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [{"asset": "m-v1", "bbox": [60, 102, 75, 115]}],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": "Obstacle",
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        # Verify estimator strictly evaluates as 1 line
        est = _estimate_rendered_lines(item, obs, fitz.Rect(item["bbox"]), 9.0, 0.65)
        self.assertEqual(est, 1, f"Expected 1 line for single formula text, got {est}")

        report = page_quality(
            1, [0, 0, 300, 300], [item, obstacle], [obs, obs_obstacle]
        )
        spec = {
            "pages": {"0": [item, obstacle]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": item["item_id"],
                        "node_id": "n-sing-1",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": obstacle["item_id"],
                        "node_id": "n-sing-obs",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        # Round 1: MUST make zero adjustments
        revised_r1, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes_r1),
            0,
            "Round 1 should propose 0 adjustments for single-line text",
        )
        self.assertEqual(
            len(revised_r1["pages"]["0"]),
            2,
            "Round 1 should not drop or preserve item yet",
        )

        # Round 2: MUST trigger fallback preservation
        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(
            len(changes_r2), 1, "Round 2 must propose fallback preservation"
        )
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertEqual(changes_r2[0]["paragraph_id"], item["item_id"])

        # Verified item removed from page and preserved
        self.assertEqual(len(revised_r2["pages"]["0"]), 1)
        self.assertEqual(revised_r2["pages"]["0"][0]["item_id"], obstacle["item_id"])
        self.assertTrue(
            any(
                p["paragraph_id"] == item["item_id"]
                for p in revised_r2["preserved_regions"]
            )
        )
        self.assertTrue(
            any(
                p.get("reason") == "unsafe_inline_math_overflow"
                for p in revised_r2["preserved_regions"]
            )
        )

        # Ledger node updated to disposition='preserve'
        node_entry = next(
            n
            for n in revised_r2["ledger"]["nodes"]
            if n["paragraph_id"] == item["item_id"]
        )
        self.assertEqual(node_entry["disposition"], "preserve")

    def test_single_line_without_math_remains_intact_both_rounds(self):
        """Single line without math: Round 1 and Round 2 both make zero adjustments (safe refusal)."""
        item = {
            "item_id": "p1-single-no-math",
            "page_idx": 0,
            "source_text": "Header or label without formula.",
            "translated_text": "短文本标签",
            "bbox": [50.0, 100.0, 200.0, 115.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-s-nomath", "role": "paragraph"}],
        }
        obstacle = {
            "item_id": "p1-s-obs",
            "page_idx": 0,
            "source_text": "Obstacle",
            "bbox": [50.0, 116.0, 200.0, 140.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-s-obs", "role": "paragraph"}],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [50.0, 100.0, 200.0, 125.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": "Obstacle",
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [item, obstacle], [obs, obs_obstacle]
        )
        spec = {"pages": {"0": [item, obstacle]}, "preserved_regions": []}

        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes_r1), 0)

        _, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 0)


class TestChallenger2ExcessiveOverflow(unittest.TestCase):
    """Adversarial stress testing of multiline paragraph with excessive overflow (> physical leading compression capacity)."""

    def test_multiline_excessive_overflow_triggers_round2_fallback_preservation(self):
        """Multiline paragraph with massive overflow exceeding max_possible_compression:

        Round 1 proposes 0 changes, Round 2 triggers fallback_preserve.
        """
        para_box = [50.0, 100.0, 250.0, 130.0]  # 30pt height
        obstacle_box = [50.0, 130.0, 250.0, 160.0]  # Directly touches bottom

        para_item = {
            "item_id": "p1-excess-ovf",
            "page_idx": 0,
            "source_text": "Excessive text with math {v200}.",
            "translated_text": "译文严重膨胀，超出物理行距压缩能力极限，公式为 {v200}。"
            * 3,
            "bbox": para_box,
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v200}", "asset": "m-200", "bbox": [60, 105, 75, 115]}
            ],
            "source_nodes": [
                {
                    "node_id": "n-excess-1",
                    "role": "paragraph",
                    "original": "Excessive text",
                }
            ],
        }
        obs_item = {
            "item_id": "p1-excess-obs",
            "page_idx": 0,
            "source_text": "Obstacle",
            "bbox": obstacle_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-excess-obs", "role": "paragraph"}],
        }

        # Overflow of 50 pt (actual.y1 = 180.0 vs box.y1 = 130.0)
        # Even with 3 lines, gaps=2: max compression is 2 * (0.65 - 0.40) * 9.0 = 4.5 pt << 50 pt
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 180.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [{"asset": "m-200", "bbox": [60, 105, 75, 115]}],
        }
        obs_obs = {
            "paragraph_id": obs_item["item_id"],
            "content_bbox": obstacle_box,
            "cover_bbox": obstacle_box,
            "actual_bbox": obstacle_box,
            "text": "Obstacle",
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, obs_item], [para_obs, obs_obs]
        )
        spec = {
            "pages": {"0": [para_item, obs_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": para_item["item_id"],
                        "node_id": "n-excess-1",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": obs_item["item_id"],
                        "node_id": "n-excess-obs",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        # Round 1: must refuse impossible compression
        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes_r1), 0, "Round 1 should not propose impossible compression"
        )

        # Round 2: must trigger fallback preservation
        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertEqual(changes_r2[0]["paragraph_id"], para_item["item_id"])
        self.assertEqual(revised_r2["ledger"]["nodes"][0]["disposition"], "preserve")
        self.assertTrue(
            any(
                p["paragraph_id"] == para_item["item_id"]
                for p in revised_r2["preserved_regions"]
            )
        )


class TestChallenger2LedgerIntegrityAndQualityGate(unittest.TestCase):
    """Adversarial stress testing of 100% ledger node integrity, zero critical defects, hard_failure == False."""

    def test_ledger_integrity_and_zero_critical_defects_across_repair_lifecycle(self):
        """Assert 100% of nodes in ledger remain intact, zero critical defects, hard_failure == False across repair lifecycle."""
        # Create 4 paragraphs with varied roles
        roles = ["paragraph", "caption", "paragraph", "footnote"]
        items = []
        source_nodes = []
        for i, role in enumerate(roles):
            node = {
                "node_id": f"node-cg2-{i}",
                "paragraph_id": f"p1-cg2-{i}",
                "page": 1,
                "reading_order": i,
                "role": role,
                "original": f"Original scientific text for block {i}.",
                "bbox": [40.0, 50.0 + i * 50.0, 250.0, 90.0 + i * 50.0],
            }
            source_nodes.append(node)
            item = {
                "item_id": f"p1-cg2-{i}",
                "page_idx": 0,
                "source_text": node["original"],
                "translated_text": f"第{i}段学术论文译文，包含多行正文内容与排版分析。"
                * 2,
                "bbox": node["bbox"],
                "layout_role": role,
                "source_nodes": [node],
                "inline_math": [],
            }
            items.append(item)

        # Block 0 overflows into Block 1 (obstacle collision)
        obs_list = []
        for i, it in enumerate(items):
            actual_y1 = it["bbox"][3] + (4.0 if i == 0 else 0.0)
            obs = {
                "paragraph_id": it["item_id"],
                "content_bbox": it["bbox"],
                "cover_bbox": it["bbox"],
                "actual_bbox": [it["bbox"][0], it["bbox"][1], it["bbox"][2], actual_y1],
                "text": it["translated_text"],
                "font_size_pt": (
                    8.0
                    if it["layout_role"] == "caption"
                    else (7.0 if it["layout_role"] == "footnote" else 9.0)
                ),
                "actual_line_step_pt": 11.0,
                "requested_leading_em": 0.65,
                "formula_positions": [],
            }
            obs_list.append(obs)

        with tempfile.TemporaryDirectory() as temp:
            source_pdf = Path(temp) / "source_audit.pdf"
            layer_pdf = Path(temp) / "layer_audit.pdf"

            with fitz.open() as doc:
                doc.new_page(width=300, height=400)
                doc.save(str(source_pdf))

            # Pre-render text layer with fitz so document_quality extracts text
            with fitz.open() as doc:
                lp = doc.new_page(width=300, height=400)
                for it in items:
                    lp.insert_text(
                        (it["bbox"][0], it["bbox"][1] + 15), it["translated_text"]
                    )
                doc.save(str(layer_pdf))

            spec = {
                "source": str(source_pdf),
                "source_sha256": "test_sha256_audit",
                "pages": {"0": items},
                "preserved_regions": [],
                "ledger": {"nodes": deepcopy(source_nodes)},
            }

            report = page_quality(1, [0, 0, 300, 400], items, obs_list)
            revised, changes = bounded_repair({"pages": [report]}, spec, round=1)

            # Assert 100% of nodes in ledger remain intact
            self.assertEqual(
                len(revised["ledger"]["nodes"]),
                len(source_nodes),
                "Ledger node count changed after bounded_repair!",
            )
            for orig_n, rev_n in zip(source_nodes, revised["ledger"]["nodes"]):
                self.assertEqual(orig_n["node_id"], rev_n["node_id"])
                self.assertEqual(orig_n["paragraph_id"], rev_n["paragraph_id"])

            # Apply candidate render_override to obs for post-repair page_quality audit
            repaired_obs = deepcopy(obs_list)
            for it in revised["pages"]["0"]:
                override = it.get("render_override")
                if override:
                    p_obs = next(
                        o for o in repaired_obs if o["paragraph_id"] == it["item_id"]
                    )
                    p_obs["content_bbox"] = override["content_bbox"]
                    p_obs["actual_bbox"] = override["content_bbox"]

            post_page = page_quality(
                1, [0, 0, 300, 400], revised["pages"]["0"], repaired_obs
            )

            # Assert zero critical defects and hard_failure == False
            self.assertFalse(
                post_page["hard_failure"], "page_quality returned hard_failure=True"
            )
            self.assertEqual(post_page["status"], "rules_pass")
            critical_issues = [
                i for i in post_page["issues"] if i.get("severity") == "critical"
            ]
            self.assertEqual(
                len(critical_issues), 0, f"Critical issues found: {critical_issues}"
            )

            # Verify document_quality ledger audit
            doc_report = document_quality(revised, {}, {0: repaired_obs})
            self.assertEqual(len(doc_report["ledger"]["nodes"]), len(source_nodes))
            for node in doc_report["ledger"]["nodes"]:
                self.assertEqual(node["status"], "translated")
                self.assertNotEqual(node["status"], "failed")

    def test_caption_and_footnote_leading_floor_invariants_under_overlapping_obstacles(
        self,
    ):
        """Caption (floor >= 0.35) and Footnote (floor >= 0.30) leading floors are strictly maintained when micro-adjusting against overlapping obstacles."""
        caption_box = [50.0, 100.0, 250.0, 140.0]
        caption_obs_box = [50.0, 139.0, 250.0, 170.0]  # Overlaps caption at 139.0

        cap_item = {
            "item_id": "p1-cap-floor-test",
            "page_idx": 0,
            "source_text": "Figure 1: Caption text.",
            "translated_text": "图 1：题注多行文本测试，下方障碍块轻微重叠。题注内容。包含多行。",
            "bbox": caption_box,
            "layout_role": "caption",
            "source_nodes": [{"node_id": "n-cap-fl", "role": "caption"}],
        }
        obs_item = {
            "item_id": "p1-cap-obs-block",
            "page_idx": 0,
            "source_text": "Obstacle",
            "bbox": caption_obs_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-obs-cap", "role": "paragraph"}],
        }

        cap_obs = {
            "paragraph_id": cap_item["item_id"],
            "content_bbox": caption_box,
            "cover_bbox": caption_box,
            "actual_bbox": [50.0, 100.0, 250.0, 143.0],
            "text": cap_item["translated_text"],
            "font_size_pt": 8.0,
            "actual_line_step_pt": 11.0,
            "requested_leading_em": 0.50,
            "formula_positions": [],
        }
        obs_obs = {
            "paragraph_id": obs_item["item_id"],
            "content_bbox": caption_obs_box,
            "cover_bbox": caption_obs_box,
            "actual_bbox": caption_obs_box,
            "text": "Obstacle",
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [cap_item, obs_item], [cap_obs, obs_obs]
        )
        spec = {"pages": {"0": [cap_item, obs_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        override = revised["pages"]["0"][0]["render_override"]

        # Caption leading must NOT be compressed below caption floor 0.35
        self.assertGreaterEqual(
            override["leading_em"],
            0.35,
            f"Caption leading {override['leading_em']} fell below floor 0.35",
        )
        # Content bbox must NOT expand past box.y1 = 140.0
        self.assertLessEqual(override["content_bbox"][3], 140.0)

    def test_multiple_stacked_obstacles_clamps_to_uppermost_overlapping_obstacle(self):
        """When multiple obstacles exist below box.y1, limit_y1 strictly clamps to the uppermost one, keeping safe_gap == 0.0."""
        para_box = [50.0, 100.0, 250.0, 160.0]
        obs1_box = [50.0, 158.0, 250.0, 175.0]  # Overlaps at 158.0
        obs2_box = [50.0, 178.0, 250.0, 200.0]  # Below at 178.0
        obs3_box = [50.0, 205.0, 250.0, 230.0]  # Below at 205.0

        para_item = {
            "item_id": "p1-multi-obs-para",
            "page_idx": 0,
            "source_text": "Text above multiple stacked obstacles.",
            "translated_text": "多行段落位于多个堆叠的障碍块上方，最上层障碍块侵入box.y1。包含多行。多行正文内容。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-multi-p", "role": "paragraph"}],
        }
        obs1 = {
            "item_id": "p1-obs-1",
            "page_idx": 0,
            "source_text": "Obs1",
            "translated_text": "Obs1",
            "bbox": obs1_box,
            "layout_role": "paragraph",
        }
        obs2 = {
            "item_id": "p1-obs-2",
            "page_idx": 0,
            "source_text": "Obs2",
            "translated_text": "Obs2",
            "bbox": obs2_box,
            "layout_role": "paragraph",
        }
        obs3 = {
            "item_id": "p1-obs-3",
            "page_idx": 0,
            "source_text": "Obs3",
            "translated_text": "Obs3",
            "bbox": obs3_box,
            "layout_role": "paragraph",
        }

        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 163.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }
        obs_obs_list = [
            {
                "paragraph_id": o["item_id"],
                "content_bbox": o["bbox"],
                "cover_bbox": o["bbox"],
                "actual_bbox": o["bbox"],
                "text": o["translated_text"],
                "font_size_pt": 9.0,
                "formula_positions": [],
            }
            for o in [obs1, obs2, obs3]
        ]

        report = page_quality(
            1,
            [0, 0, 300, 300],
            [para_item, obs1, obs2, obs3],
            [para_obs] + obs_obs_list,
        )
        spec = {"pages": {"0": [para_item, obs1, obs2, obs3]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        override = revised["pages"]["0"][0]["render_override"]
        # content_bbox must NOT penetrate obs1 (y1 <= 160.0)
        self.assertLessEqual(override["content_bbox"][3], 160.0)

    def test_adjacent_column_obstacle_does_not_block_vertical_expansion(self):
        """Obstacle in adjacent column (x0=300 > box.x1=250) at same y-range does not block can_expand_y1."""
        para_box = [50.0, 100.0, 250.0, 160.0]
        adj_box = [
            300.0,
            150.0,
            500.0,
            200.0,
        ]  # Overlaps y-range [150, 200], but column x in [300, 500]

        para_item = {
            "item_id": "p1-adj-col-para",
            "page_idx": 0,
            "source_text": "Text in left column.",
            "translated_text": "左栏正文段落，右栏存在障碍块但在不同栏。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-adj-p", "role": "paragraph"}],
        }
        adj_item = {
            "item_id": "p1-adj-obs",
            "page_idx": 0,
            "source_text": "Adjacent column obstacle.",
            "translated_text": "邻栏障碍块。",
            "bbox": adj_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-adj-obs", "role": "paragraph"}],
        }

        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 172.0],  # 12pt overflow
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [],
        }
        adj_obs = {
            "paragraph_id": adj_item["item_id"],
            "content_bbox": adj_box,
            "cover_bbox": adj_box,
            "actual_bbox": adj_box,
            "text": adj_item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 600, 600], [para_item, adj_item], [para_obs, adj_obs]
        )
        spec = {"pages": {"0": [para_item, adj_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        # Expansion was allowed into free space below
        override = revised["pages"]["0"][0]["render_override"]
        self.assertGreater(override["content_bbox"][3], 160.0)

    def test_footnote_adaptive_leading_compresses_down_to_030_floor(self):
        """Footnote (floor >= 0.30) compresses from nominal 0.50 down towards 0.30 under obstacle constraints."""
        fn_box = [50.0, 100.0, 250.0, 130.0]
        obs_box = [50.0, 130.0, 250.0, 150.0]

        fn_item = {
            "item_id": "p1-fn-compress",
            "page_idx": 0,
            "source_text": "1. Footnote text overflowing.",
            "translated_text": "1. 脚注注释多行长文本，下方紧邻其他注记，需要微调行距至0.30下限附近。包含多行注释内容。",
            "bbox": fn_box,
            "layout_role": "footnote",
            "source_nodes": [{"node_id": "n-fn-cmp", "role": "footnote"}],
        }
        obs_item = {
            "item_id": "p1-obs-fn",
            "page_idx": 0,
            "source_text": "Obs",
            "translated_text": "Obs",
            "bbox": obs_box,
            "layout_role": "footnote",
        }

        fn_obs = {
            "paragraph_id": fn_item["item_id"],
            "content_bbox": fn_box,
            "cover_bbox": fn_box,
            "actual_bbox": [50.0, 100.0, 250.0, 134.0],  # 4pt overflow
            "text": fn_item["translated_text"],
            "font_size_pt": 7.0,
            "actual_line_step_pt": 9.5,
            "requested_leading_em": 0.50,
            "formula_positions": [],
        }
        obs_obs = {
            "paragraph_id": obs_item["item_id"],
            "content_bbox": obs_box,
            "cover_bbox": obs_box,
            "actual_bbox": obs_box,
            "text": "Obs",
            "font_size_pt": 7.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [fn_item, obs_item], [fn_obs, obs_obs]
        )
        spec = {"pages": {"0": [fn_item, obs_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        override = revised["pages"]["0"][0]["render_override"]
        self.assertLess(override["leading_em"], 0.50)
        self.assertGreaterEqual(override["leading_em"], 0.30)
        self.assertLessEqual(override["content_bbox"][3], 130.0)

    def test_horizontal_overflow_with_math_skips_leading_and_triggers_round2_fallback(
        self,
    ):
        """When text overflows horizontally (actual.x1 > box.x1 + TOLERANCE), bounded_repair skips leading and triggers Round 2 fallback."""
        para_box = [50.0, 100.0, 200.0, 140.0]
        item = {
            "item_id": "p1-horiz-math",
            "page_idx": 0,
            "source_text": "Horizontal overflow math {v99}.",
            "translated_text": "横向严重溢出的公式段落 {v99}。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v99}", "asset": "m-99", "bbox": [60, 105, 75, 115]}
            ],
            "source_nodes": [{"node_id": "n-h-math", "role": "paragraph"}],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [
                50.0,
                100.0,
                220.0,
                140.0,
            ],  # x1 = 220.0 > box.x1 = 200.0 + TOLERANCE
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [{"asset": "m-99", "bbox": [60, 105, 75, 115]}],
        }

        report = page_quality(1, [0, 0, 300, 300], [item], [obs])
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": item["item_id"],
                        "node_id": "n-h-math",
                        "disposition": "translate",
                        "page": 1,
                    }
                ]
            },
        }

        # Round 1: skips repair
        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes_r1), 0)

        # Round 2: triggers fallback preservation
        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertEqual(revised_r2["ledger"]["nodes"][0]["disposition"], "preserve")

    def test_end_to_end_document_quality_with_rendered_layer_passes_without_hard_failure(
        self,
    ):
        """End-to-end integration: bounded_repair followed by document_quality with actual layer PDF yields hard_failure == False, export_status == 'rules_pass'."""
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "source_e2e.pdf"
            layer = Path(temp) / "layer_e2e.pdf"
            with fitz.open() as d:
                d.new_page(width=400, height=400)
                d.save(str(src))

            text = "English translation text for end-to-end integration test."
            with fitz.open() as d:
                p = d.new_page(width=400, height=400)
                p.insert_text((50, 70), text, fontsize=9.0)
                d.save(str(layer))

            item = {
                "item_id": "p1-e2e-1",
                "page_idx": 0,
                "source_text": text,
                "translated_text": text,
                "bbox": [40, 50, 320, 90],
                "layout_role": "paragraph",
                "source_nodes": [
                    {
                        "node_id": "n-e2e-1",
                        "paragraph_id": "p1-e2e-1",
                        "role": "paragraph",
                        "original": text,
                        "bbox": [40, 50, 320, 90],
                        "page": 1,
                    }
                ],
            }
            spec = {
                "source": str(src),
                "source_sha256": "sha_e2e",
                "pages": {"0": [item]},
                "ledger": {"nodes": [dict(item["source_nodes"][0])]},
            }
            block = {
                "paragraph_id": "p1-e2e-1",
                "content_bbox": [40, 50, 320, 90],
                "cover_bbox": [40, 50, 320, 90],
                "font_size_pt": 9,
                "formula_positions": [],
            }

            audit_res = document_quality(spec, {0: (str(layer), 0)}, {0: [block]})
            self.assertFalse(audit_res["hard_failure"])
            critical_issues = [
                i
                for p in audit_res["pages"]
                for i in p["issues"]
                if i.get("severity") == "critical"
            ]
            self.assertEqual(len(critical_issues), 0)
            self.assertEqual(audit_res["export_status"], "rules_pass")
            self.assertEqual(audit_res["ledger"]["nodes"][0]["status"], "translated")


if __name__ == "__main__":
    unittest.main()
