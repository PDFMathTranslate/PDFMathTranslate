"""Milestone 1 Adversarial Stress Test Suite: Adaptive Leading & Bounded Repair.

Empirical verification of:
1. Paragraph overflowing into tight space directly above a footnote:
   verify leading compression occurs without overlapping footnote.
2. Single-line paragraph (N=1):
   verify leading compression is refused and Round 2 fallback preservation triggers cleanly.
3. Paragraph with leading already at or near floor (0.40 body, 0.35 caption, 0.30 footnote):
   verify refusal of over-compression.
4. Multiline paragraph near page bottom margin:
   verify leading compression eliminates text_overflow without crossing page bounds.
5. Ledger integrity & Document Quality Gate:
   assert 100% of nodes in ledger remain intact, zero critical defects, hard_failure == False.
6. Boundary conditions and stress edge cases.
"""

from copy import deepcopy
import math
import tempfile
from pathlib import Path
import unittest
import fitz

from pdf2zh.retain_audit import (
    build_ledger,
    document_quality,
    page_quality,
    bounded_repair,
    _estimate_rendered_lines,
    area,
    TOLERANCE,
)


class TestAdversarialFootnoteObstacle(unittest.TestCase):
    """Stress testing paragraph overflow into tight space directly above footnotes."""

    def test_paragraph_overflow_tight_footnote_gap_compresses_without_overlap(self):
        """Paragraph overflowing into 5pt gap above footnote: bounded_repair micro-adjusts leading without touching footnote."""
        para_box = [50.0, 100.0, 250.0, 160.0]
        footnote_box = [50.0, 165.0, 250.0, 195.0]

        para_item = {
            "item_id": "p1-para-0",
            "page_idx": 0,
            "source_text": "Multi-line research paragraph describing methodology with tight space above footnote.",
            "translated_text": "多行研究段落，描述实验方法，下方紧邻正文脚注，空间极其狭窄。需要微调行距适配。多行研究段落描述实验方法。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [
                {"node_id": "n-para-0", "role": "paragraph", "original": "Source text."}
            ],
        }
        footnote_item = {
            "item_id": "p1-fn-0",
            "page_idx": 0,
            "source_text": "1. Corresponding author details.",
            "translated_text": "1. 通讯作者详细信息。",
            "bbox": footnote_box,
            "layout_role": "footnote",
            "source_nodes": [
                {"node_id": "n-fn-0", "role": "footnote", "original": "Footnote text."}
            ],
        }

        # Actual bbox extends by 8pt past content_bbox into the gap (y1=168.0 vs footnote at 165.0)
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 168.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }
        footnote_obs = {
            "paragraph_id": footnote_item["item_id"],
            "content_bbox": footnote_box,
            "cover_bbox": footnote_box,
            "actual_bbox": footnote_box,
            "text": footnote_item["translated_text"],
            "font_size_pt": 7.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, footnote_item], [para_obs, footnote_obs]
        )
        self.assertIn("text_overflow", {i["type"] for i in report["issues"]})

        spec = {
            "pages": {"0": [para_item, footnote_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": para_item["item_id"],
                        "node_id": "n-para-0",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": footnote_item["item_id"],
                        "node_id": "n-fn-0",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["action"], "adaptive_leading")

        repaired_para = revised["pages"]["0"][0]
        override = repaired_para["render_override"]
        new_leading = override["leading_em"]
        new_box = fitz.Rect(override["content_bbox"])
        fn_rect = fitz.Rect(footnote_box)

        # Leading must be compressed from 0.65 but maintain body floor >= 0.40
        self.assertLess(new_leading, 0.65)
        self.assertGreaterEqual(new_leading, 0.40)

        # Repaired content_bbox must NOT overlap footnote
        self.assertLessEqual(new_box.y1, footnote_box[1])
        overlap = area(new_box & fn_rect)
        self.assertEqual(
            overlap, 0.0, f"Repaired content_bbox overlaps footnote by area {overlap}"
        )

    def test_paragraph_overflow_zero_gap_touching_footnote(self):
        """Paragraph directly touching footnote at y1=160.0 (zero gap): safe_gap=0, box height unchanged, leading compressed."""
        para_box = [50.0, 100.0, 250.0, 160.0]
        footnote_box = [50.0, 160.0, 250.0, 190.0]  # Exactly touching at 160.0

        para_item = {
            "item_id": "p1-para-0",
            "page_idx": 0,
            "source_text": "Multi-line text directly touching footnote.",
            "translated_text": "多行段落直接紧贴正文脚注，无任何空隙。多行段落直接紧贴正文脚注。包含多行。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-p0", "role": "paragraph"}],
        }
        footnote_item = {
            "item_id": "p1-fn-0",
            "page_idx": 0,
            "source_text": "Footnote",
            "translated_text": "脚注文本",
            "bbox": footnote_box,
            "layout_role": "footnote",
            "source_nodes": [{"node_id": "n-f0", "role": "footnote"}],
        }

        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 168.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }
        footnote_obs = {
            "paragraph_id": footnote_item["item_id"],
            "content_bbox": footnote_box,
            "cover_bbox": footnote_box,
            "actual_bbox": footnote_box,
            "text": footnote_item["translated_text"],
            "font_size_pt": 7.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, footnote_item], [para_obs, footnote_obs]
        )
        spec = {"pages": {"0": [para_item, footnote_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)

        override = revised["pages"]["0"][0]["render_override"]
        new_box = fitz.Rect(override["content_bbox"])
        fn_rect = fitz.Rect(footnote_box)

        # Box height must not have expanded
        self.assertEqual(new_box.y1, 160.0)
        self.assertEqual(area(new_box & fn_rect), 0.0)
        # Leading must have been compressed
        self.assertLess(override["leading_em"], 0.65)
        self.assertGreaterEqual(override["leading_em"], 0.40)

    def test_paragraph_overflow_sub_tolerance_gap_to_footnote(self):
        """Paragraph with sub-tolerance gap (0.2pt < TOLERANCE 0.5): safe_gap is clamped to 0, zero overlap."""
        para_box = [50.0, 100.0, 250.0, 160.0]
        footnote_box = [50.0, 160.2, 250.0, 190.0]  # Gap = 0.2 pt < TOLERANCE 0.5

        para_item = {
            "item_id": "p1-para-subtol",
            "page_idx": 0,
            "source_text": "Multi-line text.",
            "translated_text": "多行文本，距下方脚注仅有0.2pt微弱间距。需要微调行距。多行文本。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-sub", "role": "paragraph"}],
        }
        fn_item = {
            "item_id": "p1-fn-subtol",
            "page_idx": 0,
            "source_text": "Footnote",
            "translated_text": "脚注",
            "bbox": footnote_box,
            "layout_role": "footnote",
            "source_nodes": [{"node_id": "n-fn-sub", "role": "footnote"}],
        }

        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 168.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }
        fn_obs = {
            "paragraph_id": fn_item["item_id"],
            "content_bbox": footnote_box,
            "cover_bbox": footnote_box,
            "actual_bbox": footnote_box,
            "text": fn_item["translated_text"],
            "font_size_pt": 7.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, fn_item], [para_obs, fn_obs]
        )
        spec = {"pages": {"0": [para_item, fn_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        new_box = fitz.Rect(revised["pages"]["0"][0]["render_override"]["content_bbox"])
        fn_rect = fitz.Rect(footnote_box)
        self.assertLessEqual(new_box.y1, 160.0)
        self.assertEqual(area(new_box & fn_rect), 0.0)

    def test_paragraph_massive_overflow_exceeding_compression_capacity_triggers_round2_fallback(
        self,
    ):
        """When overflow exceeds physical capacity of leading compression into tight footnote space, triggers round 2 fallback."""
        para_box = [50.0, 100.0, 250.0, 130.0]  # 30 pt height
        fn_box = [50.0, 132.0, 250.0, 160.0]  # Obstacle 2 pt below

        para_item = {
            "item_id": "p1-para-massive",
            "page_idx": 0,
            "source_text": "Massive text with inline math {v1}.",
            "translated_text": "超大量译文，溢出超过40点，行距压缩极限无法容纳 {v1}。超大量译文，溢出严重。",
            "bbox": para_box,
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v1}", "asset": "math-0-v1", "bbox": [60, 105, 75, 115]}
            ],
            "source_nodes": [{"node_id": "n-massive", "role": "paragraph"}],
        }
        fn_item = {
            "item_id": "p1-fn-massive",
            "page_idx": 0,
            "source_text": "Footnote",
            "translated_text": "脚注",
            "bbox": fn_box,
            "layout_role": "footnote",
            "source_nodes": [{"node_id": "n-fn-m", "role": "footnote"}],
        }

        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [50.0, 100.0, 250.0, 180.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [{"asset": "math-0-v1", "bbox": [60, 105, 75, 115]}],
        }
        fn_obs = {
            "paragraph_id": fn_item["item_id"],
            "content_bbox": fn_box,
            "cover_bbox": fn_box,
            "actual_bbox": fn_box,
            "text": fn_item["translated_text"],
            "font_size_pt": 7.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, fn_item], [para_obs, fn_obs]
        )
        spec = {
            "pages": {"0": [para_item, fn_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": para_item["item_id"],
                        "node_id": "n-massive",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": fn_item["item_id"],
                        "node_id": "n-fn-m",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        # Round 1: physical compression insufficient -> safely refuses changes
        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes_r1),
            0,
            "Round 1 should not propose impossible leading compression",
        )

        # Round 2: falls back to preservation
        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertEqual(revised_r2["ledger"]["nodes"][0]["disposition"], "preserve")
        self.assertTrue(
            any(
                p.get("reason") == "unsafe_inline_math_overflow"
                for p in revised_r2["preserved_regions"]
            )
        )


class TestAdversarialSingleLineRefusal(unittest.TestCase):
    """Stress testing single line paragraphs (N=1) refusing leading compression."""

    def test_single_line_with_math_refuses_compression_and_triggers_round2_fallback(
        self,
    ):
        """Single line paragraph (N=1) with math cannot compress leading; Round 1 refuses, Round 2 preserves."""
        item = {
            "item_id": "p1-single-math",
            "page_idx": 0,
            "source_text": "Short text with formula {v42}.",
            "translated_text": "短句含公式 {v42}。",
            "bbox": [40.0, 50.0, 200.0, 70.0],
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v42}", "asset": "math-0-v42", "bbox": [60, 52, 80, 68]}
            ],
            "source_nodes": [{"node_id": "n-single", "role": "paragraph"}],
        }
        obstacle = {
            "item_id": "p1-obs-below",
            "page_idx": 0,
            "source_text": "Obstacle",
            "translated_text": "障碍块",
            "bbox": [40.0, 72.0, 200.0, 100.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-obs", "role": "paragraph"}],
        }

        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [40.0, 50.0, 200.0, 85.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [{"asset": "math-0-v42", "bbox": [60, 52, 80, 68]}],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": obstacle["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        # Verify line estimator explicitly gives N=1
        est = _estimate_rendered_lines(item, obs, fitz.Rect(item["bbox"]), 9.0, 0.65)
        self.assertEqual(est, 1, f"Expected 1 line for short text, got {est}")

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
                        "node_id": "n-single",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": obstacle["item_id"],
                        "node_id": "n-obs",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        # Round 1: must refuse leading compression
        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes_r1),
            0,
            "Single-line item should never be modified by adaptive leading",
        )

        # Round 2: must cleanly fall back to preservation
        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertEqual(revised_r2["ledger"]["nodes"][0]["disposition"], "preserve")

    def test_single_line_without_math_refuses_compression(self):
        """Single line paragraph without math cannot compress leading; Round 1 and Round 2 make 0 changes."""
        item = {
            "item_id": "p1-single-no-math",
            "page_idx": 0,
            "source_text": "Short text.",
            "translated_text": "简短文本。",
            "bbox": [40.0, 50.0, 200.0, 70.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-no-math", "role": "paragraph"}],
        }
        obstacle = {
            "item_id": "p1-obs-below",
            "page_idx": 0,
            "source_text": "Obstacle",
            "translated_text": "障碍块",
            "bbox": [40.0, 72.0, 200.0, 100.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-obs", "role": "paragraph"}],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [40.0, 50.0, 200.0, 85.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": obstacle["translated_text"],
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


class TestAdversarialLeadingFloors(unittest.TestCase):
    """Stress testing refusal of over-compression when leading is already at or near floor."""

    def test_paragraph_at_floor_040_refuses_over_compression(self):
        """Paragraph with leading_em=0.40 already at floor refuses compression; Round 2 falls back."""
        item = {
            "item_id": "p1-floor-para",
            "page_idx": 0,
            "source_text": "Paragraph text with formula {v1}.",
            "translated_text": "已经处于极限行距的正文多行段落，无法进一步压缩 {v1}。多行段落。包含多行。",
            "bbox": [40.0, 50.0, 240.0, 85.0],
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v1}", "asset": "math-0-v1", "bbox": [50, 55, 65, 65]}
            ],
            "source_nodes": [{"node_id": "n-fp", "role": "paragraph"}],
        }
        obstacle = {
            "item_id": "p1-obs-fl",
            "page_idx": 0,
            "source_text": "Obstacle",
            "translated_text": "障碍",
            "bbox": [40.0, 88.0, 240.0, 110.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-ofl", "role": "paragraph"}],
        }

        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [40.0, 50.0, 240.0, 95.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.40,  # Exactly at 0.40 floor
            "formula_positions": [{"asset": "math-0-v1", "bbox": [50, 55, 65, 65]}],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": obstacle["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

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
                        "node_id": "n-fp",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": obstacle["item_id"],
                        "node_id": "n-ofl",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        # Round 1: must refuse over-compression
        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes_r1), 0, "Should not compress leading already at floor 0.40"
        )

        # Round 2: falls back
        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")

    def test_paragraph_near_floor_042_refuses_over_compression(self):
        """Paragraph with leading_em=0.42 (<= floor + 0.04) refuses compression."""
        item = {
            "item_id": "p1-near-floor",
            "page_idx": 0,
            "source_text": "Near floor text.",
            "translated_text": "临近行距下限的正文多行段落，剩余微调空间小于0.04。多行文本。包含多行。",
            "bbox": [40.0, 50.0, 240.0, 85.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-nf", "role": "paragraph"}],
        }
        obstacle = {
            "item_id": "p1-obs-nf",
            "page_idx": 0,
            "source_text": "Obstacle",
            "translated_text": "障碍",
            "bbox": [40.0, 88.0, 240.0, 110.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-onf", "role": "paragraph"}],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [40.0, 50.0, 240.0, 95.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.42,  # 0.42 <= 0.40 + 0.04
            "formula_positions": [],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": obstacle["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [item, obstacle], [obs, obs_obstacle]
        )
        spec = {"pages": {"0": [item, obstacle]}, "preserved_regions": []}

        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes_r1),
            0,
            "Leading at 0.42 should refuse compression (< min_leading_floor + 0.04)",
        )

    def test_caption_at_floor_035_refuses_over_compression(self):
        """Caption with leading_em=0.35 already at floor refuses compression."""
        item = {
            "item_id": "p1-cap-floor",
            "page_idx": 0,
            "source_text": "Table 1: Test table.",
            "translated_text": "表 1：测试表格题注，已处于0.35极限行距。包含多行题注内容。多行题注。",
            "bbox": [40.0, 50.0, 240.0, 85.0],
            "layout_role": "caption",
            "source_nodes": [{"node_id": "n-cf", "role": "caption"}],
        }
        obstacle = {
            "item_id": "p1-obs-cf",
            "page_idx": 0,
            "source_text": "Obstacle",
            "translated_text": "障碍",
            "bbox": [40.0, 88.0, 240.0, 110.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-ocf", "role": "paragraph"}],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [40.0, 50.0, 240.0, 95.0],
            "text": item["translated_text"],
            "font_size_pt": 8.0,
            "actual_line_step_pt": 10.5,
            "requested_leading_em": 0.35,  # Caption floor
            "formula_positions": [],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": obstacle["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [item, obstacle], [obs, obs_obstacle]
        )
        spec = {"pages": {"0": [item, obstacle]}, "preserved_regions": []}

        _, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes), 0, "Caption leading at 0.35 floor must refuse compression"
        )

    def test_footnote_at_floor_030_refuses_over_compression(self):
        """Footnote with leading_em=0.30 already at floor refuses compression."""
        item = {
            "item_id": "p1-fn-floor",
            "page_idx": 0,
            "source_text": "1. Footnote note.",
            "translated_text": "1. 脚注注释内容，已达到0.30极限行距。多行注释。多行注释。包含多行。",
            "bbox": [40.0, 50.0, 240.0, 85.0],
            "layout_role": "footnote",
            "source_nodes": [{"node_id": "n-fnf", "role": "footnote"}],
        }
        obstacle = {
            "item_id": "p1-obs-fnf",
            "page_idx": 0,
            "source_text": "Obstacle",
            "translated_text": "障碍",
            "bbox": [40.0, 88.0, 240.0, 110.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-ofnf", "role": "paragraph"}],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [40.0, 50.0, 240.0, 95.0],
            "text": item["translated_text"],
            "font_size_pt": 7.0,
            "actual_line_step_pt": 9.0,
            "requested_leading_em": 0.30,  # Footnote floor
            "formula_positions": [],
        }
        obs_obstacle = {
            "paragraph_id": obstacle["item_id"],
            "content_bbox": obstacle["bbox"],
            "cover_bbox": obstacle["bbox"],
            "actual_bbox": obstacle["bbox"],
            "text": obstacle["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [item, obstacle], [obs, obs_obstacle]
        )
        spec = {"pages": {"0": [item, obstacle]}, "preserved_regions": []}

        _, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(
            len(changes), 0, "Footnote leading at 0.30 floor must refuse compression"
        )


class TestAdversarialPageBottomMargin(unittest.TestCase):
    """Stress testing multiline paragraphs near page bottom margin."""

    def test_multiline_paragraph_near_page_bottom_eliminates_overflow_without_crossing_margin(
        self,
    ):
        """Paragraph near page bottom margin (page height 800): leading compressed, content_bbox.y1 <= 800."""
        page_rect = [0, 0, 595, 800]
        para_box = [40.0, 740.0, 550.0, 785.0]  # Box ends at 785 (15pt to page bottom)

        # 140+ character multiline text (~3 lines in 510pt box)
        multiline_text = (
            "页底末尾结论段落，翻译文字较长，产生多行换行，实际渲染超出页面边界。需要自适应行距压缩。包含多行内容。"
            * 3
        )

        para_item = {
            "item_id": "p1-bottom-para",
            "page_idx": 0,
            "source_text": "Long conclusion paragraph at the bottom of the page.",
            "translated_text": multiline_text,
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-bot", "role": "paragraph"}],
        }
        # Actual renders to 808 (exceeds page height 800 by 8pt)
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [40.0, 740.0, 550.0, 808.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }

        report = page_quality(1, page_rect, [para_item], [para_obs])
        self.assertIn("text_overflow", {i["type"] for i in report["issues"]})
        self.assertIn("page_overflow", {i["type"] for i in report["issues"]})

        spec = {
            "pages": {"0": [para_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": para_item["item_id"],
                        "node_id": "n-bot",
                        "disposition": "translate",
                        "page": 1,
                    }
                ]
            },
        }

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)

        override = revised["pages"]["0"][0]["render_override"]
        new_box = fitz.Rect(override["content_bbox"])

        # Repaired content_bbox MUST NOT cross page bounds (y1 <= 800.0)
        self.assertLessEqual(
            new_box.y1,
            800.0,
            f"Repaired content_bbox crossed page bottom: {new_box.y1} > 800.0",
        )
        # Leading must be compressed
        self.assertLess(override["leading_em"], 0.65)
        self.assertGreaterEqual(override["leading_em"], 0.40)

        # Simulated re-audit after leading compression: overflow eliminated
        repaired_obs = dict(
            para_obs,
            content_bbox=override["content_bbox"],
            actual_bbox=[40.0, 740.0, 550.0, new_box.y1 - 1.0],
        )
        post_report = page_quality(
            1, page_rect, [revised["pages"]["0"][0]], [repaired_obs]
        )
        post_issues = {i["type"] for i in post_report["issues"]}
        self.assertNotIn("text_overflow", post_issues)
        self.assertNotIn("page_overflow", post_issues)

    def test_paragraph_touching_page_bottom_exact_boundary(self):
        """Paragraph whose content_bbox is already at page bottom margin (y1=800.0): safe_gap=0, box height unchanged, leading compressed."""
        page_rect = [0, 0, 595, 800]
        para_box = [40.0, 750.0, 550.0, 800.0]  # Box touches page bottom

        multiline_text = (
            "紧贴页面底边线的多行段落文字，实际渲染轻微溢出页面下边距。包含多行内容。多行段落内容。"
            * 3
        )

        para_item = {
            "item_id": "p1-touch-bottom",
            "page_idx": 0,
            "source_text": "Touching bottom text.",
            "translated_text": multiline_text,
            "bbox": para_box,
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-tb", "role": "paragraph"}],
        }
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": para_box,
            "cover_bbox": para_box,
            "actual_bbox": [40.0, 750.0, 550.0, 806.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }

        report = page_quality(1, page_rect, [para_item], [para_obs])
        spec = {"pages": {"0": [para_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)

        override = revised["pages"]["0"][0]["render_override"]
        new_box = fitz.Rect(override["content_bbox"])

        # Must not expand beyond 800.0
        self.assertLessEqual(new_box.y1, 800.0)
        self.assertLess(override["leading_em"], 0.65)
        self.assertGreaterEqual(override["leading_em"], 0.40)


class TestAdversarialLedgerIntegrityAndQualityGate(unittest.TestCase):
    """Stress testing 100% ledger node preservation and zero critical defects audit gate."""

    def test_ledger_integrity_after_adaptive_leading_repair(self):
        """When bounded_repair performs adaptive leading, assert 100% of nodes in ledger remain intact, zero critical defects, hard_failure==False."""
        items = []
        source_nodes = []
        for i in range(5):
            node = {
                "node_id": f"node-{i}",
                "paragraph_id": f"p1-b{i}",
                "page": 1,
                "reading_order": i,
                "role": "paragraph",
                "original": f"Original {i}",
            }
            source_nodes.append(node)
            item = {
                "item_id": f"p1-b{i}",
                "page_idx": 0,
                "source_text": f"Source text {i}",
                "translated_text": f"译文内容 {i}，包含多行文字。译文内容 {i}。多行段落内容。"
                * 2,
                "bbox": [40.0, 50.0 + i * 50.0, 250.0, 90.0 + i * 50.0],
                "layout_role": "paragraph",
                "source_nodes": [node],
                "inline_math": [],
                "quality": {},
            }
            items.append(item)

        # Make item 0 overflow into item 1
        obs_list = []
        for i, it in enumerate(items):
            actual_y1 = it["bbox"][3] + (5.0 if i == 0 else 0.0)
            obs = {
                "paragraph_id": it["item_id"],
                "content_bbox": it["bbox"],
                "cover_bbox": it["bbox"],
                "actual_bbox": [it["bbox"][0], it["bbox"][1], it["bbox"][2], actual_y1],
                "text": it["translated_text"],
                "font_size_pt": 9.0,
                "actual_line_step_pt": 12.0,
                "requested_leading_em": 0.65,
                "formula_positions": [],
            }
            obs_list.append(obs)

        report = page_quality(1, [0, 0, 300, 400], items, obs_list)

        with tempfile.TemporaryDirectory() as temp:
            source_pdf = Path(temp) / "source.pdf"
            with fitz.open() as doc:
                doc.new_page(width=300, height=400)
                doc.save(str(source_pdf))

            spec = {
                "source": str(source_pdf),
                "source_sha256": "test_sha256",
                "pages": {"0": items},
                "preserved_regions": [],
                "ledger": {"nodes": deepcopy(source_nodes)},
            }

            revised, changes = bounded_repair({"pages": [report]}, spec, round=1)

            # Assert 100% of nodes in ledger remain intact
            self.assertEqual(len(revised["ledger"]["nodes"]), len(source_nodes))
            for orig_node, rev_node in zip(source_nodes, revised["ledger"]["nodes"]):
                self.assertEqual(orig_node["node_id"], rev_node["node_id"])
                self.assertEqual(orig_node["paragraph_id"], rev_node["paragraph_id"])

            # Re-audit with candidate override using page_quality
            repaired_obs = deepcopy(obs_list)
            override = revised["pages"]["0"][0].get("render_override", {})
            if override:
                repaired_obs[0]["actual_bbox"] = override["content_bbox"]
                repaired_obs[0]["content_bbox"] = override["content_bbox"]

            post_page_report = page_quality(
                1, [0, 0, 300, 400], revised["pages"]["0"], repaired_obs
            )

            # Invariants on page audit
            self.assertFalse(
                post_page_report["hard_failure"],
                "page_quality reported unexpected hard_failure",
            )
            self.assertEqual(post_page_report["status"], "rules_pass")
            criticals = [
                i for i in post_page_report["issues"] if i.get("severity") == "critical"
            ]
            self.assertEqual(len(criticals), 0, f"Found critical defects: {criticals}")

            # Verify document_quality ledger audit
            doc_report = document_quality(revised, {}, {0: repaired_obs})
            self.assertEqual(len(doc_report["ledger"]["nodes"]), len(source_nodes))
            for node in doc_report["ledger"]["nodes"]:
                self.assertEqual(node["status"], "translated")
                self.assertNotEqual(node["status"], "failed")

    def test_ledger_integrity_after_fallback_preserve_round2(self):
        """When bounded_repair triggers Round 2 fallback preservation, assert 100% of nodes remain in ledger with disposition='preserve'."""
        item = {
            "item_id": "p1-fallback-item",
            "page_idx": 0,
            "source_text": "Extreme math {v99}.",
            "translated_text": "极度溢出的公式段落 {v99}。",
            "bbox": [40.0, 50.0, 200.0, 65.0],
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v99}", "asset": "math-0-v99", "bbox": [50, 52, 65, 62]}
            ],
            "source_nodes": [
                {
                    "node_id": "n-fb-0",
                    "role": "paragraph",
                    "original": "Extreme math {v99}.",
                }
            ],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": item["bbox"],
            "cover_bbox": item["bbox"],
            "actual_bbox": [40.0, 50.0, 200.0, 110.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [{"asset": "math-0-v99", "bbox": [50, 52, 65, 62]}],
        }

        with tempfile.TemporaryDirectory() as temp:
            source_pdf = Path(temp) / "source.pdf"
            with fitz.open() as doc:
                doc.new_page(width=300, height=300)
                doc.save(str(source_pdf))

            node = {
                "node_id": "n-fb-0",
                "paragraph_id": item["item_id"],
                "page": 1,
                "reading_order": 0,
                "role": "paragraph",
                "original": item["source_text"],
                "bbox": item["bbox"],
            }
            spec = {
                "source": str(source_pdf),
                "source_sha256": "test_sha256",
                "pages": {"0": [item]},
                "preserved_regions": [
                    {"page": 1, "bbox": [40.0, 66.0, 200.0, 120.0]}
                ],  # obstacle directly below
                "ledger": {"nodes": [node]},
            }

            report = page_quality(1, [0, 0, 300, 300], [item], [obs])
            revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)

            # Node count must remain 100%
            self.assertEqual(len(revised_r2["ledger"]["nodes"]), 1)
            # Disposition must be 'preserve'
            self.assertEqual(
                revised_r2["ledger"]["nodes"][0]["disposition"], "preserve"
            )

            # Document quality audit
            doc_report = document_quality(revised_r2, {}, {0: []})
            self.assertEqual(doc_report["ledger"]["nodes"][0]["status"], "preserved")
            missing_nodes = [
                i
                for p in doc_report["pages"]
                for i in p["issues"]
                if i["type"] == "missing_node"
            ]
            self.assertEqual(len(missing_nodes), 0)


class TestAdversarialLineEstimatorAndEdgeCases(unittest.TestCase):
    """Stress testing _estimate_rendered_lines and edge case inputs."""

    def test_line_estimator_cjk_vs_non_cjk(self):
        """CJK characters (width ~ 1.0 font_size) vs non-CJK (width ~ 0.55 font_size)."""
        box = fitz.Rect(0, 0, 200, 100)  # Width = 200 pt
        font_size = 10.0

        # 40 CJK characters in 200pt box: 40 * 10 = 400pt width -> ceil(400 / 196) = 3 lines
        cjk_item = {
            "translated_text": "这是一段用于测试中文字符行数估算的文本内容，包含四十个汉字字符。"
        }
        cjk_obs = {"text": cjk_item["translated_text"], "actual_bbox": [0, 0, 200, 45]}
        cjk_lines = _estimate_rendered_lines(cjk_item, cjk_obs, box, font_size, 0.5)
        self.assertGreaterEqual(cjk_lines, 2)

        # 10 ASCII characters in 200pt box: 10 * 5.5 = 55pt width -> 1 line
        short_en_item = {"translated_text": "Short text"}
        short_en_obs = {
            "text": short_en_item["translated_text"],
            "actual_bbox": [0, 0, 200, 15],
        }
        en_lines = _estimate_rendered_lines(
            short_en_item, short_en_obs, box, font_size, 0.5
        )
        self.assertEqual(en_lines, 1)

    def test_line_estimator_zero_and_negative_box_dimensions(self):
        """Zero or negative box dimensions must not raise ZeroDivisionError or crash."""
        zero_box = fitz.Rect(50, 50, 50, 50)  # width = 0
        neg_box = fitz.Rect(100, 50, 50, 50)  # width = -50
        item = {"translated_text": "Sample text"}
        obs = {"text": "Sample text", "actual_bbox": [50, 50, 100, 70]}

        lines_zero = _estimate_rendered_lines(item, obs, zero_box, 9.0, 0.5)
        self.assertGreaterEqual(lines_zero, 1)

        lines_neg = _estimate_rendered_lines(item, obs, neg_box, 9.0, 0.5)
        self.assertGreaterEqual(lines_neg, 1)

    def test_empty_text_returns_single_line(self):
        """Empty or whitespace-only text returns 1."""
        box = fitz.Rect(0, 0, 100, 50)
        item = {"translated_text": "   "}
        obs = {"text": "", "actual_bbox": [0, 0, 100, 50]}
        lines = _estimate_rendered_lines(item, obs, box, 9.0, 0.5)
        self.assertEqual(lines, 1)


if __name__ == "__main__":
    unittest.main()
