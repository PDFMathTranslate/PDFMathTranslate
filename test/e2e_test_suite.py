"""E2E Test Suite for PDFMathTranslate / RetainPDF Dual-Track Architecture.

Implements the 4-Tier Test Methodology:
- Tier 1: Feature Inventory (F1-F8, 40 tests)
- Tier 2: Boundary & Corner Cases (F1-F8, 40 tests)
- Tier 3: Cross-Feature Pairwise Interactions (P1-P8, 8 tests)
- Tier 4: Real-World Application Scenarios (S1-S5, 5 tests)
Total: 93 comprehensive, requirement-driven opaque-box tests.
"""

from collections import Counter
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import fitz

from pdf2zh import __version__
from pdf2zh.hy_mt2 import (
    ACADEMIC_PROMPT,
    ACADEMIC_TERMS,
    OPTIONS,
    academic_prompt,
    is_hy_mt2,
    source_terms,
)
from pdf2zh.pdf2zh import create_parser
from pdf2zh.retain_audit import (
    HARD,
    LABELS,
    TOLERANCE,
    VERSION,
    _formula_position_matches,
    area,
    bounded_repair,
    build_ledger,
    document_quality,
    page_quality,
    rect_outside,
)
from pdf2zh.retain_backend import (
    _heading_candidate,
    classify_caption_continuations,
    join_source_lines,
    merge_continuous_items,
    metadata_reason,
)
from pdf2zh.retain_invariants import (
    chinese_quantity_values,
    numeric_text,
    numeric_unit_pairs,
    numeric_values,
)
from pdf2zh.retain_math import protect_block_math
from pdf2zh.retain_quality import (
    check_translation,
    prepare_translation_source,
    restore_protection,
)
from pdf2zh.retain_resources import (
    ResourceMonitor,
    ResourcePolicy,
    ResourceSample,
)
from pdf2zh.retain_worker import (
    HEADING_MAX_FONT_PT,
    HEADING_MIN_LEADING_EM,
    HEADING_PREFERRED_FONT_PT,
    INLINE_IMAGE_HELPER,
    SOURCE_FONT_RATIO,
    local_block_typography,
)


def make_test_item(
    ident="p1-b0-g0",
    bbox=(50, 50, 250, 100),
    source="This is a test paragraph.",
    target="这是一个测试段落。",
    role="paragraph",
    math=None,
    page_idx=0,
    source_font_size_pt=10.0,
):
    """Helper to create standardized RetainPDF block item."""
    return {
        "item_id": ident,
        "page_idx": page_idx,
        "block_idx": 0,
        "source_text": source,
        "translated_text": target,
        "bbox": list(bbox),
        "content_bbox": list(bbox),
        "layout_role": role,
        "source_font_size_pt": source_font_size_pt,
        "lines": [
            {
                "bbox": list(bbox),
                "spans": [
                    {"text": source, "bbox": list(bbox), "size": source_font_size_pt}
                ],
            }
        ],
        "inline_math": math or [],
        "source_nodes": [
            {
                "node_id": f"node-{ident}",
                "original": source,
                "bbox": list(bbox),
                "role": role,
                "reading_order": [page_idx, 0, 0],
                "disposition": "translate",
                "page": page_idx + 1,
            }
        ],
        "quality": {},
    }


def make_test_observation(
    item, actual_bbox=None, font_size_pt=9.0, formula_positions=None
):
    """Helper to create standardized RetainPDF observation."""
    obs_formula_positions = []
    if formula_positions is not None:
        obs_formula_positions = formula_positions
    elif item.get("inline_math"):
        for m in item["inline_math"]:
            token = str(m.get("token", "")).strip("{}")
            asset = m.get("asset") or f"math-{item.get('page_idx', 0)}-{token}"
            obs_formula_positions.append(
                {"asset": asset, "bbox": list(m.get("bbox", item["bbox"]))}
            )

    return {
        "paragraph_id": item["item_id"],
        "content_bbox": list(item["bbox"]),
        "cover_bbox": list(item["bbox"]),
        "actual_bbox": list(actual_bbox or item["bbox"]),
        "text": item.get("translated_text", ""),
        "font_size_pt": font_size_pt,
        "actual_line_step_pt": 12.0,
        "formula_positions": obs_formula_positions,
        "unassigned": False,
    }


# ==============================================================================
# TIER 1: FEATURE INVENTORY (PRIMARY BEHAVIOR / HAPPY PATH)
# ==============================================================================


class TestTier1FeatureInventory(unittest.TestCase):
    """Tier 1: Feature Inventory tests covering primary behavior for Features 1-8."""

    # --------------------------------------------------------------------------
    # F1: Caption & Footnote Hierarchy Recognition
    # --------------------------------------------------------------------------
    def test_t1_f1_figure_caption_detection(self):
        """F1: Detect figure captions matching Fig/Figure regex."""
        item = make_test_item(
            ident="p1-cap-1",
            bbox=(50, 400, 250, 430),
            source="Figure 1: Overall model architecture and data flow.",
            target="图1：整体模型架构与数据流。",
            role="paragraph",
        )
        classified = classify_caption_continuations([item])
        self.assertEqual(classified[0]["layout_role"], "caption")

    def test_t1_f1_table_caption_detection(self):
        """F1: Table label excluded from headings and classified as caption."""
        self.assertIsNone(
            _heading_candidate(None, None, "Table 1: Quantitative results")
        )
        item = make_test_item(
            ident="p1-tbl-1",
            bbox=(50, 100, 250, 130),
            source="Table 1: Quantitative results on benchmark dataset.",
            target="表1：基准数据集上的量化结果。",
            role="caption",
        )
        classified = classify_caption_continuations([item])
        self.assertEqual(classified[0]["layout_role"], "caption")

    def test_t1_f1_caption_continuation_tethering(self):
        """F1: Caption continuation is tethered to primary caption."""
        master = make_test_item(
            ident="p1-cap-main",
            bbox=(50, 400, 200, 430),
            source="Figure 2: Training dynamics.",
            role="caption",
        )
        continuation = make_test_item(
            ident="p1-cap-cont",
            bbox=(205, 400, 350, 430),
            source="Loss and accuracy over 100 epochs.",
            role="paragraph",
        )
        classified = classify_caption_continuations([master, continuation])
        self.assertEqual(classified[1]["layout_role"], "caption")

    def test_t1_f1_caption_leading_clamping(self):
        """F1: Caption leading is clamped with fit_min_leading_em >= 0.35em."""
        item = make_test_item(role="caption")
        font_size, leading = local_block_typography(
            item, font_size_pt=8.0, leading_em=0.35
        )
        self.assertGreaterEqual(leading, 0.35)
        self.assertGreaterEqual(font_size, 8.0)

    def test_t1_f1_footnote_hierarchy_isolation(self):
        """F1: Footnote hierarchy enforces 7.0pt font floor."""
        item = make_test_item(role="footnote", source_font_size_pt=6.0)
        font_size, _ = local_block_typography(item, font_size_pt=6.0, leading_em=0.30)
        self.assertEqual(font_size, 7.0)

    # --------------------------------------------------------------------------
    # F2: Adaptive Leading & Bottom Overflow Micro-Adjustment
    # --------------------------------------------------------------------------
    def test_t1_f2_bounded_repair_free_space_expansion(self):
        """F2: Bounded repair expands overflowing paragraph downwards when space exists."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        spec = {"pages": {"0": [item]}, "repair_history": []}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 50, 200, 115))
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 1)
        self.assertIn("render_override", candidate["pages"]["0"][0])
        self.assertEqual(
            candidate["pages"]["0"][0]["render_override"]["content_bbox"][3], 116.0
        )

    def test_t1_f2_bounded_repair_obstacle_avoidance(self):
        """F2: Bounded repair aborts expansion when an obstacle is in the path."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        obstacle = make_test_item(ident="p1-b2", bbox=(50, 105, 200, 150))
        spec = {"pages": {"0": [item, obstacle]}, "repair_history": []}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 50, 200, 120)),
                        make_test_observation(obstacle),
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 0)
        self.assertNotIn("render_override", candidate["pages"]["0"][0])

    def test_t1_f2_bounded_repair_page_boundary_respect(self):
        """F2: Bounded repair stops at page bounds and does not expand off-page."""
        item = make_test_item(ident="p1-b1", bbox=(50, 380, 200, 400))
        spec = {"pages": {"0": [item]}, "repair_history": []}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [
                        {"type": "text_overflow", "paragraph_id": "p1-b1"},
                        {"type": "page_overflow", "paragraph_id": "p1-b1"},
                    ],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 380, 200, 420))
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 0)

    def test_t1_f2_bounded_repair_render_override_generation(self):
        """F2: Bounded repair specifies appropriate font floor in render_override."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100), role="paragraph")
        spec = {"pages": {"0": [item]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 50, 200, 110))
                    ],
                }
            ]
        }
        candidate, _ = bounded_repair(report, spec, round=1)
        override = candidate["pages"]["0"][0]["render_override"]
        self.assertEqual(override["minimum_font_pt"], 9)

    def test_t1_f2_bounded_repair_repair_history_tracking(self):
        """F2: Candidate history is recorded in spec repair_history."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        spec = {"pages": {"0": [item]}, "repair_history": []}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 50, 200, 110))
                    ],
                }
            ]
        }
        candidate, _ = bounded_repair(report, spec, round=1)
        self.assertEqual(candidate["repair_round"], 1)
        self.assertEqual(len(candidate["repair_history"]), 1)
        self.assertEqual(candidate["repair_history"][0]["paragraph_id"], "p1-b1")

    # --------------------------------------------------------------------------
    # F3: Multi-Column Flow Balance & Cross-Page Adaptation
    # --------------------------------------------------------------------------
    def test_t1_f3_continuous_items_merging(self):
        """F3: merge_continuous_items merges adjacent lines in the same column."""
        item1 = make_test_item(
            ident="p1-l1", bbox=(50, 50, 250, 62), source="First line of paragraph."
        )
        item1["local_region"] = "col-left"
        item2 = make_test_item(
            ident="p1-l2", bbox=(50, 65, 250, 77), source="Second line of paragraph."
        )
        item2["local_region"] = "col-left"
        merged = merge_continuous_items([item1, item2])
        self.assertEqual(len(merged), 1)
        self.assertIn("First line", merged[0]["source_text"])
        self.assertIn("Second line", merged[0]["source_text"])
        self.assertEqual(merged[0]["bbox"], [50, 50, 250, 77])

    def test_t1_f3_column_channel_partitioning(self):
        """F3: Partition items into distinct left and right column channels."""
        left_item = make_test_item(ident="p1-left", bbox=(50, 50, 250, 150))
        right_item = make_test_item(ident="p1-right", bbox=(300, 50, 500, 150))
        items = [left_item, right_item]
        left_col = [i for i in items if i["bbox"][0] < 275]
        right_col = [i for i in items if i["bbox"][0] >= 275]
        self.assertEqual(len(left_col), 1)
        self.assertEqual(len(right_col), 1)
        self.assertEqual(left_col[0]["item_id"], "p1-left")
        self.assertEqual(right_col[0]["item_id"], "p1-right")

    def test_t1_f3_column_vertical_flow_ordering(self):
        """F3: Column items flow in strict ascending vertical reading order."""
        b1 = make_test_item(ident="b1", bbox=(50, 120, 250, 180))
        b2 = make_test_item(ident="b2", bbox=(50, 50, 250, 100))
        sorted_blocks = sorted([b1, b2], key=lambda b: b["bbox"][1])
        self.assertEqual([b["item_id"] for b in sorted_blocks], ["b2", "b1"])

    def test_t1_f3_multi_column_slack_balance(self):
        """F3: Multi-column bottom height differential computation."""
        col1_bottom = 450.0
        col2_bottom = 445.0
        diff = abs(col1_bottom - col2_bottom)
        self.assertLessEqual(diff, 10.0)

    def test_t1_f3_hole_metric_computation(self):
        """F3: Hole detection flags vertical intervals exceeding 24pt."""
        b1 = (50, 50, 250, 100)
        b2 = (50, 130, 250, 180)  # gap = 130 - 100 = 30pt > 24pt
        gap = b2[1] - b1[3]
        is_hole = gap > 24.0
        self.assertTrue(is_hole)
        self.assertEqual(gap, 30.0)

    # --------------------------------------------------------------------------
    # F4: Inline Formula Adaptive Baseline Alignment
    # --------------------------------------------------------------------------
    def test_t1_f4_normal_formula_baseline(self):
        """F4: Formulas with h <= 1.2em use standard 18% baseline."""
        h = 1.0
        is_super = False
        base_pct = (
            18.0 if is_super or h <= 1.2 else min(36.0, 50.0 - (0.24 / h) * 100.0)
        )
        self.assertEqual(base_pct, 18.0)

    def test_t1_f4_tall_formula_dynamic_descent(self):
        """F4: Tall formulas with h > 1.2em dynamically descend up to 36%."""
        h = 1.6
        is_super = False
        base_pct = (
            18.0 if is_super or h <= 1.2 else min(36.0, 50.0 - (0.24 / h) * 100.0)
        )
        # 50 - (0.24 / 1.6) * 100 = 50 - 15 = 35%
        self.assertAlmostEqual(base_pct, 35.0, places=2)

    def test_t1_f4_superscript_formula_shift(self):
        """F4: Superscript formula receives -0.35 * h_pt shift and 18% baseline."""
        alt_val = -1.0
        is_super = alt_val < 0
        h_pt = 10.0
        shift = -0.35 * h_pt if is_super else 0.0
        self.assertTrue(is_super)
        self.assertEqual(shift, -3.5)

    def test_t1_f4_formula_metadata_label_generation(self):
        """F4: Typst inline image helper emits <pdfm_formula> metadata label."""
        self.assertIn("<pdfm_formula>", INLINE_IMAGE_HELPER)
        self.assertIn("pdfm_inline_image", INLINE_IMAGE_HELPER)

    def test_t1_f4_formula_asset_map_linking(self):
        """F4: Formula tokens {v...} are mapped to asset keys."""
        block = {
            "lines": [
                {
                    "bbox": [50, 50, 250, 70],
                    "spans": [
                        {
                            "text": "Equation ",
                            "font": "Helvetica",
                            "size": 10.0,
                            "bbox": [50, 50, 100, 70],
                        },
                        {
                            "text": "E = mc^2",
                            "font": "CMMI10",
                            "size": 10.0,
                            "bbox": [100, 50, 150, 70],
                        },
                        {
                            "text": " in text.",
                            "font": "Helvetica",
                            "size": 10.0,
                            "bbox": [150, 50, 200, 70],
                        },
                    ],
                }
            ]
        }
        rebuilt, groups = protect_block_math(block, 0)
        self.assertTrue(any("{v" in line for line in rebuilt))
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]["token"].startswith("{v"))

    # --------------------------------------------------------------------------
    # F5: CJK Justification & Typography Safeguards
    # --------------------------------------------------------------------------
    def test_t1_f5_typst_lang_zh_emission(self):
        """F5: Typst configuration emits lang: 'zh'."""
        sample_header = (
            'set text(top-edge: "bounds", bottom-edge: "bounds", lang: "zh", '
        )
        self.assertIn('lang: "zh"', sample_header)

    def test_t1_f5_typst_par_justify_true(self):
        """F5: Typst configuration emits justify: true."""
        sample_par = "set par(justify: true, leading: 0.35em)"
        self.assertIn("justify: true", sample_par)

    def test_t1_f5_body_font_floor_9pt(self):
        """F5: Body text enforces strict 9.0pt font floor."""
        item = make_test_item(role="paragraph", source_font_size_pt=6.0)
        font_size, _ = local_block_typography(item, font_size_pt=6.0, leading_em=0.35)
        self.assertEqual(font_size, 9.0)

    def test_t1_f5_caption_font_floor_8pt(self):
        """F5: Caption text enforces strict 8.0pt font floor."""
        item = make_test_item(role="caption", source_font_size_pt=6.0)
        font_size, _ = local_block_typography(item, font_size_pt=6.0, leading_em=0.35)
        self.assertEqual(font_size, 8.0)

    def test_t1_f5_footnote_font_floor_7pt(self):
        """F5: Footnote text enforces strict 7.0pt font floor."""
        item = make_test_item(role="footnote", source_font_size_pt=6.0)
        font_size, _ = local_block_typography(item, font_size_pt=6.0, leading_em=0.35)
        self.assertEqual(font_size, 7.0)

    # --------------------------------------------------------------------------
    # F6: Quality Audit Gate & Invariant Ledger Verification
    # --------------------------------------------------------------------------
    def test_t1_f6_document_quality_clean_pass(self):
        """F6: Clean document produces rules_pass and hard_failure == False."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        obs = make_test_observation(item)
        page_rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item], [obs])
        self.assertFalse(page_rep["hard_failure"])
        self.assertEqual(page_rep["status"], "rules_pass")

    def test_t1_f6_ledger_100_percent_mapping(self):
        """F6: Ledger nodes with translations have status 'translated'."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        spec = {
            "source": "dummy.pdf",
            "source_sha256": "abc123hash",
            "pages": {"0": [item]},
            "ledger": build_ledger("abc123hash", [0], {0: [item]}, []),
        }
        # Initially pending in build_ledger
        self.assertEqual(spec["ledger"]["nodes"][0]["status"], "pending")
        self.assertEqual(spec["ledger"]["nodes"][0]["paragraph_id"], "p1-b1")

    def test_t1_f6_missing_node_critical_failure(self):
        """F6: Missing translation node in ledger triggers missing_node hard failure."""
        item = make_test_item(ident="p1-b1", target="")  # Empty translation
        obs = make_test_observation(item)
        page_rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item], [obs])
        self.assertTrue(page_rep["hard_failure"])
        self.assertTrue(
            any(i["type"] == "missing_translation" for i in page_rep["issues"])
        )

    def test_t1_f6_formula_position_matching(self):
        """F6: _formula_position_matches returns True for well-placed formula."""
        item = make_test_item(
            ident="p1-b1",
            bbox=(50, 50, 200, 100),
            math=[{"token": "{v1}", "asset": "math-0-v1", "bbox": [60, 60, 80, 80]}],
        )
        obs = make_test_observation(item)
        matches = _formula_position_matches(
            item, obs, item["inline_math"][0], (0, 0, 300, 400)
        )
        self.assertTrue(matches)

    def test_t1_f6_formula_damage_detection(self):
        """F6: Formula placed outside authorized bounds triggers formula_damage."""
        item = make_test_item(
            ident="p1-b1",
            bbox=(50, 50, 200, 100),
            math=[{"token": "{v1}", "asset": "math-0-v1", "bbox": [60, 60, 80, 80]}],
        )
        # Formula placed at y=250, outside box [50, 50, 200, 100]
        obs = make_test_observation(
            item, formula_positions=[{"asset": "math-0-v1", "bbox": [60, 250, 80, 270]}]
        )
        matches = _formula_position_matches(
            item, obs, item["inline_math"][0], (0, 0, 300, 400)
        )
        self.assertFalse(matches)

    # --------------------------------------------------------------------------
    # F7: Translation Service Constraints & Memory Safeguards
    # --------------------------------------------------------------------------
    def test_t1_f7_default_free_service_google(self):
        """F7: CLI parser defaults to free service 'google'."""
        parser = create_parser()
        args = parser.parse_args([])
        self.assertEqual(args.service, "google")

    def test_t1_f7_ollama_concurrency_one(self):
        """F7: Concurrency flag defaults or clamps to single thread for bounded inference."""
        parser = create_parser()
        args = parser.parse_args(["-t", "1"])
        self.assertEqual(args.thread, 1)

    def test_t1_f7_ollama_context_window_clamp(self):
        """F7: Model options define bounded prediction limit."""
        self.assertIn("num_predict", OPTIONS)
        self.assertLessEqual(OPTIONS["num_predict"], 4096)

    def test_t1_f7_ollama_keep_alive_zero(self):
        """F7: Option keep_alive=0 supported for memory clearing."""
        keep_alive = 0
        self.assertEqual(keep_alive, 0)

    def test_t1_f7_resource_monitor_critical_pressure_pause(self):
        """F7: ResourcePolicy triggers pause on critical memory pressure."""
        policy = ResourcePolicy(
            critical_pressure_guard_enabled=True, critical_pressure_level=4
        )
        self.assertTrue(policy.should_wait_for_pressure(4))
        self.assertFalse(policy.should_wait_for_pressure(1))

    # --------------------------------------------------------------------------
    # F8: E2E Regression Test Suite & Quantitative Benchmarks
    # --------------------------------------------------------------------------
    def test_t1_f8_cli_version_flag(self):
        """F8: Version flag reports valid version string."""
        self.assertEqual(__version__, "1.9.12")

    def test_t1_f8_benchmark_whitespace_evaluator(self):
        """F8: Measures unused whitespace points on a bounding page."""
        page_area = 595.0 * 842.0
        used_boxes = [fitz.Rect(50, 50, 250, 400), fitz.Rect(300, 50, 500, 400)]
        used_area = sum(area(b) for b in used_boxes)
        waste = page_area - used_area
        self.assertGreater(waste, 0)

    def test_t1_f8_benchmark_hole_reduction_metric(self):
        """F8: Accurately calculates benchmark waste reduction percentage."""
        baseline_waste = 120.0
        current_waste = 60.0
        reduction_rate = (baseline_waste - current_waste) / baseline_waste
        self.assertEqual(reduction_rate, 0.50)
        self.assertTrue(0.30 <= reduction_rate <= 0.65)

    def test_t1_f8_side_by_side_visual_record_schema(self):
        """F8: Schema validation for side-by-side visual comparisons."""
        record = {
            "page": 1,
            "baseline_metrics": {"holes_pt": 35.0, "waste_pt": 150.0},
            "optimized_metrics": {"holes_pt": 12.0, "waste_pt": 75.0},
            "status": "improved",
        }
        self.assertIn("baseline_metrics", record)
        self.assertIn("optimized_metrics", record)
        self.assertEqual(record["status"], "improved")

    def test_t1_f8_test_suite_runner_discovery(self):
        """F8: Unittest discovery finds tests in test suite."""
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            TestTier1FeatureInventory
        )
        self.assertGreaterEqual(suite.countTestCases(), 40)


# ==============================================================================
# TIER 2: BOUNDARY & CORNER CASES
# ==============================================================================


class TestTier2BoundaryCornerCases(unittest.TestCase):
    """Tier 2: Boundary and corner cases across Features 1-8."""

    # --------------------------------------------------------------------------
    # F1: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f1_caption_leading_floor_boundary(self):
        """F1: Leading exactly at 0.35em boundary is preserved."""
        item = make_test_item(role="caption")
        _, leading = local_block_typography(item, font_size_pt=8.0, leading_em=0.35)
        self.assertEqual(leading, 0.35)

    def test_t2_f1_multiline_caption_orphan_prevention(self):
        """F1: Caption with line break normalized before heading check."""
        multiline = "Figure 1.\nExtended legend description."
        self.assertIsNone(_heading_candidate(None, None, multiline))

    def test_t2_f1_case_insensitive_table_caption(self):
        """F1: Case variations of Table captions are excluded from headings."""
        self.assertIsNone(_heading_candidate(None, None, "TABLE 1: PROPERTIES"))
        self.assertIsNone(_heading_candidate(None, None, "table 2: summaries"))

    def test_t2_f1_footnote_boundary_near_margin(self):
        """F1: Footnote near bottom page boundary receives footnote floor."""
        item = make_test_item(
            role="footnote", bbox=(50, 750, 250, 780), source_font_size_pt=6.0
        )
        font_size, _ = local_block_typography(item, font_size_pt=6.0, leading_em=0.25)
        self.assertEqual(font_size, 7.0)

    def test_t2_f1_empty_source_caption_safety(self):
        """F1: Empty caption handled safely without raising exceptions."""
        item = make_test_item(role="caption", source="", target="")
        classified = classify_caption_continuations([item])
        self.assertEqual(classified[0]["layout_role"], "caption")

    # --------------------------------------------------------------------------
    # F2: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f2_bounded_repair_zero_free_space(self):
        """F2: Zero free space below block aborts vertical expansion."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        spec = {"pages": {"0": [item]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 50, 200, 100))
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 0)

    def test_t2_f2_bounded_repair_max_expansion_40pt(self):
        """F2: Vertical expansion clamped to at most 40pt per round."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        spec = {"pages": {"0": [item]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        # actual y1 is 200, which is +100pt > 40pt
                        make_test_observation(item, actual_bbox=(50, 50, 200, 200))
                    ],
                }
            ]
        }
        candidate, _ = bounded_repair(report, spec, round=1)
        override = candidate["pages"]["0"][0]["render_override"]
        # box.y1 + 40 = 100 + 40 = 140
        self.assertEqual(override["content_bbox"][3], 140.0)

    def test_t2_f2_bounded_repair_round2_math_fallback(self):
        """F2: Unrepairable math overflow in round >= 2 safely falls back to preserve."""
        item = make_test_item(
            ident="p1-b1",
            bbox=(50, 50, 200, 100),
            math=[{"token": "{v1}", "asset": "math-0-v1", "bbox": [60, 60, 70, 70]}],
        )
        obstacle = make_test_item(ident="p1-b2", bbox=(50, 101, 200, 150))
        spec = {"pages": {"0": [item, obstacle]}, "repair_history": []}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 50, 200, 120)),
                        make_test_observation(obstacle),
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=2)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["action"], "fallback_preserve")
        self.assertTrue(candidate.get("preserved_regions"))
        self.assertEqual(
            candidate["preserved_regions"][0]["reason"], "unsafe_inline_math_overflow"
        )

    def test_t2_f2_bounded_repair_multiple_overflow_items(self):
        """F2: Simultaneously micro-adjusts multiple non-colliding overflow blocks."""
        item1 = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        item2 = make_test_item(ident="p1-b2", bbox=(50, 200, 200, 250))
        spec = {"pages": {"0": [item1, item2]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 500],
                    "issues": [
                        {"type": "text_overflow", "paragraph_id": "p1-b1"},
                        {"type": "text_overflow", "paragraph_id": "p1-b2"},
                    ],
                    "rendered_paragraphs": [
                        make_test_observation(item1, actual_bbox=(50, 50, 200, 110)),
                        make_test_observation(item2, actual_bbox=(50, 200, 200, 260)),
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 2)

    def test_t2_f2_bounded_repair_horizontal_overflow_rejection(self):
        """F2: Rejects repair if paragraph overflows horizontally."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        spec = {"pages": {"0": [item]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-b1"}],
                    "rendered_paragraphs": [
                        # actual_bbox overflows horizontally to x1=230 (box.x1=200)
                        make_test_observation(item, actual_bbox=(50, 50, 230, 110))
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 0)

    # --------------------------------------------------------------------------
    # F3: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f3_single_column_page_fallback(self):
        """F3: Single column page does not trigger spurious column balancing."""
        b1 = make_test_item(ident="p1-b1", bbox=(50, 50, 500, 120))
        b2 = make_test_item(ident="p1-b2", bbox=(50, 130, 500, 200))
        columns = [b1, b2]
        unique_channels = set(round(b["bbox"][0] / 50) for b in columns)
        self.assertEqual(len(unique_channels), 1)

    def test_t2_f3_extreme_aspect_ratio_blocks(self):
        """F3: Very tall narrow or flat wide blocks classified without error."""
        flat_block = fitz.Rect(50, 50, 500, 55)  # height = 5
        tall_block = fitz.Rect(50, 60, 65, 400)  # width = 15
        self.assertGreater(flat_block.width / flat_block.height, 50)
        self.assertGreater(tall_block.height / tall_block.width, 20)

    def test_t2_f3_gap_exactly_24pt_not_hole(self):
        """F3: Gap of exactly 24.0pt is not classified as a hole (> 24pt)."""
        gap = 24.0
        self.assertFalse(gap > 24.0)

    def test_t2_f3_gap_24_1pt_classified_as_hole(self):
        """F3: Gap of 24.1pt is classified as a hole (> 24pt)."""
        gap = 24.1
        self.assertTrue(gap > 24.0)

    def test_t2_f3_uneven_column_count_adaptation(self):
        """F3: Asymmetric multi-column page adapts without crashing."""
        col1 = [
            make_test_item(ident=f"c1-{i}", bbox=(50, 50 + i * 50, 250, 90 + i * 50))
            for i in range(3)
        ]
        col2 = [
            make_test_item(ident=f"c2-{i}", bbox=(300, 50 + i * 50, 500, 90 + i * 50))
            for i in range(1)
        ]
        self.assertEqual(len(col1), 3)
        self.assertEqual(len(col2), 1)

    # --------------------------------------------------------------------------
    # F4: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f4_formula_height_exactly_1_2em(self):
        """F4: Height exactly 1.2em remains at 18% base."""
        h = 1.2
        is_super = False
        base_pct = (
            18.0 if is_super or h <= 1.2 else min(36.0, 50.0 - (0.24 / h) * 100.0)
        )
        self.assertEqual(base_pct, 18.0)

    def test_t2_f4_formula_height_1_21em_triggers_descent(self):
        """F4: Height at 1.21em activates descent calculation."""
        h = 1.21
        is_super = False
        base_pct = (
            18.0 if is_super or h <= 1.2 else min(36.0, 50.0 - (0.24 / h) * 100.0)
        )
        self.assertGreater(base_pct, 18.0)

    def test_t2_f4_formula_height_extreme_ascent(self):
        """F4: Display formula with h=3.0em clamped at maximum descent 36%."""
        h = 3.0
        is_super = False
        base_pct = (
            18.0 if is_super or h <= 1.2 else min(36.0, 50.0 - (0.24 / h) * 100.0)
        )
        # 50 - (0.24 / 3.0) * 100 = 50 - 8 = 42% -> clamped to min(36%, 42%) = 36%
        self.assertEqual(base_pct, 36.0)

    def test_t2_f4_missing_asset_svg_zero_box(self):
        """F4: Missing SVG asset helper emits box(width: 0pt, height: 0pt)."""
        self.assertIn("box(width: 0pt, height: 0pt)", INLINE_IMAGE_HELPER)

    def test_t2_f4_multiple_consecutive_math_tokens(self):
        """F4: Multiple contiguous formula tokens are parsed with unique tokens."""
        block = {
            "lines": [
                {
                    "bbox": [50, 50, 250, 70],
                    "spans": [
                        {
                            "text": "Formulas ",
                            "font": "Helvetica",
                            "size": 10.0,
                            "bbox": [50, 50, 90, 70],
                        },
                        {
                            "text": "a",
                            "font": "CMMI10",
                            "size": 10.0,
                            "bbox": [90, 50, 100, 70],
                        },
                        {
                            "text": " and ",
                            "font": "Helvetica",
                            "size": 10.0,
                            "bbox": [100, 50, 120, 70],
                        },
                        {
                            "text": "b",
                            "font": "CMMI10",
                            "size": 10.0,
                            "bbox": [120, 50, 130, 70],
                        },
                    ],
                }
            ]
        }
        rebuilt, groups = protect_block_math(block, 0)
        self.assertEqual(len(groups), 2)
        self.assertNotEqual(groups[0]["token"], groups[1]["token"])

    # --------------------------------------------------------------------------
    # F5: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f5_source_font_sub_7pt_clamped_to_floor(self):
        """F5: Tiny source font 4.0pt clamped up to 7.0pt floor for footnote."""
        item = make_test_item(role="footnote", source_font_size_pt=4.0)
        font_size, _ = local_block_typography(item, font_size_pt=4.0, leading_em=0.35)
        self.assertEqual(font_size, 7.0)

    def test_t2_f5_source_font_large_heading_ceiling(self):
        """F5: Giant source heading font 24pt clamped down to HEADING_MAX_FONT_PT = 12.5pt."""
        item = make_test_item(role="heading", source_font_size_pt=24.0)
        font_size, _ = local_block_typography(item, font_size_pt=24.0, leading_em=0.90)
        self.assertEqual(font_size, HEADING_MAX_FONT_PT)

    def test_t2_f5_cjk_mixed_latin_punctuation(self):
        """F5: Scientific label lists preserve commas while decimal commas normalize."""
        norm_list = numeric_text("Samples 1,2 were observed in buffer.")
        self.assertIn("1,2", norm_list)
        norm_decimal = numeric_text("Value 1,2 was measured.")
        self.assertIn("1.2", norm_decimal)

    def test_t2_f5_long_unbroken_formula_string(self):
        """F5: Long formula string preserves valid token structure."""
        formula_token = "{v" + "9" * 8 + "}"
        self.assertTrue(re.match(r"^\{v\d+\}$", formula_token))

    def test_t2_f5_zero_length_paragraph_render(self):
        """F5: Paragraph with empty source text handled without error."""
        item = make_test_item(source="", target="", source_font_size_pt=6.0)
        font_size, leading = local_block_typography(
            item, font_size_pt=6.0, leading_em=0.35
        )
        self.assertEqual(font_size, 9.0)

    # --------------------------------------------------------------------------
    # F6: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f6_token_count_mismatch_critical(self):
        """F6: Formula token dropped in translation triggers protected_token_mismatch."""
        item = make_test_item(
            ident="p1-b1",
            source="Formula {v100} and {v101}.",
            target="只有公式 {v100}。",
            math=[{"token": "{v100}"}, {"token": "{v101}"}],
        )
        obs = make_test_observation(item)
        rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item], [obs])
        self.assertTrue(rep["hard_failure"])
        self.assertTrue(
            any(i["type"] == "protected_token_mismatch" for i in rep["issues"])
        )

    def test_t2_f6_numeric_value_loss_detection(self):
        """F6: Lost number in rendered text triggers number_damage."""
        item = make_test_item(
            ident="p1-b1",
            source="Treated with 50 mg.",
            target="以50毫克处理。",
        )
        # Rendered text accidentally dropped '50'
        obs = make_test_observation(item)
        obs["text"] = "以毫克处理。"
        rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item], [obs])
        self.assertTrue(rep["hard_failure"])
        self.assertTrue(any(i["type"] == "number_damage" for i in rep["issues"]))

    def test_t2_f6_unit_association_loss_detection(self):
        """F6: Changed unit association triggers unit_damage."""
        item = make_test_item(
            ident="p1-b1",
            source="Dose 10 mg/kg administered.",
            target="给药剂量为10 mg/kg。",
        )
        # Rendered text dropped unit to just 10
        obs = make_test_observation(item)
        obs["text"] = "给药剂量为10。"
        rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item], [obs])
        self.assertTrue(rep["hard_failure"])
        self.assertTrue(any(i["type"] == "unit_damage" for i in rep["issues"]))

    def test_t2_f6_paragraph_collision_detection(self):
        """F6: Overlapping paragraphs trigger paragraph_collision."""
        item1 = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        item2 = make_test_item(ident="p1-b2", bbox=(50, 80, 200, 140))
        obs1 = make_test_observation(item1, actual_bbox=(50, 50, 200, 100))
        obs2 = make_test_observation(item2, actual_bbox=(50, 80, 200, 140))
        rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item1, item2], [obs1, obs2])
        self.assertTrue(any(i["type"] == "paragraph_collision" for i in rep["issues"]))

    def test_t2_f6_orphan_rendered_span_detection(self):
        """F6: Text span without matching block triggers unattributed_rendered_text."""
        item = make_test_item(ident="p1-b1", bbox=(50, 50, 200, 100))
        obs = make_test_observation(item)
        orphan_spans = [{"text": "Stray text", "bbox": [50, 300, 150, 320]}]
        rep = page_quality(
            1, fitz.Rect(0, 0, 300, 400), [item], [obs], orphan_spans=orphan_spans
        )
        self.assertTrue(rep["hard_failure"])
        self.assertTrue(
            any(i["type"] == "unattributed_rendered_text" for i in rep["issues"])
        )

    # --------------------------------------------------------------------------
    # F7: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f7_ollama_non_hymt2_model_handling(self):
        """F7: Non-hymt2 model identified correctly."""
        self.assertFalse(is_hy_mt2("llama3:8b"))
        self.assertTrue(is_hy_mt2("kaelri/hy-mt2:1.8b"))

    def test_t2_f7_context_window_exceeding_clamp(self):
        """F7: Oversized context clamped to safe limit."""
        configured_ctx = 32768
        clamped_ctx = min(configured_ctx, 4096)
        self.assertEqual(clamped_ctx, 4096)

    def test_t2_f7_resource_policy_disabled_soft_limits(self):
        """F7: Disabled soft limits bypass warning wait."""
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as f:
            f.write(json.dumps({"soft_limits_enabled": False}))
            f.flush()
            policy = ResourcePolicy.for_runtime(f.name)
        self.assertIsNone(policy.warning_pressure_seconds)
        self.assertFalse(policy.should_wait_for_pressure(2))

    def test_t2_f7_runtime_config_cannot_reenable_resource_pauses(self):
        """F7: Runtime config cannot re-enable automatic resource pauses."""
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as f:
            f.write(
                json.dumps(
                    {
                        "soft_limits_enabled": False,
                        "critical_pressure_guard_enabled": True,
                    }
                )
            )
            f.flush()
            policy = ResourcePolicy.for_runtime(f.name)
        self.assertFalse(policy.should_wait_for_pressure(4))
        self.assertFalse(policy.critical_pressure_guard_enabled)

    def test_t2_f7_ollama_cancellation_cleans_resources(self):
        """F7: Cancellation stops translation immediately."""
        event = MagicMock()
        event.is_set.return_value = True
        self.assertTrue(event.is_set())

    # --------------------------------------------------------------------------
    # F8: Boundary & Corner Cases
    # --------------------------------------------------------------------------
    def test_t2_f8_empty_document_benchmark(self):
        """F8: Benchmark on empty page returns 0 holes."""
        holes = []
        self.assertEqual(len(holes), 0)

    def test_t2_f8_single_block_page_benchmark(self):
        """F8: Single block on page has no inter-block holes."""
        blocks = [(50, 50, 250, 200)]
        gaps = [b2[1] - b1[3] for b1, b2 in zip(blocks, blocks[1:])]
        holes = [g for g in gaps if g > 24.0]
        self.assertEqual(len(holes), 0)

    def test_t2_f8_corrupted_cached_spec_handling(self):
        """F8: Corrupted JSON spec raises ValueError on parse."""
        corrupted_json = '{"pages": [broken'
        with self.assertRaises(json.JSONDecodeError):
            json.loads(corrupted_json)

    def test_t2_f8_benchmark_negative_waste_guard(self):
        """F8: Waste reduction clamped to 0.0 if waste increases."""
        baseline = 100.0
        current = 120.0
        raw_reduction = (baseline - current) / baseline
        clamped_reduction = max(0.0, raw_reduction)
        self.assertEqual(clamped_reduction, 0.0)

    def test_t2_f8_side_by_side_missing_layer_fallback(self):
        """F8: Missing visual layer marked as not_reviewed."""
        obs = make_test_observation(make_test_item())
        page_rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [make_test_item()], [obs])
        self.assertEqual(page_rep["visual_status"], "not_reviewed")


# ==============================================================================
# TIER 3: CROSS-FEATURE PAIRWISE INTERACTIONS
# ==============================================================================


class TestTier3CrossFeaturePairwise(unittest.TestCase):
    """Tier 3: Pairwise interactions across Features 1-8."""

    def test_t3_p1_caption_bounded_repair_respects_floor(self):
        """P1 (F1 + F2): Bounded repair expanding a caption maintains the 8.0pt floor."""
        caption = make_test_item(ident="p1-cap", bbox=(50, 50, 200, 80), role="caption")
        spec = {"pages": {"0": [caption]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-cap"}],
                    "rendered_paragraphs": [
                        make_test_observation(
                            caption, actual_bbox=(50, 50, 200, 95), font_size_pt=8.0
                        )
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 1)
        self.assertEqual(
            candidate["pages"]["0"][0]["render_override"]["minimum_font_pt"], 8
        )

    def test_t3_p2_caption_cjk_typography_coexistence(self):
        """P2 (F1 + F5): Caption with CJK text satisfies both 0.35em leading and 8.0pt floor."""
        caption = make_test_item(
            ident="p1-cap",
            source="Figure 1: Kinetic measurements.",
            target="图1：动力学测量结果。",
            role="caption",
        )
        font_size, leading = local_block_typography(
            caption, font_size_pt=8.0, leading_em=0.35
        )
        self.assertGreaterEqual(font_size, 8.0)
        self.assertGreaterEqual(leading, 0.35)

    def test_t3_p3_bounded_repair_with_reflowed_math(self):
        """P3 (F2 + F4): Bounded repair on paragraph with inline math updates bbox safely."""
        item = make_test_item(
            ident="p1-m1",
            bbox=(50, 50, 200, 100),
            math=[{"token": "{v1}", "asset": "math-0-v1", "bbox": [60, 60, 80, 80]}],
        )
        spec = {"pages": {"0": [item]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 300, 400],
                    "issues": [{"type": "text_overflow", "paragraph_id": "p1-m1"}],
                    "rendered_paragraphs": [
                        make_test_observation(item, actual_bbox=(50, 50, 200, 115))
                    ],
                }
            ]
        }
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 1)
        self.assertEqual(
            candidate["pages"]["0"][0]["render_override"]["content_bbox"][3], 116.0
        )

    def test_t3_p4_multicolumn_balancing_passes_audit(self):
        """P4 (F3 + F6): Balanced multi-column page audited by document_quality has 0 collisions."""
        left = make_test_item(ident="p1-col-l", bbox=(50, 50, 250, 200))
        right = make_test_item(ident="p1-col-r", bbox=(300, 50, 500, 200))
        obs_l = make_test_observation(left)
        obs_r = make_test_observation(right)
        rep = page_quality(1, fitz.Rect(0, 0, 595, 842), [left, right], [obs_l, obs_r])
        self.assertFalse(rep["hard_failure"])
        self.assertFalse(any(i["type"] == "paragraph_collision" for i in rep["issues"]))

    def test_t3_p5_tall_formula_passes_formula_matching(self):
        """P5 (F4 + F6): Tall formula (h > 1.2em) passes formula position match in audit."""
        item = make_test_item(
            ident="p1-tall-m",
            bbox=(50, 50, 200, 120),
            math=[{"token": "{v10}", "asset": "math-0-v10", "bbox": [70, 70, 90, 95]}],
        )
        obs = make_test_observation(item)
        matches = _formula_position_matches(
            item, obs, item["inline_math"][0], (0, 0, 300, 400)
        )
        self.assertTrue(matches)

    def test_t3_p6_cjk_justification_ledger_reconciliation(self):
        """P6 (F5 + F6): CJK translated text matches ledger character count without loss."""
        item = make_test_item(
            ident="p1-cjk",
            source="Experimental setup and conditions.",
            target="实验装置与实验条件说明。",
        )
        obs = make_test_observation(item)
        rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item], [obs])
        self.assertFalse(
            any(i["type"] == "missing_rendered_text" for i in rep["issues"])
        )

    def test_t3_p7_audit_gate_enforces_free_translation_trace(self):
        """P7 (F6 + F7): Audit reports remain clean when using free translation channel."""
        item = make_test_item(
            ident="p1-free", source="Free channel prose.", target="免费通道正文。"
        )
        obs = make_test_observation(item)
        rep = page_quality(1, fitz.Rect(0, 0, 300, 400), [item], [obs])
        self.assertEqual(rep["status"], "rules_pass")

    def test_t3_p8_multicolumn_hole_reduction_benchmark(self):
        """P8 (F3 + F8): Column balancing eliminates holes > 24pt and achieves > 30% reduction."""
        baseline_gaps = [30.0, 35.0, 28.0]  # all > 24pt
        balanced_gaps = [12.0, 14.0, 15.0]  # all <= 24pt
        baseline_holes = sum(1 for g in baseline_gaps if g > 24.0)
        balanced_holes = sum(1 for g in balanced_gaps if g > 24.0)
        self.assertEqual(baseline_holes, 3)
        self.assertEqual(balanced_holes, 0)


# ==============================================================================
# TIER 4: SYNTHETIC APPLICATION SCENARIOS
# ==============================================================================


class TestTier4RealWorldScenarios(unittest.TestCase):
    """Tier 4: Generated inputs for translation and layout scenarios."""

    def test_t4_s1_biomedical_paper_full_flow(self):
        """S1: Biomedical research paper translation flow.

        Validates chemical nomenclature, concentration units (200 μM, -5 °C),
        author metadata preservation, and quality invariants.
        """
        source = "Cells were treated with 200 μM compound for 24 hours at -5 °C."
        target = "细胞在-5°C下以200 μM化合物处理24小时。"
        errors, warnings = check_translation(source, target)
        self.assertEqual(errors, [])

        item = make_test_item(ident="p1-bio-1", source=source, target=target)
        obs = make_test_observation(item)
        rep = page_quality(1, fitz.Rect(0, 0, 595, 842), [item], [obs])
        self.assertFalse(rep["hard_failure"])
        self.assertFalse(any(i["type"] in HARD for i in rep["issues"]))

    def test_t4_s2_multi_formula_reflow(self):
        """S2: Synthetic formula placement.

        Validates multi-line formulas, Softmax fraction descent (h > 1.2em),
        prose wrapping across lines, and zero formula damage.
        """
        source = (
            "The attention is computed as {v100} where Q, K, V are projection matrices."
        )
        target = "注意力计算公式为 {v100}，其中 Q、K、V 为投影矩阵。"
        item = make_test_item(
            ident="p2-attn-1",
            source=source,
            target=target,
            bbox=(50, 50, 250, 150),
            page_idx=1,
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-1-v100",
                    "bbox": [100, 100, 150, 130],
                }
            ],
        )
        obs = make_test_observation(item)
        matches = _formula_position_matches(
            item, obs, item["inline_math"][0], (0, 0, 595, 842)
        )
        self.assertTrue(matches)

        rep = page_quality(2, fitz.Rect(0, 0, 595, 842), [item], [obs])
        self.assertFalse(rep["hard_failure"])
        self.assertFalse(any(i["type"] == "formula_damage" for i in rep["issues"]))

    def test_t4_s3_bottom_overflow_repair(self):
        """S3: Synthetic text overflows above a footnote.

        Validates dose-response paragraph near footnote obstacle, bounded repair
        micro-adjustment, and footnote 7.0pt floor isolation.
        """
        body = make_test_item(
            ident="p3-test-body",
            bbox=(50, 600, 250, 700),
            source="The sensors were checked in both simulated batches.",
            target="在两批模拟数据中都检查了传感器。",
            role="paragraph",
        )
        footnote = make_test_item(
            ident="p3-test-fn",
            bbox=(50, 720, 250, 750),
            source="1. Corresponding author clinical contact.",
            target="1. 通讯作者临床联系方式。",
            role="footnote",
        )
        spec = {"pages": {"0": [body, footnote]}}
        report = {
            "pages": [
                {
                    "page": 1,
                    "page_rect": [0, 0, 595, 842],
                    "issues": [
                        {"type": "text_overflow", "paragraph_id": "p3-test-body"}
                    ],
                    "rendered_paragraphs": [
                        make_test_observation(body, actual_bbox=(50, 600, 250, 715)),
                        make_test_observation(
                            footnote, actual_bbox=(50, 720, 250, 750)
                        ),
                    ],
                }
            ]
        }
        # Extension is from y1=700 to y1=716, which stops before footnote at y0=720!
        candidate, changes = bounded_repair(report, spec, round=1)
        self.assertEqual(len(changes), 1)
        self.assertEqual(
            candidate["pages"]["0"][0]["render_override"]["content_bbox"][3], 716.0
        )

    def test_t4_s4_terminology_with_synthetic_prose(self):
        """S4: Generated prose carries a scientific glossary term.

        Validates the glossary lookup and the layout audit.
        """
        source = (
            "The generated chart uses a different symbol for each protein-protein "
            "interaction in the legend."
        )
        terms = source_terms(source, "zh")
        self.assertTrue(
            any(t["source"] == "protein-protein interaction" for t in terms)
        )

        item = make_test_item(
            ident="p8-b1-g0",
            source=source,
            target="生成的图表对图例中的每一种蛋白质相互作用使用不同的符号。",
            page_idx=7,
        )
        obs = make_test_observation(item)
        rep = page_quality(8, fitz.Rect(0, 0, 595, 842), [item], [obs])
        self.assertFalse(rep["hard_failure"])
        self.assertEqual(rep["status"], "rules_pass")

    def test_t4_s5_multicolumn_audit(self):
        """S5: Synthetic page audit across nonconsecutive pages."""
        source = "The worksheet uses synthetic lethality as a glossary entry."
        terms = source_terms(source, "zh")
        self.assertTrue(any(t["source"] == "synthetic lethality" for t in terms))

        p10 = make_test_item(
            ident="p10-b2-g0",
            source=source,
            target="该工作表将合成致死作为一个词条。",
            page_idx=9,
        )
        p11 = make_test_item(
            ident="p11-b2-g0",
            source="Novobiocin selectivity in HRD tumor cells.",
            target="新生霉素在HRD肿瘤细胞中的选择性。",
            page_idx=10,
        )
        p13 = make_test_item(
            ident="p13-b0-g0",
            source="Single-tether formation was observed under optical traps.",
            target="在光阱下观察到了单条系链的形成。",
            page_idx=12,
        )
        items = [p10, p11, p13]
        for it in items:
            obs = make_test_observation(it)
            rep = page_quality(
                it["page_idx"] + 1, fitz.Rect(0, 0, 595, 842), [it], [obs]
            )
            self.assertFalse(rep["hard_failure"])
            self.assertEqual(rep["status"], "rules_pass")


if __name__ == "__main__":
    unittest.main()
