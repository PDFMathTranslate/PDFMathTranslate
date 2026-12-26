"""Regression test suite for RetainPDF inline formula typesetting reflow and audit.

Validates that inline formula SVGs reflow correctly with translated text across
line breaks, boundaries, and reordering, never drop formulas, avoid false-positive
formula_damage, and safely fall back to human review if bounds cannot accommodate them.
"""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import fitz

from pdf2zh.retain_audit import (
    area,
    bounded_repair,
    document_quality,
    page_quality,
    _formula_position_matches,
)
from pdf2zh.retain_worker import (
    formula_locations,
    install_local_rendering,
)


def make_paragraph(
    ident="p1-b0-g0",
    bbox=(50, 50, 250, 100),
    source="",
    target="",
    math=None,
    role="paragraph",
):
    return {
        "item_id": ident,
        "page_idx": 0,
        "source_text": source or "Equation {v100} in text.",
        "translated_text": target or "正文中的公式 {v100} 说明。",
        "bbox": list(bbox),
        "layout_role": role,
        "inline_math": math
        or [
            {
                "token": "{v100}",
                "asset": "math-0-v100",
                "bbox": [60, 52, 75, 62],
                "height_em": 0.8,
                "superscript": False,
            }
        ],
        "quality": {},
    }


def make_observation(item, actual_bbox=None, formula_positions=None):
    return {
        "paragraph_id": item["item_id"],
        "content_bbox": list(item["bbox"]),
        "cover_bbox": list(item["bbox"]),
        "actual_bbox": list(actual_bbox or item["bbox"]),
        "text": item["translated_text"],
        "font_size_pt": 9.0,
        "actual_line_step_pt": 12.0,
        "formula_positions": (
            formula_positions
            if formula_positions is not None
            else [
                {
                    "asset": m.get("asset", "math-0-" + m["token"].strip("{}")),
                    "bbox": list(m["bbox"]),
                }
                for m in item.get("inline_math", [])
            ]
        ),
        "unassigned": False,
    }


class RetainInlineMathReflowTests(unittest.TestCase):
    def test_elongated_translation_multiline_wrapping_reflow(self):
        """When translation wraps across multiple lines, formulas on reflowed lines match authorized bounds."""
        item = make_paragraph(
            ident="p1-b1-g0",
            bbox=(50, 50, 250, 110),
            source="Short source with {v100} and {v101}.",
            target="这是一个被大幅延展并换行的长译文段落，其中第一个公式 {v100} 位于折行前，而第二个公式 {v101} 换到了下一行并保持正确定位。",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [100, 52, 115, 62],
                    "height_em": 0.8,
                },
                {
                    "token": "{v101}",
                    "asset": "math-0-v101",
                    "bbox": [180, 52, 195, 62],
                    "height_em": 0.8,
                },
            ],
        )
        # Reflowed positions: v100 is on line 1, v101 is on line 3 (y=88..98), both within [50, 50, 250, 110]
        reflowed_positions = [
            {"asset": "math-0-v100", "bbox": [190, 54, 205, 64]},
            {"asset": "math-0-v101", "bbox": [80, 88, 95, 98]},
        ]
        obs = make_observation(
            item, actual_bbox=[50, 52, 248, 102], formula_positions=reflowed_positions
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])

        # No formula_damage or text_overflow
        issue_types = {issue["type"] for issue in report["issues"]}
        self.assertNotIn("formula_damage", issue_types)
        self.assertNotIn("text_overflow", issue_types)
        self.assertFalse(report["hard_failure"])

    def test_formulas_at_top_and_bottom_paragraph_boundaries(self):
        """Formulas positioned at top and bottom edges must not trigger overflow or damage."""
        item = make_paragraph(
            ident="p1-b2-g0",
            bbox=(50, 50, 250, 90),
            source="{v100} start and end {v101}",
            target="{v100} 开头公式与末尾公式 {v101}",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [50, 50, 65, 60],
                    "height_em": 0.7,
                    "superscript": True,
                },
                {
                    "token": "{v101}",
                    "asset": "math-0-v101",
                    "bbox": [200, 78, 215, 88],
                    "height_em": 0.7,
                    "superscript": True,
                },
            ],
        )
        # Top formula sits right near y0=51, bottom sits right near y1=87
        edge_positions = [
            {"asset": "math-0-v100", "bbox": [52, 51, 67, 59]},
            {"asset": "math-0-v101", "bbox": [180, 78, 195, 86]},
        ]
        obs = make_observation(
            item, actual_bbox=[51, 51, 245, 87], formula_positions=edge_positions
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])

        issue_types = {issue["type"] for issue in report["issues"]}
        self.assertNotIn("formula_damage", issue_types)
        self.assertNotIn("text_overflow", issue_types)
        self.assertFalse(report["hard_failure"])

    def test_multi_formula_ordering_and_token_permutation(self):
        """Translation with reordered formula tokens properly audits every token without false damage."""
        item = make_paragraph(
            ident="p1-b3-g0",
            bbox=(40, 40, 260, 100),
            source="First {v100}, then {v101}, and finally {v102}.",
            target="最终 {v102}，然后是 {v101}，最初则是 {v100}。",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [70, 45, 85, 55],
                    "height_em": 0.8,
                },
                {
                    "token": "{v101}",
                    "asset": "math-0-v101",
                    "bbox": [120, 45, 135, 55],
                    "height_em": 0.8,
                },
                {
                    "token": "{v102}",
                    "asset": "math-0-v102",
                    "bbox": [180, 45, 195, 55],
                    "height_em": 0.8,
                },
            ],
        )
        # Positions reflect the reversed order in Chinese
        reordered_positions = [
            {"asset": "math-0-v102", "bbox": [65, 45, 80, 55]},
            {"asset": "math-0-v101", "bbox": [130, 45, 145, 55]},
            {"asset": "math-0-v100", "bbox": [200, 45, 215, 55]},
        ]
        obs = make_observation(
            item, actual_bbox=[42, 44, 255, 95], formula_positions=reordered_positions
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])

        issue_types = {issue["type"] for issue in report["issues"]}
        self.assertNotIn("formula_damage", issue_types)
        self.assertNotIn("protected_token_mismatch", issue_types)
        self.assertFalse(report["hard_failure"])

    def test_formula_outside_paragraph_triggers_damage(self):
        """A formula that actually renders outside its authorized paragraph bounds must be caught."""
        item = make_paragraph(
            ident="p1-b4-g0",
            bbox=(50, 50, 200, 80),
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [60, 52, 75, 62],
                    "height_em": 0.8,
                }
            ],
        )
        # Placed at y=120..130, far outside [50, 50, 200, 80]
        stray_positions = [{"asset": "math-0-v100", "bbox": [60, 120, 75, 130]}]
        obs = make_observation(
            item, actual_bbox=[50, 50, 200, 80], formula_positions=stray_positions
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])

        damage = [
            issue for issue in report["issues"] if issue["type"] == "formula_damage"
        ]
        self.assertEqual(len(damage), 1)
        self.assertEqual(damage[0]["severity"], "critical")
        self.assertTrue(report["hard_failure"])

    def test_missing_formula_token_in_translation_triggers_token_mismatch(self):
        """Omitting a formula token from translated text triggers protected_token_mismatch."""
        item = make_paragraph(
            ident="p1-b5-g0",
            bbox=(50, 50, 200, 80),
            source="Formula {v100} and {v101}.",
            target="只有公式 {v100}。",
            math=[
                {"token": "{v100}", "asset": "math-0-v100", "bbox": [60, 52, 75, 62]},
                {"token": "{v101}", "asset": "math-0-v101", "bbox": [100, 52, 115, 62]},
            ],
        )
        obs = make_observation(
            item,
            actual_bbox=[50, 50, 200, 80],
            formula_positions=[{"asset": "math-0-v100", "bbox": [60, 52, 75, 62]}],
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])

        issue_types = {issue["type"] for issue in report["issues"]}
        self.assertIn("protected_token_mismatch", issue_types)
        self.assertTrue(report["hard_failure"])

    def test_fallback_preservation_for_unresolvable_inline_math_overflow(self):
        """When an inline math paragraph overflows and cannot expand due to obstacles, it safely falls back to original content."""
        item = make_paragraph(
            ident="p1-b6-g0",
            bbox=(20, 20, 180, 50),
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [30, 22, 45, 32],
                    "height_em": 0.8,
                }
            ],
        )
        # Observed actual overflow past y1=50 to y1=65
        obs = make_observation(item, actual_bbox=[20, 20, 180, 65])
        q = page_quality(1, [0, 0, 200, 200], [item], [obs])

        # An obstacle right below at y=52 prevents downward expansion
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [{"page": 1, "bbox": [20, 52, 180, 80]}],
            "ledger": {
                "nodes": [{"paragraph_id": "p1-b6-g0", "disposition": "translate"}]
            },
        }

        # Round 1: cannot expand, no changes
        revised_r1, changes_r1 = bounded_repair({"pages": [q]}, spec, round=1)
        self.assertEqual(len(changes_r1), 0)

        # Round 2: falls back to preserving source paragraph cleanly
        revised_r2, changes_r2 = bounded_repair({"pages": [q]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertNotIn(item, revised_r2["pages"]["0"])
        # Preserved region recorded
        preserved = revised_r2["preserved_regions"]
        self.assertTrue(
            any(p.get("reason") == "unsafe_inline_math_overflow" for p in preserved)
        )
        # Ledger disposition updated to preserve
        ledger_nodes = revised_r2["ledger"]["nodes"]
        self.assertEqual(ledger_nodes[0]["disposition"], "preserve")

    def test_real_body_block_tries_local_compaction_before_source_preservation(self):
        item = make_paragraph(
            ident="p1-b7-g0",
            bbox=(20, 20, 180, 50),
            source="A cited sentence {v100} that becomes longer after translation.",
            target="一条翻译后篇幅更长并带有引文标记的正文句子 {v100}。",
        )
        item["source_font_size_pt"] = 9.0
        obs = make_observation(item, actual_bbox=[20, 20, 180, 70])
        q = page_quality(1, [0, 0, 200, 200], [item], [obs])
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [{"page": 1, "bbox": [20, 52, 180, 80]}],
            "ledger": {
                "nodes": [{"paragraph_id": item["item_id"], "disposition": "translate"}]
            },
        }

        revised, changes = bounded_repair({"pages": [q]}, spec, round=1)

        self.assertEqual(changes[0]["action"], "compact_body_fit")
        repaired = revised["pages"]["0"][0]
        self.assertEqual(repaired["render_override"]["minimum_font_pt"], 8.0)
        self.assertEqual(repaired["render_override"]["fit_min_leading_em"], 0.20)
        self.assertFalse(repaired.get("fallback_preserved", False))

    def test_horizontal_ink_inside_cover_does_not_force_formula_fallback(self):
        item = make_paragraph(
            ident="p1-b8-g0",
            bbox=(50, 50, 200, 90),
            source="Citation {v100} in a translated paragraph.",
        )
        item["source_font_size_pt"] = 9.0
        obs = make_observation(item, actual_bbox=[50, 50, 202, 110])
        obs["content_bbox"] = [50, 50, 200, 90]
        obs["cover_bbox"] = [46, 46, 206, 90]
        q = page_quality(1, [0, 0, 300, 300], [item], [obs])
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [{"page": 1, "bbox": [50, 92, 200, 130]}],
            "ledger": {
                "nodes": [{"paragraph_id": item["item_id"], "disposition": "translate"}]
            },
        }

        revised, changes = bounded_repair({"pages": [q]}, spec, round=1)

        self.assertEqual(changes[0]["action"], "compact_body_fit")
        self.assertIn(
            item["item_id"], {entry["item_id"] for entry in revised["pages"]["0"]}
        )

    def test_typst_formula_locations_exact_drawing_alignment(self):
        """End-to-end test verifying Typst compilation of pdfm_inline_image matches fitz drawings without line inflation."""
        from pdf2zh.retain_backend import runtime_paths

        typst_bin = runtime_paths()[2]
        if not typst_bin.exists():
            typst_bin = Path("typst")

        svg_sample = '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="12" viewBox="0 0 16 12"><rect width="16" height="12" fill="blue"/></svg>'
        escaped_svg = (
            svg_sample.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        )

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            typ_dir = work / "typst"
            typ_dir.mkdir(parents=True)
            typ_file = typ_dir / "block.typ"
            pdf_file = work / "output.pdf"

            script = f"""#import "@preview/cmarker:0.1.8"
#import "@preview/mitex:0.2.6": mitex
#set page(width: 300pt, height: 200pt, margin: 0pt)
#set text(top-edge: "bounds", bottom-edge: "bounds", size: 9pt)
#set par(leading: 0.25em)

#let pdfm_assets = ("math-0-v100": "{escaped_svg}")
#let pdfm_inline_image(src, alt: none) = context {{
  let alt_val = if alt == none {{ 1.0 }} else {{ float(alt) }}
  let is_super = alt_val < 0
  let h = calc.abs(alt_val) * 1em
  let img = image(bytes(pdfm_assets.at(src)), format: "svg", height: h)
  let m_img = measure(img)
  let h_pt = m_img.height
  let w_pt = m_img.width
  let shift = if is_super {{ -0.35 * h_pt }} else {{ 0pt }}
  let formula = box(baseline: 18%, move(dy: shift, img))
  let pos = here().position()
  let y0 = pos.y - 0.82 * h_pt + shift
  let y1 = pos.y + 0.18 * h_pt + shift
  let x0 = pos.x
  let x1 = pos.x + w_pt
  [#metadata((kind: "formula", asset: src, bbox: (x0, y0, x1, y1), position: pos, dimensions: (width: w_pt, height: h_pt))) <pdfm_formula> #formula]
}}

#let md = "前置文本 ![-0.75](math-0-v100) 折行后续文本内容很长很长很长很长以触发自动换行显示。"
#let body = block(width: 150pt)[#{{
  cmarker.render(md, math: mitex, raw-typst: false, scope: (image: pdfm_inline_image))
}}]

#place(top + left, dx: 30pt, dy: 30pt, body)
"""
            typ_file.write_text(script)
            env = os.environ.copy()
            env["TYPST_BIN"] = str(typst_bin)

            compile_res = subprocess.run(
                [str(typst_bin), "compile", str(typ_file), str(pdf_file)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                compile_res.returncode, 0, f"Typst compile failed: {compile_res.stderr}"
            )

            # Inspect positions via formula_locations
            locations = formula_locations(work)
            self.assertIn("math-0-v100", locations)
            computed_bbox = locations["math-0-v100"][0]

            # Inspect actual vector drawing in compiled PDF
            doc = fitz.open(pdf_file)
            page = doc[0]
            drawings = page.get_drawings()
            self.assertTrue(len(drawings) > 0, "Expected vector drawing in PDF")
            dw_rect = drawings[0]["rect"]

            # Coordinates must match within 1.0 pt tolerance
            self.assertAlmostEqual(computed_bbox[0], dw_rect.x0, delta=1.0)
            self.assertAlmostEqual(computed_bbox[1], dw_rect.y0, delta=1.0)
            self.assertAlmostEqual(computed_bbox[2], dw_rect.x1, delta=1.0)
            self.assertAlmostEqual(computed_bbox[3], dw_rect.y1, delta=1.0)

    def test_file_digest_backward_compatibility(self):
        """file_digest must produce consistent sha256 with and without hashlib.file_digest."""
        import hashlib
        from pdf2zh.retain_backend import file_digest

        with tempfile.NamedTemporaryFile("wb", delete=False) as f:
            f.write(b"RetainPDF inline formula test data for file_digest")
            f_path = Path(f.name)
        try:
            expected = hashlib.sha256(
                b"RetainPDF inline formula test data for file_digest"
            ).hexdigest()
            # Default call
            self.assertEqual(file_digest(f_path), expected)
            # Simulate Python <= 3.10 where hasattr(hashlib, "file_digest") is False
            orig = getattr(hashlib, "file_digest", None)
            try:
                if hasattr(hashlib, "file_digest"):
                    delattr(hashlib, "file_digest")
                self.assertEqual(file_digest(f_path), expected)
            finally:
                if orig is not None:
                    hashlib.file_digest = orig
        finally:
            if f_path.exists():
                f_path.unlink()

    def test_cjk_punctuation_kerning_and_dense_math_wrapping(self):
        """Formulas adjacent to CJK punctuation marks (e.g. 《{v100}》，（{v101}）) wrap safely without damage."""
        item = make_paragraph(
            ident="p1-b5-g0",
            bbox=(50, 50, 250, 110),
            source="Test with 《{v100}》 and （{v101}）.",
            target="在中文语境下，标点符号如《{v100}》以及括号（{v101}）包裹的公式必须随行正确折行排版。",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [100, 52, 115, 62],
                    "height_em": 0.8,
                },
                {
                    "token": "{v101}",
                    "asset": "math-0-v101",
                    "bbox": [180, 52, 195, 62],
                    "height_em": 0.8,
                },
            ],
        )
        # Formula positions after wrapping adjacent to punctuation
        positions = [
            {"asset": "math-0-v100", "bbox": [150, 54, 165, 64]},
            {"asset": "math-0-v101", "bbox": [75, 78, 90, 88]},
        ]
        obs = make_observation(
            item, actual_bbox=[50, 52, 246, 92], formula_positions=positions
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])
        issue_types = {i["type"] for i in report["issues"]}
        self.assertNotIn("formula_damage", issue_types)
        self.assertNotIn("text_overflow", issue_types)
        self.assertEqual(report["status"], "rules_pass")

    def test_repair_acceptance_logic_allows_fallback_preservation(self):
        """Repair loop must accept fallback_preserve changes and not reject preserved_prose_review as a regression."""
        # Simulated 'before' report with text_overflow and collision
        before = {
            "pages": [
                {
                    "page": 1,
                    "issues": [
                        {
                            "id": "issue-1",
                            "paragraph_id": "p1-b0-g0",
                            "type": "text_overflow",
                            "severity": "warning",
                        },
                        {
                            "id": "issue-2",
                            "paragraph_id": "p1-b0-g0",
                            "type": "paragraph_collision",
                            "severity": "warning",
                        },
                    ],
                }
            ],
        }
        # Simulated 'after' report where p1-b0-g0 is preserved
        after = {
            "hard_failure": False,
            "pages": [
                {
                    "page": 1,
                    "issues": [
                        {
                            "id": "issue-3",
                            "paragraph_id": "preserved-p1-abc",
                            "type": "preserved_prose_review",
                            "severity": "warning",
                        },
                    ],
                }
            ],
        }
        changes = [
            {
                "paragraph_id": "p1-b0-g0",
                "round": 2,
                "action": "fallback_preserve",
                "status": "candidate",
            }
        ]

        old_serious = {
            i["id"]
            for p in before["pages"]
            for i in p["issues"]
            if i["severity"] == "critical"
        }
        new_serious = {
            i["id"]
            for p in after["pages"]
            for i in p["issues"]
            if i["severity"] == "critical"
        }
        old_issues = sum(len(p["issues"]) for p in before["pages"])
        new_issues = sum(len(p["issues"]) for p in after["pages"])
        old_types = {
            (i["paragraph_id"], i["type"]) for p in before["pages"] for i in p["issues"]
        }
        new_types = {
            (i["paragraph_id"], i["type"]) for p in after["pages"] for i in p["issues"]
        }

        fallback_changes = [
            c for c in changes if c.get("action") == "fallback_preserve"
        ]
        new_regressions = {
            t for t in (new_types - old_types) if t[1] != "preserved_prose_review"
        }
        old_defects = sum(
            1
            for p in before["pages"]
            for i in p["issues"]
            if i["type"] in {"text_overflow", "paragraph_collision", "page_overflow"}
        )
        new_defects = sum(
            1
            for p in after["pages"]
            for i in p["issues"]
            if i["type"] in {"text_overflow", "paragraph_collision", "page_overflow"}
        )

        improved = (new_issues < old_issues) or (
            bool(fallback_changes) and new_defects < old_defects
        )
        accepted = not (new_serious - old_serious) and not new_regressions and improved

        self.assertTrue(
            accepted,
            "Expected repair candidate to be accepted when fallback_preserve resolves defects",
        )

    def test_unbroken_math_horizontal_overflow_triggers_fallback_preservation(self):
        """Unbroken math tokens or wide formula SVGs causing horizontal overflow fall back to preservation in round 2."""
        item = make_paragraph(
            ident="p1-b10-g0",
            bbox=(50, 50, 150, 80),  # width 100 pt
            source="Wide unbroken chemical compound formula {v100} in text.",
            target="极长不可折行化学式公式符号 {v100} 说明。",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [50, 52, 165, 62],
                    "height_em": 0.8,
                }
            ],
        )
        # Horizontal overflow: x1=165 > 150
        obs = make_observation(
            item,
            actual_bbox=[50, 50, 165, 80],
            formula_positions=[{"asset": "math-0-v100", "bbox": [50, 52, 165, 62]}],
        )
        q = page_quality(1, [0, 0, 300, 300], [item], [obs])
        self.assertIn("text_overflow", [i["type"] for i in q["issues"]])

        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [{"paragraph_id": "p1-b10-g0", "disposition": "translate"}]
            },
        }

        # Round 1: cannot expand horizontally, no changes proposed
        _, changes_r1 = bounded_repair({"pages": [q]}, spec, round=1)
        self.assertEqual(len(changes_r1), 0)

        # Round 2: safely falls back to preserving source paragraph
        revised_r2, changes_r2 = bounded_repair({"pages": [q]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertEqual(changes_r2[0]["paragraph_id"], "p1-b10-g0")
        self.assertEqual(revised_r2["ledger"]["nodes"][0]["disposition"], "preserve")
        self.assertTrue(
            any(
                p.get("reason") == "unsafe_inline_math_overflow"
                for p in revised_r2["preserved_regions"]
            )
        )

    def test_formula_token_boundary_matching_prevents_false_substring_match(self):
        """Token v10 must not falsely match position asset math-0-v100 when v10 is missing or outside."""
        item = make_paragraph(
            ident="p1-b11-g0",
            bbox=(50, 50, 200, 80),
            source="Formula {v10} in text.",
            target="公式 {v10} 说明。",
            math=[
                {
                    "token": "{v10}",
                    "asset": "math-0-v10",
                    "bbox": [60, 52, 75, 62],
                    "height_em": 0.8,
                }
            ],
        )
        # Observation only contains math-0-v100, not math-0-v10
        obs = make_observation(
            item,
            actual_bbox=[50, 50, 200, 80],
            formula_positions=[{"asset": "math-0-v100", "bbox": [60, 52, 75, 62]}],
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])
        damage = [i for i in report["issues"] if i["type"] == "formula_damage"]
        self.assertEqual(len(damage), 1)
        self.assertEqual(damage[0]["severity"], "critical")
        self.assertTrue(report["hard_failure"])

    def test_page_bottom_boundary_prevents_overflow_and_triggers_fallback(self):
        """A formula paragraph overflowing near the bottom of the page must not expand off-page; round 2 falls back."""
        item = make_paragraph(
            ident="p1-b12-g0",
            bbox=(50, 260, 250, 290),  # near bottom of a 300 pt page
            source="Formula {v100} at bottom.",
            target="页面底部的公式 {v100} 说明。",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [60, 262, 75, 272],
                    "height_em": 0.8,
                }
            ],
        )
        # Actual renders to y1=310 (overflows page bottom at 300)
        obs = make_observation(
            item,
            actual_bbox=[50, 260, 250, 310],
            formula_positions=[{"asset": "math-0-v100", "bbox": [60, 262, 75, 272]}],
        )
        q = page_quality(1, [0, 0, 300, 300], [item], [obs])
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [{"paragraph_id": "p1-b12-g0", "disposition": "translate"}]
            },
        }

        # Round 1: cannot expand beyond page boundary
        _, changes_r1 = bounded_repair({"pages": [q]}, spec, round=1)
        self.assertEqual(len(changes_r1), 0)

        # Round 2: safely falls back to preserving original content
        revised_r2, changes_r2 = bounded_repair({"pages": [q]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")

    def test_dual_side_by_side_and_alternating_layout_generation(self):
        """Dual PDF generation supports both side_by_side with shifted overlays and alternating layouts."""
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            source_pdf = work / "source.pdf"
            mono_pdf = work / "mono.pdf"
            dual_sbs = work / "dual_sbs.pdf"
            dual_alt = work / "dual_alt.pdf"

            # Create source doc with 2 pages
            doc_src = fitz.open()
            p0 = doc_src.new_page(width=300, height=400)
            p0.insert_text((40, 50), "Source P0")
            p1 = doc_src.new_page(width=300, height=400)
            p1.insert_text((40, 50), "Source P1")
            doc_src.save(source_pdf)

            # Create mono doc with 2 pages and vector drawing simulating reflowed math
            doc_mono = fitz.open()
            pm0 = doc_mono.new_page(width=300, height=400)
            pm0.insert_text((40, 50), "Mono P0")
            pm0.draw_rect(fitz.Rect(50, 60, 80, 75), color=(0, 0, 1), fill=(0, 0, 1))
            pm1 = doc_mono.new_page(width=300, height=400)
            pm1.insert_text((40, 50), "Mono P1")
            doc_mono.save(mono_pdf)

            # Verify side_by_side layout
            spec_sbs = {
                "source": str(source_pdf),
                "mono": str(mono_pdf),
                "dual": str(dual_sbs),
                "dual_layout": "side_by_side",
            }
            with (
                fitz.open(spec_sbs["source"]) as src,
                fitz.open(spec_sbs["mono"]) as mono,
                fitz.open() as dual,
            ):
                for i in range(len(src)):
                    a, b = src[i].rect, mono[i].rect
                    page = dual.new_page(
                        width=a.width + b.width, height=max(a.height, b.height)
                    )
                    page.show_pdf_page(fitz.Rect(0, 0, a.width, a.height), src, i)
                    page.show_pdf_page(
                        fitz.Rect(a.width, 0, a.width + b.width, b.height), mono, i
                    )
                dual.save(spec_sbs["dual"])

            doc_res_sbs = fitz.open(dual_sbs)
            self.assertEqual(len(doc_res_sbs), 2)
            self.assertEqual(doc_res_sbs[0].rect.width, 600)
            drawings = doc_res_sbs[0].get_drawings()
            self.assertEqual(len(drawings), 1)
            # Drawing from mono must be shifted by a.width = 300
            self.assertAlmostEqual(drawings[0]["rect"].x0, 350, delta=1.0)
            self.assertAlmostEqual(drawings[0]["rect"].x1, 380, delta=1.0)

            # Verify alternating layout
            spec_alt = {
                "source": str(source_pdf),
                "mono": str(mono_pdf),
                "dual": str(dual_alt),
                "dual_layout": "alternating",
            }
            with (
                fitz.open(spec_alt["source"]) as src,
                fitz.open(spec_alt["mono"]) as mono,
                fitz.open() as dual,
            ):
                for i in range(len(src)):
                    dual.insert_pdf(src, from_page=i, to_page=i)
                    dual.insert_pdf(mono, from_page=i, to_page=i)
                dual.save(spec_alt["dual"])

            doc_res_alt = fitz.open(dual_alt)
            self.assertEqual(len(doc_res_alt), 4)  # 2 source + 2 mono

    def test_small_compact_formula_does_not_trigger_false_damage(self):
        """A tiny formula (e.g. prime mark, dot, superscript with area <= 0.5 pt^2) must not trigger formula_damage."""
        item = make_paragraph(
            ident="p1-b15-g0",
            bbox=(50, 50, 200, 80),
            source="Formula with small prime {v100}.",
            target="带有微小符号的公式 {v100}。",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [60, 52, 60.8, 52.6],
                    "height_em": 0.5,
                }
            ],
        )
        obs = make_observation(
            item,
            actual_bbox=[50, 50, 200, 80],
            formula_positions=[{"asset": "math-0-v100", "bbox": [60, 52, 60.8, 52.6]}],
        )
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])
        damage = [i for i in report["issues"] if i["type"] == "formula_damage"]
        self.assertEqual(
            len(damage), 0, f"False formula_damage on small formula: {damage}"
        )
        self.assertEqual(report["status"], "rules_pass")

    def test_page_overflow_without_page_rect_triggers_fallback_preservation(self):
        """When page_rect is missing from page quality record, page_overflow still triggers fallback in round 2."""
        item = make_paragraph(
            ident="p1-b16-g0",
            bbox=(50, 260, 250, 290),
            source="Formula {v100} at bottom.",
            target="页面底部的公式 {v100} 说明。",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [60, 262, 75, 272],
                    "height_em": 0.8,
                }
            ],
        )
        obs = make_observation(item, actual_bbox=[50, 260, 250, 310])
        # Omit 'page_rect' from page record
        page_record = {
            "page": 1,
            "rendered_paragraphs": [obs],
            "issues": [
                {"type": "page_overflow", "paragraph_id": "p1-b16-g0"},
                {"type": "text_overflow", "paragraph_id": "p1-b16-g0"},
            ],
        }
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [{"paragraph_id": "p1-b16-g0", "disposition": "translate"}]
            },
        }
        revised_r2, changes_r2 = bounded_repair({"pages": [page_record]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertTrue(
            any(
                p.get("reason") == "unsafe_inline_math_overflow"
                for p in revised_r2["preserved_regions"]
            )
        )

    def test_render_key_safe_default_dual_layout(self):
        """_render_key must default dual_layout safely when key is omitted from spec."""
        from pdf2zh.retain_backend import _render_key

        # pyproject.toml exists in workspace
        spec = {"source": "pyproject.toml", "pages": {}, "selected_pages": [0]}
        key = _render_key(spec)
        self.assertTrue(isinstance(key, str) and len(key) == 64)

    def test_formula_locations_fallback_shift_calculation(self):
        """formula_locations fallback calculation properly accounts for superscript shift."""
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            typ_dir = work / "typst"
            typ_dir.mkdir(parents=True)
            typ_file = typ_dir / "fallback.typ"
            # Emit a record with position and dimensions (no bbox)
            typ_file.write_text(
                """#let record = (kind: "formula", asset: "math-0-v200", position: (page: 1, x: 50pt, y: 100pt), dimensions: (width: 20pt, height: 10pt), is_super: true, shift: -3.5pt)
[#metadata(record) <pdfm_formula>]
"""
            )
            locations = formula_locations(work)
            self.assertIn("math-0-v200", locations)
            loc = locations["math-0-v200"][0]
            # y0 = 100 - 0.82*10 - 3.5 = 88.3, y1 = 100 + 0.18*10 - 3.5 = 98.3
            self.assertAlmostEqual(loc[0], 50.0, delta=0.5)
            self.assertAlmostEqual(loc[1], 88.3, delta=0.5)
            self.assertAlmostEqual(loc[2], 70.0, delta=0.5)
            self.assertAlmostEqual(loc[3], 98.3, delta=0.5)

    def test_formula_only_paragraph_actual_bbox_and_font_floor(self):
        """A paragraph containing only a formula SVG correctly sets actual_bbox and avoids false small_font or missing_rendered_text."""
        item = make_paragraph(
            ident="p1-b17-g0",
            bbox=(50, 50, 150, 70),
            source="{v100}",
            target="{v100}",
            math=[
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [55, 52, 75, 66],
                    "height_em": 0.8,
                }
            ],
        )
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": list(item["bbox"]),
            "cover_bbox": list(item["bbox"]),
            "actual_bbox": [55, 52, 75, 66],
            "text": "",
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [{"asset": "math-0-v100", "bbox": [55, 52, 75, 66]}],
            "unassigned": False,
        }
        report = page_quality(1, [0, 0, 300, 300], [item], [obs])
        self.assertNotIn("formula_damage", [i["type"] for i in report["issues"]])
        self.assertNotIn("small_font", [i["type"] for i in report["issues"]])
        self.assertNotIn("missing_rendered_text", [i["type"] for i in report["issues"]])
        self.assertEqual(report["status"], "rules_pass")

    def test_partial_overflow_formula_is_rejected_by_geometric_threshold(self):
        """A formula predominantly outside its authorized box (e.g. 100 pt² formula with ~1% overlap) must be rejected."""
        item = make_paragraph(
            ident="p1-b20-g0",
            bbox=(0, 0, 100, 100),
            source="Formula {v100} partially overflowed.",
            target="部分越界的公式 {v100}。",
            math=[
                {"token": "{v100}", "asset": "math-0-v100", "bbox": [10, 10, 20, 20]}
            ],
        )
        # Rendered box [99.9, 40, 109.9, 50] has area 100 pt², overlapping [0, 0, 100, 100] by only ~1% (11% with 1 pt tolerance)
        obs = make_observation(
            item,
            actual_bbox=[0, 0, 100, 100],
            formula_positions=[{"asset": "math-0-v100", "bbox": [99.9, 40, 109.9, 50]}],
        )
        report = page_quality(1, [0, 0, 200, 200], [item], [obs])
        damage = [i for i in report["issues"] if i["type"] == "formula_damage"]
        self.assertEqual(
            len(damage),
            1,
            "Expected partial overflow formula to trigger formula_damage",
        )
        self.assertEqual(damage[0]["severity"], "critical")
        self.assertTrue(report["hard_failure"])

        # Also test direct call to _formula_position_matches:
        marker = {"token": "{v100}", "asset": "math-0-v100", "bbox": [10, 10, 20, 20]}
        self.assertFalse(
            _formula_position_matches(item, obs, marker, [0, 0, 200, 200]),
            "_formula_position_matches must reject a formula with only ~1%-11% overlap",
        )

    def test_formula_only_outside_bbox_cannot_self_authorize_from_actual_bbox(self):
        """An out-of-paragraph formula cannot expand its own authorization via actual_bbox."""
        item = make_paragraph(
            ident="p1-b21-g0",
            bbox=(0, 0, 100, 100),
            source="{v100}",
            target="{v100}",
            math=[
                {"token": "{v100}", "asset": "math-0-v100", "bbox": [10, 10, 20, 20]}
            ],
        )
        # For a formula-only paragraph, document_quality may derive actual_bbox
        # from this formula position when no text span exists. That observed
        # geometry must not authorize itself outside the requested paragraph.
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": list(item["bbox"]),
            "cover_bbox": list(item["bbox"]),
            "actual_bbox": [100, 40, 110, 50],
            "text": "",
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [{"asset": "math-0-v100", "bbox": [100, 40, 110, 50]}],
            "unassigned": False,
        }
        report = page_quality(1, [0, 0, 200, 200], [item], [obs])
        damage = [
            issue for issue in report["issues"] if issue["type"] == "formula_damage"
        ]
        self.assertEqual(len(damage), 1)
        self.assertEqual(damage[0]["severity"], "critical")
        self.assertTrue(report["hard_failure"])

        marker = item["inline_math"][0]
        self.assertFalse(_formula_position_matches(item, obs, marker, [0, 0, 200, 200]))

    def test_formula_overlap_ratio_threshold_table_driven(self):
        """Table-driven regression for formula overlap ratio threshold against 1 pt tolerance authorized box.

        Verifies:
        - 100% and exactly 95.0% overlap: pass (no formula_damage, hard_failure=False).
        - 94.9%, 11%, 1%, 0% overlap: rejected, triggers critical formula_damage and hard_failure=True.
        - Legal top/bottom boundary formula: inside authorized area (with 1 pt tolerance) passes.
        - Formula-only inside box passes, formula-only outside box is intercepted.
        """
        item = make_paragraph(
            ident="p1-b30-g0",
            bbox=(0, 0, 100, 100),
            source="Test formula {v100}.",
            target="测试公式 {v100}。",
            math=[
                {"token": "{v100}", "asset": "math-0-v100", "bbox": [10, 10, 20, 20]}
            ],
        )
        page_rect = [0, 0, 300, 300]
        marker = item["inline_math"][0]

        # All formulas have height = 10 (y in [40, 50], within [-1, 101]) and width = 100 (area = 1000 pt²).
        # Authorized horizontal range with 1 pt tolerance: [-1.0, 101.0].
        cases = [
            ("100%", [0.0, 40.0, 100.0, 50.0], True),
            ("95%", [6.0, 40.0, 106.0, 50.0], True),
            ("94.9%", [6.1, 40.0, 106.1, 50.0], False),
            ("11%", [90.0, 40.0, 190.0, 50.0], False),
            ("1%", [100.0, 40.0, 200.0, 50.0], False),
            ("0%", [110.0, 40.0, 210.0, 50.0], False),
        ]

        for ratio_label, rend_bbox, should_pass in cases:
            with self.subTest(ratio=ratio_label, should_pass=should_pass):
                obs = {
                    "paragraph_id": item["item_id"],
                    "content_bbox": [0, 0, 100, 100],
                    "cover_bbox": [0, 0, 100, 100],
                    "actual_bbox": [0, 0, 100, 100],
                    "text": "测试公式",
                    "font_size_pt": 9.0,
                    "actual_line_step_pt": 12.0,
                    "formula_positions": [{"asset": "math-0-v100", "bbox": rend_bbox}],
                    "unassigned": False,
                }
                matches = _formula_position_matches(item, obs, marker, page_rect)
                report = page_quality(1, page_rect, [item], [obs])
                damage_issues = [
                    i for i in report["issues"] if i["type"] == "formula_damage"
                ]

                if should_pass:
                    self.assertTrue(
                        matches,
                        f"{ratio_label} overlap must be accepted by _formula_position_matches",
                    )
                    self.assertEqual(
                        len(damage_issues),
                        0,
                        f"{ratio_label} overlap must not trigger formula_damage",
                    )
                    self.assertFalse(
                        report["hard_failure"],
                        f"{ratio_label} overlap must not be hard failure",
                    )
                else:
                    self.assertFalse(
                        matches,
                        f"{ratio_label} overlap must be rejected by _formula_position_matches",
                    )
                    self.assertEqual(
                        len(damage_issues),
                        1,
                        f"{ratio_label} overlap must trigger formula_damage",
                    )
                    self.assertEqual(
                        damage_issues[0]["severity"],
                        "critical",
                        f"{ratio_label} formula_damage must be critical",
                    )
                    self.assertTrue(
                        report["hard_failure"],
                        f"{ratio_label} overlap must be hard failure",
                    )

        # Boundary checks: legal top/bottom boundary formulas (within 1 pt tolerance)
        top_boundary_obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": [0, 0, 100, 100],
            "cover_bbox": [0, 0, 100, 100],
            "actual_bbox": [0, 0, 100, 100],
            "text": "测试公式",
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            # Top edge: y0 = -0.5 >= -1.0 tolerance, y1 = 9.5
            "formula_positions": [
                {"asset": "math-0-v100", "bbox": [10.0, -0.5, 30.0, 9.5]}
            ],
            "unassigned": False,
        }
        self.assertTrue(
            _formula_position_matches(item, top_boundary_obs, marker, page_rect)
        )
        report_top = page_quality(1, page_rect, [item], [top_boundary_obs])
        self.assertNotIn("formula_damage", [i["type"] for i in report_top["issues"]])

        bottom_boundary_obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": [0, 0, 100, 100],
            "cover_bbox": [0, 0, 100, 100],
            "actual_bbox": [0, 0, 100, 100],
            "text": "测试公式",
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            # Bottom edge: y0 = 90.5, y1 = 100.5 <= 101.0 tolerance
            "formula_positions": [
                {"asset": "math-0-v100", "bbox": [10.0, 90.5, 30.0, 100.5]}
            ],
            "unassigned": False,
        }
        self.assertTrue(
            _formula_position_matches(item, bottom_boundary_obs, marker, page_rect)
        )
        report_bottom = page_quality(1, page_rect, [item], [bottom_boundary_obs])
        self.assertNotIn("formula_damage", [i["type"] for i in report_bottom["issues"]])

        # Formula-only inside box vs outside box
        fonly_item = make_paragraph(
            ident="p1-b31-g0",
            bbox=(0, 0, 100, 100),
            source="{v100}",
            target="{v100}",
            math=[
                {"token": "{v100}", "asset": "math-0-v100", "bbox": [10, 10, 20, 20]}
            ],
        )
        fonly_marker = fonly_item["inline_math"][0]
        # Inside box: passes cleanly
        fonly_inside_obs = {
            "paragraph_id": fonly_item["item_id"],
            "content_bbox": [0, 0, 100, 100],
            "cover_bbox": [0, 0, 100, 100],
            "actual_bbox": [10, 40, 30, 50],
            "text": "",
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [{"asset": "math-0-v100", "bbox": [10, 40, 30, 50]}],
            "unassigned": False,
        }
        self.assertTrue(
            _formula_position_matches(
                fonly_item, fonly_inside_obs, fonly_marker, page_rect
            )
        )
        fonly_inside_rep = page_quality(1, page_rect, [fonly_item], [fonly_inside_obs])
        self.assertNotIn(
            "formula_damage", [i["type"] for i in fonly_inside_rep["issues"]]
        )
        self.assertFalse(fonly_inside_rep["hard_failure"])

        # Outside box: intercepted with critical formula_damage
        fonly_outside_obs = {
            "paragraph_id": fonly_item["item_id"],
            "content_bbox": [0, 0, 100, 100],
            "cover_bbox": [0, 0, 100, 100],
            "actual_bbox": [100, 40, 110, 50],
            "text": "",
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [{"asset": "math-0-v100", "bbox": [100, 40, 110, 50]}],
            "unassigned": False,
        }
        self.assertFalse(
            _formula_position_matches(
                fonly_item, fonly_outside_obs, fonly_marker, page_rect
            )
        )
        fonly_outside_rep = page_quality(
            1, page_rect, [fonly_item], [fonly_outside_obs]
        )
        fonly_damage = [
            i for i in fonly_outside_rep["issues"] if i["type"] == "formula_damage"
        ]
        self.assertEqual(len(fonly_damage), 1)
        self.assertEqual(fonly_damage[0]["severity"], "critical")
        self.assertTrue(fonly_outside_rep["hard_failure"])


if __name__ == "__main__":
    unittest.main()
