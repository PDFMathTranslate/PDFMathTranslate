import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import fitz
from pdf2zh.retain_audit import (
    build_ledger,
    document_quality,
    page_quality,
    link_continuations,
    bounded_repair,
    choose_visual_pages,
    _invisible_control_span,
)
from pdf2zh.retain_backend import extract_local_items


def paragraph(ident="p1-b0-g0", bbox=(20, 20, 180, 65), target="细胞没有死亡。"):
    return {
        "item_id": ident,
        "page_idx": 0,
        "source_text": "The cells did not die.",
        "translated_text": target,
        "bbox": list(bbox),
        "layout_role": "paragraph",
        "inline_math": [],
        "quality": {},
    }


def observation(item, bbox=None):
    return {
        "paragraph_id": item["item_id"],
        "content_bbox": item["bbox"],
        "cover_bbox": item["bbox"],
        "actual_bbox": list(bbox or item["bbox"]),
        "text": item["translated_text"],
        "font_size_pt": 10,
        "formula_positions": [],
    }


class AuditTests(unittest.TestCase):
    def test_invisible_control_mapping_is_ignored_but_visible_control_is_not(self):
        from PIL import Image, ImageDraw

        alpha = Image.new("L", (40, 40), 0)
        span = {"text": "\x01", "bbox": [5, 5, 10, 10]}
        self.assertTrue(_invisible_control_span(span, alpha, alpha.size))
        ImageDraw.Draw(alpha).rectangle((10, 10, 14, 14), fill=255)
        self.assertFalse(_invisible_control_span(span, alpha, alpha.size))

    def test_every_source_line_has_exactly_one_destination_including_literals(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((30, 60), "Cells were not injured.")
            page.insert_text((30, 100), "123")
            page.insert_text((30, 150), "E = mc2")
            count = sum(
                len(b.get("lines", [])) for b in page.get_text("dict")["blocks"]
            )
            with patch(
                "pdf2zh.retain_backend._regions",
                return_value=[("isolate_formula", fitz.Rect(20, 130, 150, 160))],
            ):
                items, skipped = extract_local_items(doc, [0])
        ledger = build_ledger("source", [0], items, skipped)
        self.assertEqual(len(ledger["nodes"]), count)
        self.assertEqual(len({n["node_id"] for n in ledger["nodes"]}), count)
        self.assertEqual(
            sum(n["disposition"] == "preserve" for n in ledger["nodes"]), 2
        )

    def test_underlying_original_cannot_mask_a_missing_translation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            source = p / "source.pdf"
            layer = p / "layer.pdf"
            with fitz.open() as d:
                d.new_page().insert_text((20, 40), "The cells did not die.")
                d.save(source)
            with fitz.open() as d:
                d.new_page()
                d.save(layer)
            item = paragraph()
            spec = {
                "source": str(source),
                "pages": {"0": [item]},
                "ledger": {},
                "source_sha256": "frozen",
            }
            block = observation(item)
            q = document_quality(spec, {0: (str(layer), 0)}, {0: [block]})
            self.assertTrue(q["hard_failure"])
            self.assertEqual(q["layer"], "translation_only")
            self.assertIn(
                "missing_rendered_text", {i["type"] for i in q["pages"][0]["issues"]}
            )

    def test_formula_corruption_blocks_export(self):
        i = paragraph()
        i["source_text"] = "The factor {v100} remains."
        q = page_quality(1, [0, 0, 200, 200], [i], [observation(i)])
        self.assertTrue(q["hard_failure"])

    def test_masking_standalone_formula_without_replacement_is_hard_failure(self):
        i = paragraph()
        o = observation(i)
        q = page_quality(
            1,
            [0, 0, 200, 200],
            [i],
            [o],
            [{"reason": "isolate_formula", "bbox": [170, 30, 178, 45]}],
        )
        damage = next(p for p in q["issues"] if p["type"] == "formula_damage")
        self.assertEqual(damage["severity"], "critical")
        self.assertTrue(q["hard_failure"])

    def test_matching_reemitted_inline_formula_is_not_reported_as_damage(self):
        i = paragraph()
        i["source_text"] = "The factor {v100} remains."
        i["translated_text"] = "因子{v100}保留。"
        i["inline_math"] = [
            {"token": "{v100}", "asset": "math-v100", "bbox": [30, 30, 34, 36]}
        ]
        o = observation(i)
        o["formula_positions"] = [{"asset": "math-v100", "bbox": [30, 30, 34, 36]}]
        q = page_quality(
            1,
            [0, 0, 200, 200],
            [i],
            [o],
            [{"reason": "isolate_formula", "bbox": [30, 30, 35, 37]}],
        )
        self.assertNotIn("formula_damage", {p["type"] for p in q["issues"]})

    def test_same_formula_asset_outside_page_cannot_clear_formula_damage(self):
        i = paragraph()
        i["source_text"] = "The factor {v100} remains."
        i["translated_text"] = "因子{v100}保留。"
        i["inline_math"] = [
            {"token": "{v100}", "asset": "math-v100", "bbox": [30, 30, 34, 36]}
        ]
        o = observation(i)
        o["formula_positions"] = [{"asset": "math-v100", "bbox": [500, 700, 510, 710]}]
        q = page_quality(
            1,
            [0, 0, 200, 200],
            [i],
            [o],
            [{"reason": "isolate_formula", "bbox": [30, 30, 35, 37]}],
        )
        self.assertIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertTrue(q["hard_failure"])

    def test_same_formula_asset_in_another_paragraph_cannot_clear_damage(self):
        i = paragraph(bbox=(20, 20, 80, 65))
        i["source_text"] = "The factor {v100} remains."
        i["translated_text"] = "因子{v100}保留。"
        i["inline_math"] = [
            {"token": "{v100}", "asset": "math-v100", "bbox": [30, 30, 34, 36]}
        ]
        o = observation(i)
        o["formula_positions"] = [{"asset": "math-v100", "bbox": [120, 120, 124, 126]}]
        q = page_quality(
            1,
            [0, 0, 200, 200],
            [i],
            [o],
            [{"reason": "isolate_formula", "bbox": [30, 30, 35, 37]}],
        )
        self.assertIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertTrue(q["hard_failure"])

    def test_reflowed_inline_formula_inside_paragraph_does_not_need_source_coordinates(
        self,
    ):
        i = paragraph(bbox=(20, 20, 80, 65))
        i["source_text"] = "The factor {v100} remains."
        i["translated_text"] = "因子{v100}保留。"
        i["inline_math"] = [
            {"token": "{v100}", "asset": "math-v100", "bbox": [30, 30, 34, 36]}
        ]
        o = observation(i)
        o["formula_positions"] = [{"asset": "math-v100", "bbox": [70, 30, 74, 36]}]
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        self.assertNotIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertFalse(q["hard_failure"])

    def test_inline_formula_outside_authorized_paragraph_still_blocks_export(self):
        i = paragraph(bbox=(20, 20, 80, 65))
        i["source_text"] = "The factor {v100} remains."
        i["translated_text"] = "因子{v100}保留。"
        i["inline_math"] = [
            {"token": "{v100}", "asset": "math-v100", "bbox": [30, 30, 34, 36]}
        ]
        o = observation(i)
        o["formula_positions"] = [{"asset": "math-v100", "bbox": [110, 30, 114, 36]}]
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        self.assertIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertTrue(q["hard_failure"])

    def test_formula_declared_at_its_wrapped_line_start_is_inside_the_paragraph(self):
        # The renderer probes Typst inside the image box, so a formula that
        # ends up first on a wrapped line declares its true drawn box - the
        # left edge of the next line - and the strict rule accepts it.
        i = paragraph(bbox=(20, 70, 180, 110))
        i["source_text"] = "To illustrate why {v100} grows."
        i["translated_text"] = "为了说明{v100}为何会变大。"
        i["inline_math"] = [
            {
                "token": "{v100}",
                "asset": "math-2-v100",
                "bbox": [30, 70, 34, 76],
                "superscript": True,
            }
        ]
        o = observation(i)
        o["font_size_pt"] = 8.8
        o["formula_positions"] = [{"asset": "math-2-v100", "bbox": [21, 73, 25, 79]}]
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        self.assertNotIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertFalse(q["hard_failure"])

    def test_declared_formula_box_above_the_paragraph_top_still_blocks_export(self):
        # A stale or mis-measured declaration must not be forgiven: the audit
        # stays strict on every edge now that the renderer declares exact ink.
        i = paragraph(bbox=(20, 70, 180, 110))
        i["source_text"] = "To illustrate why {v100} grows."
        i["translated_text"] = "为了说明{v100}为何会变大。"
        i["inline_math"] = [
            {
                "token": "{v100}",
                "asset": "math-2-v100",
                "bbox": [30, 70, 34, 76],
                "superscript": True,
            }
        ]
        o = observation(i)
        o["font_size_pt"] = 8.8
        o["formula_positions"] = [{"asset": "math-2-v100", "bbox": [30, 63.5, 34, 69]}]
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        self.assertIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertTrue(q["hard_failure"])

    def test_declared_formula_box_far_above_the_paragraph_still_blocks_export(self):
        i = paragraph(bbox=(20, 70, 180, 110))
        i["source_text"] = "To illustrate why {v100} grows."
        i["translated_text"] = "为了说明{v100}为何会变大。"
        i["inline_math"] = [
            {"token": "{v100}", "asset": "math-2-v100", "bbox": [30, 70, 34, 76]}
        ]
        o = observation(i)
        o["font_size_pt"] = 8.8
        o["formula_positions"] = [{"asset": "math-2-v100", "bbox": [30, 40, 34, 46]}]
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        self.assertIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertTrue(q["hard_failure"])

    def test_standalone_formula_reemission_must_remain_in_source_slot(self):
        i = paragraph(bbox=(20, 20, 100, 65))
        i["source_text"] = "Equation {v100}."
        i["translated_text"] = "公式{v100}。"
        i["inline_math"] = [
            {"token": "{v100}", "asset": "math-v100", "bbox": [30, 30, 34, 36]}
        ]
        o = observation(i)
        o["formula_positions"] = [{"asset": "math-v100", "bbox": [70, 30, 74, 36]}]
        q = page_quality(
            1,
            [0, 0, 200, 200],
            [i],
            [o],
            [{"reason": "isolate_formula", "bbox": [30, 30, 35, 37]}],
        )
        self.assertIn("formula_damage", {p["type"] for p in q["issues"]})
        self.assertTrue(q["hard_failure"])

    def test_rendered_number_loss_is_a_hard_failure(self):
        i = paragraph(target="剂量为20 mg/kg。")
        o = observation(i)
        o["text"] = "剂量为mg/kg。"
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        self.assertIn("number_damage", {p["type"] for p in q["issues"]})
        self.assertTrue(q["hard_failure"])

    def test_collision_cropping_and_figure_coverage_are_not_unmarked(self):
        a = paragraph()
        b = paragraph("p1-b1-g0", (100, 40, 190, 90))
        oa = observation(a, (10, 10, 181, 66))
        q = page_quality(
            1,
            [0, 0, 175, 200],
            [a, b],
            [oa, observation(b)],
            [{"reason": "figure", "bbox": [20, 20, 40, 40]}],
        )
        kinds = {p["type"] for p in q["issues"]}
        self.assertTrue(
            {
                "paragraph_collision",
                "page_overflow",
                "text_overflow",
                "protected_region_covered",
            }
            <= kinds
        )
        self.assertEqual(q["status"], "needs_visual")

    def test_padded_renderer_mask_collision_with_preserved_region_is_reported(self):
        i = paragraph(bbox=(100, 100, 200, 120))
        o = observation(i)
        q = page_quality(
            1,
            [0, 0, 400, 400],
            [i],
            [o],
            [{"reason": "figure", "bbox": [200.4, 101, 205, 110]}],
        )
        self.assertIn("protected_region_covered", {p["type"] for p in q["issues"]})

    def test_body_and_footnote_readability_floors(self):
        i = paragraph()
        o = observation(i)
        o["font_size_pt"] = 8
        self.assertIn(
            "small_font",
            {p["type"] for p in page_quality(1, [0, 0, 200, 200], [i], [o])["issues"]},
        )
        i["layout_role"] = "footnote"
        self.assertNotIn(
            "small_font",
            {p["type"] for p in page_quality(1, [0, 0, 200, 200], [i], [o])["issues"]},
        )

    def test_semantic_warning_cannot_be_reported_as_correct(self):
        i = paragraph()
        i["quality"]["warnings"] = ["negation_requires_review"]
        q = page_quality(1, [0, 0, 200, 200], [i], [observation(i)])
        self.assertEqual(q["status"], "needs_human")
        self.assertEqual(q["semantic_acceptance"], "not_asserted")

    def test_cross_page_sentence_retains_both_anchors_and_marks_fallback(self):
        a = paragraph(bbox=(20, 160, 180, 190))
        a["source_text"] = "The cells were treated with"
        b = paragraph("p2-b0-g0", (20, 10, 180, 40))
        b["page_idx"] = 1
        b["source_text"] = "edaravone for 24 hours."
        items = {0: [a], 1: [b]}
        logical = link_continuations(items, {0: (200, 200), 1: (200, 200)})
        self.assertEqual(logical[0]["anchors"], [a["item_id"], b["item_id"]])
        self.assertEqual(a["logical_id"], b["logical_id"])
        self.assertEqual(logical[0]["strategy"], "page_fallback")
        self.assertEqual(len(set(logical[0]["global_markers"])), 2)

    def test_repair_uses_free_gap_and_never_shrinks_or_crosses_a_figure(self):
        i = paragraph()
        o = observation(i, (20, 20, 180, 70))
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        spec = {"pages": {"0": [i]}, "preserved_regions": []}
        revised, changes = bounded_repair({"pages": [q]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        self.assertEqual(
            revised["pages"]["0"][0]["render_override"]["minimum_font_pt"], 9
        )
        spec["preserved_regions"] = [{"page": 1, "bbox": [20, 65, 180, 80]}]
        self.assertFalse(bounded_repair({"pages": [q]}, spec, round=1)[1])

    def test_seeded_selection_includes_risk_and_bookends_and_fixed_is_all(self):
        report = {
            "pages": [
                {"page": p, "issues": [{}] if p == 3 else []} for p in range(1, 9)
            ],
            "ledger": {
                "nodes": [{"role": "paragraph", "page": p} for p in range(1, 9)]
            },
        }
        chosen = choose_visual_pages(report)
        self.assertTrue({1, 3, 8} <= set(chosen))
        self.assertEqual(chosen, choose_visual_pages(report))
        self.assertEqual(choose_visual_pages(report, fixed=True), list(range(1, 9)))

    def test_contribution_prose_is_not_preserved_as_an_author_name_block(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text(
                (30, 650),
                "Equal contribution. Ashish Vaswani trained the model.",
                fontsize=8,
            )
            with patch(
                "pdf2zh.retain_backend._regions",
                return_value=[("abandon", fitz.Rect(20, 630, 500, 700))],
            ):
                items, skipped = extract_local_items(doc, [0])
        self.assertEqual(
            items[0][0]["layout_role"], "paragraph"
        )  # Position alone is not footnote evidence.
        self.assertIn("Ashish Vaswani", items[0][0]["source_text"])
        self.assertFalse(any(s.get("reason") == "author_contribution" for s in skipped))

    def test_legacy_preserved_prose_is_explicitly_marked_for_manual_review(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "source.pdf"
            with fitz.open() as d:
                d.new_page()
                d.save(src)
            q = document_quality(
                {
                    "source": str(src),
                    "pages": {"0": []},
                    "preserved_regions": [
                        {
                            "page": 1,
                            "reason": "author_contribution",
                            "text": "Equal contribution.",
                            "bbox": [20, 700, 500, 750],
                        }
                    ],
                },
                {},
                {},
            )
        self.assertEqual(q["pages"][0]["status"], "needs_human")
        self.assertIn(
            "preserved_prose_review", {i["type"] for i in q["pages"][0]["issues"]}
        )

    def test_prose_kept_to_protect_art_is_reported_for_human_review(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "source.pdf"
            with fitz.open() as d:
                d.new_page()
                d.save(src)
            preserved = {
                "page": 1,
                "reason": "unsafe_rectangular_mask_overlap",
                "text": "The paragraph wraps around the author photograph.",
                "bbox": [100, 100, 300, 300],
                "protected_region_type": "figure",
                "protected_region_bbox": [200, 190, 250, 240],
                "overlap_bbox": [200, 190, 250, 240],
            }
            q = document_quality(
                {
                    "source": str(src),
                    "pages": {"0": []},
                    "preserved_regions": [preserved],
                },
                {},
                {},
            )
        issue = next(
            i for i in q["pages"][0]["issues"] if i["type"] == "preserved_prose_review"
        )
        self.assertEqual(q["pages"][0]["status"], "needs_human")
        self.assertEqual(issue["evidence"]["protected_region_type"], "figure")
        self.assertFalse(q["hard_failure"])

    def test_literal_names_are_protected_in_contribution_translation(self):
        from pdf2zh.retain_quality import protect_terms

        text, mapping = protect_terms(
            "Equal contribution. Ashish Vaswani trained the model.", "zh"
        )
        self.assertNotIn("Ashish Vaswani", text)
        self.assertIn("Ashish Vaswani", mapping.values())

    def test_contribution_first_names_are_kept_literal(self):
        from pdf2zh.retain_quality import protect_terms

        text, mapping = protect_terms(
            "Equal contribution. Listing order is random. Ashish, with Illia, designed the model.",
            "zh",
        )
        self.assertIn("Listing order", text)
        self.assertTrue({"Ashish", "Illia"} <= set(mapping.values()))

    def test_rendered_negative_sign_loss_is_a_hard_failure(self):
        i = paragraph(target="温度为-5°C。")
        o = observation(i)
        o["text"] = "温度为5°C。"
        q = page_quality(1, [0, 0, 200, 200], [i], [o])
        self.assertTrue(q["hard_failure"])
        self.assertIn("number_damage", {p["type"] for p in q["issues"]})

    def test_unrelated_paragraph_failures_do_not_become_missing_nodes(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            source = p / "source.pdf"
            layer = p / "layer.pdf"
            with fitz.open() as d:
                d.new_page(width=250, height=200).insert_text(
                    (20, 40), "The cells did not die."
                )
                d.save(source)
            with fitz.open() as d:
                page = d.new_page(width=250, height=200)
                page.insert_text((20, 40), "The cells")
                d.save(layer)
            item = paragraph(target="The cells did not die.")
            item["source_nodes"] = [
                {
                    "node_id": "p1-b0-l0",
                    "page": 1,
                    "paragraph_id": item["item_id"],
                    "disposition": "translate",
                    "status": "pending",
                    "original": "The cells did not die.",
                    "bbox": item["bbox"],
                }
            ]
            spec = {
                "source": str(source),
                "pages": {"0": [item]},
                "source_sha256": "frozen",
                "ledger": {"nodes": [dict(item["source_nodes"][0])]},
            }
            block = {
                "paragraph_id": item["item_id"],
                "content_bbox": [10, 20, 180, 60],
                "cover_bbox": [10, 20, 180, 60],
                "font_size_pt": 10,
                "formula_positions": [],
            }
            q = document_quality(spec, {0: (str(layer), 0)}, {0: [block]})
            self.assertTrue(q["hard_failure"])
            self.assertIn(
                "missing_rendered_text", {i["type"] for i in q["pages"][0]["issues"]}
            )
            self.assertNotIn(
                "missing_node", {i["type"] for i in q["pages"][0]["issues"]}
            )
            self.assertEqual(q["ledger"]["nodes"][0]["status"], "translated")

    def test_same_column_overflow_is_attributed_but_still_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            source = p / "source.pdf"
            layer = p / "layer.pdf"
            with fitz.open() as d:
                d.new_page(width=600, height=200)
                d.save(source)
            with fitz.open() as d:
                page = d.new_page(width=600, height=200)
                page.insert_text((30, 40), "Left")
                page.insert_text((30, 80), "overflow")
                d.save(layer)
            item = paragraph("p1-b0-g0", (20, 20, 180, 60), "Left overflow")
            blocks = [
                {
                    "paragraph_id": item["item_id"],
                    "content_bbox": [20, 20, 180, 60],
                    "cover_bbox": [20, 20, 180, 60],
                    "font_size_pt": 10,
                    "formula_positions": [],
                }
            ]
            q = document_quality(
                {
                    "source": str(source),
                    "pages": {"0": [item]},
                    "ledger": {},
                    "source_sha256": "frozen",
                },
                {0: (str(layer), 0)},
                {0: blocks},
            )
            types = {i["type"] for i in q["pages"][0]["issues"]}
            self.assertIn("text_overflow", types)
            self.assertNotIn("missing_rendered_text", types)
            self.assertNotIn("unattributed_rendered_text", types)

    def test_prime_glyph_variants_do_not_make_rendered_text_look_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            source = p / "source.pdf"
            layer = p / "layer.pdf"
            with fitz.open() as d:
                d.new_page(width=250, height=200)
                d.save(source)
            with fitz.open() as d:
                page = d.new_page(width=250, height=200)
                page.insert_text((30, 40), "DNA ends in 5′-dRP", fontname="china-s")
                d.save(layer)
            item = paragraph("p1-b0-g0", (20, 20, 180, 60), "DNA ends in 5'-dRP")
            block = {
                "paragraph_id": item["item_id"],
                "content_bbox": [20, 20, 180, 60],
                "cover_bbox": [20, 20, 180, 60],
                "font_size_pt": 10,
                "formula_positions": [],
            }
            q = document_quality(
                {
                    "source": str(source),
                    "pages": {"0": [item]},
                    "ledger": {},
                    "source_sha256": "frozen",
                },
                {0: (str(layer), 0)},
                {0: [block]},
            )
            types = {i["type"] for i in q["pages"][0]["issues"]}
            self.assertNotIn("unattributed_rendered_text", types)
            self.assertNotIn("missing_rendered_text", types)
            self.assertNotIn("number_damage", types)

    def test_rendered_spans_are_never_attributed_to_another_column_by_y(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            source = p / "source.pdf"
            layer = p / "layer.pdf"
            with fitz.open() as d:
                d.new_page(width=600, height=200)
                d.save(source)
            with fitz.open() as d:
                page = d.new_page(width=600, height=200)
                page.insert_text((30, 40), "Left")
                page.insert_text((230, 40), "Right")
                page.insert_text((470, 40), "Orphan")
                d.save(layer)
            left = paragraph("p1-b0-g0", (20, 20, 180, 60), "Left")
            right = paragraph("p1-b1-g0", (220, 20, 380, 60), "Right")
            blocks = [
                {
                    "paragraph_id": left["item_id"],
                    "content_bbox": [20, 20, 180, 60],
                    "cover_bbox": [20, 20, 180, 60],
                    "font_size_pt": 10,
                    "formula_positions": [],
                },
                {
                    "paragraph_id": right["item_id"],
                    "content_bbox": [220, 20, 380, 60],
                    "cover_bbox": [220, 20, 380, 60],
                    "font_size_pt": 10,
                    "formula_positions": [],
                },
            ]
            q = document_quality(
                {
                    "source": str(source),
                    "pages": {"0": [left, right]},
                    "ledger": {},
                    "source_sha256": "frozen",
                },
                {0: (str(layer), 0)},
                {0: blocks},
            )
            obs = {o["paragraph_id"]: o for o in q["pages"][0]["rendered_paragraphs"]}
            self.assertLess(obs[left["item_id"]]["actual_bbox"][2], 200)
            self.assertGreater(obs[right["item_id"]]["actual_bbox"][0], 200)
            self.assertIn(
                "unattributed_rendered_text",
                {i["type"] for i in q["pages"][0]["issues"]},
            )
