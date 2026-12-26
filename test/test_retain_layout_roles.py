"""Source typography and separator boundaries must survive role inference."""

import unittest
from unittest.mock import patch
import fitz
from pdf2zh.retain_backend import extract_local_items, classify_caption_continuations


class LayoutRoleRegressionTests(unittest.TestCase):
    def test_body_near_page_bottom_is_not_a_footnote(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text(
                (50, 710), "These results support the proposed mechanism.", fontsize=11
            )
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                pages, _ = extract_local_items(doc, [0])
            self.assertEqual(pages[0][0]["layout_role"], "paragraph")

    def test_small_true_footnote_remains_subordinate(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text(
                (50, 100),
                "The main results support the proposed mechanism and its interpretation.",
                fontsize=11,
            )
            page.insert_text(
                (50, 710),
                "Additional experimental details are available online.",
                fontsize=8,
            )
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                pages, _ = extract_local_items(doc, [0])
            self.assertEqual(
                next(i for i in pages[0] if "Additional" in i["source_text"])[
                    "layout_role"
                ],
                "footnote",
            )

    def test_superscript_does_not_turn_body_into_footnote(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text(
                (50, 630), "The measured response increased significantly", fontsize=11
            )
            page.insert_text((285, 627), "1", fontsize=6)
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                pages, _ = extract_local_items(doc, [0])
            item = next(i for i in pages[0] if "measured" in i["source_text"])
            self.assertEqual(item["layout_role"], "paragraph")

    def pair(self, size=7):
        return [
            dict(
                item_id="c",
                layout_role="caption",
                source_text="Figure 1: Measured response.",
                bbox=[50, 200, 280, 240],
                source_font_size_pt=7,
            ),
            dict(
                item_id="b",
                layout_role="paragraph",
                source_text="The response depends on temperature.",
                bbox=[50, 247, 280, 290],
                source_font_size_pt=size,
            ),
        ]

    def test_caption_cannot_cross_publisher_rule(self):
        items = self.pair()
        classify_caption_continuations(items, barriers=[[40, 243, 550, 243.5]])
        self.assertEqual(items[1]["layout_role"], "paragraph")

    def test_larger_body_font_does_not_inherit_caption_role(self):
        items = self.pair(9)
        classify_caption_continuations(items)
        self.assertEqual(items[1]["layout_role"], "paragraph")

    def test_same_style_legend_continuation_is_retained(self):
        items = self.pair()
        classify_caption_continuations(items, barriers=[[300, 243, 550, 243.5]])
        self.assertEqual(items[1]["layout_role"], "caption")

    def test_unbalanced_two_column_legend_uses_matching_source_style(self):
        items = self.pair()
        items[1]["bbox"] = [300, 200, 530, 280]
        classify_caption_continuations(items)
        self.assertEqual(items[1]["layout_role"], "caption")

    def test_two_column_body_with_larger_font_is_not_legend(self):
        items = self.pair(9)
        items[1]["bbox"] = [300, 200, 530, 280]
        classify_caption_continuations(items)
        self.assertEqual(items[1]["layout_role"], "paragraph")

    def test_full_width_figure_caption_does_not_propagate_to_two_body_columns(self):
        caption = dict(
            item_id="p3-caption",
            layout_role="caption",
            source_text="Fig. 1 Overcoming resistance with a double-synthetic lethality approach.",
            bbox=[35.89, 293.47, 549.95, 346.96],
            source_font_size_pt=8.47,
            local_region=3,
            source_nodes=[{"node_id": "figure-caption", "role": "caption"}],
        )
        left = dict(
            item_id="p3-left",
            layout_role="paragraph",
            source_text="The disruption of a specific DDR pathway enhances cancer-cell dependency.",
            bbox=[35.89, 352.51, 283.96, 624.47],
            source_font_size_pt=8.97,
            local_region=1,
            source_nodes=[{"node_id": "left-body", "role": "paragraph"}],
        )
        right = dict(
            item_id="p3-right",
            layout_role="paragraph",
            source_text="Functional BRCA1/2 proteins are crucial to repair DNA damage.",
            bbox=[301.89, 352.51, 549.97, 514.88],
            source_font_size_pt=8.97,
            local_region=2,
            source_nodes=[{"node_id": "right-body", "role": "paragraph"}],
        )
        items = [caption, left, right]

        classify_caption_continuations(items)

        self.assertEqual(
            [item["layout_role"] for item in items],
            ["caption", "paragraph", "paragraph"],
        )
        self.assertEqual(
            [[node["role"] for node in item["source_nodes"]] for item in items],
            [["caption"], ["paragraph"], ["paragraph"]],
        )
        self.assertEqual(
            [item["source_nodes"][0]["node_id"] for item in items],
            ["figure-caption", "left-body", "right-body"],
        )

    def test_narrow_caption_continuation_is_kept_in_the_same_document_region(self):
        caption = dict(
            item_id="caption",
            layout_role="caption",
            source_text="Fig. 1 | Cell targeting and scavenging.",
            bbox=[35.89, 293.47, 549.95, 346.96],
            source_font_size_pt=8.47,
            local_region=3,
            source_nodes=[{"role": "caption"}],
        )
        continuation = dict(
            item_id="caption-continuation",
            layout_role="paragraph",
            source_text="Cy5.5 labelled particles and control.",
            bbox=[35.89, 352.51, 283.96, 400],
            source_font_size_pt=8.47,
            local_region=3,
            source_nodes=[{"role": "paragraph"}],
        )
        items = [caption, continuation]

        classify_caption_continuations(items)

        self.assertEqual(continuation["layout_role"], "caption")
        self.assertEqual(continuation["source_nodes"][0]["role"], "caption")

    def test_document_body_style_prevents_small_journal_prose_becoming_footnote(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            for y in range(100, 300, 15):
                page.insert_text(
                    (50, y),
                    "The measured results support this proposed model.",
                    fontsize=8.2,
                )
            page = doc.new_page(width=600, height=800)
            page.insert_text((50, 100), "Abstract overview", fontsize=14)
            page.insert_text(
                (50, 710), "The main result was repeated in every group.", fontsize=8.2
            )
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                pages, _ = extract_local_items(doc, [1])
            item = next(i for i in pages[1] if "main result" in i["source_text"])
            self.assertEqual(item["layout_role"], "paragraph")


class ClearanceRepairTests(unittest.TestCase):
    def repair(self, *, rule=False, neighbor=False, overhang=2):
        import tempfile
        from pathlib import Path
        from pdf2zh.retain_audit import bounded_repair

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.pdf"
            with fitz.open() as doc:
                p = doc.new_page(width=300, height=300)
                if rule:
                    p.draw_line((40, 112), (240, 112), width=0.5)
                doc.save(path)
            item = dict(
                item_id="p1-b0",
                bbox=[50, 50, 200, 100],
                layout_role="paragraph",
                source_text="Text",
                translated_text="正文",
            )
            obs = dict(
                paragraph_id="p1-b0",
                content_bbox=item["bbox"],
                cover_bbox=item["bbox"],
                actual_bbox=[50, 50, 200 + overhang, 115],
            )
            observations = [obs]
            if neighbor:
                observations.append(
                    dict(paragraph_id="other", actual_bbox=[50, 109, 200, 130])
                )
            q = {
                "pages": [
                    dict(
                        page=1,
                        rendered_paragraphs=observations,
                        issues=[dict(type="text_overflow", paragraph_id="p1-b0")],
                    )
                ]
            }
            spec = dict(source=str(path), pages={"0": [item]}, preserved_regions=[])
            return bounded_repair(q, spec, round=1)

    def test_small_right_overhang_can_use_verified_empty_space(self):
        revised, changes = self.repair()
        self.assertEqual(changes[0]["action"], "right_edge_clearance")
        self.assertEqual(
            revised["pages"]["0"][0]["render_override"]["content_bbox"],
            [50, 50, 203, 116],
        )

    def test_horizontal_clearance_cannot_cross_a_source_rule(self):
        self.assertFalse(self.repair(rule=True)[1])

    def test_horizontal_clearance_cannot_cross_flowed_neighbor(self):
        self.assertFalse(self.repair(neighbor=True)[1])

    def test_large_horizontal_overflow_is_not_exempted(self):
        self.assertFalse(self.repair(overhang=5)[1])


class DecorativeHeadingTests(unittest.TestCase):
    def test_oversized_square_cannot_dominate_superscript_flagged_heading(self):
        from pdf2zh.retain_backend import _line_typography, _block_typography_size

        spans = [
            dict(text="■", size=32, flags=4, font="Arno"),
            dict(text="REFERENCES", size=10.5, flags=21, font="Myriad-Semibold"),
        ]
        self.assertEqual(_line_typography({"spans": spans})[0], 10.5)
        self.assertEqual(_block_typography_size([{"spans": spans}]), 10.5)

    def test_marker_geometry_uses_painted_bounds_without_trimming_prose(self):
        from pdf2zh.retain_backend import tighten_heading_markers
        from types import SimpleNamespace

        line = {
            "bbox": [315, 351, 390, 383],
            "spans": [
                dict(text="■", bbox=[315, 351, 326, 383]),
                dict(text="REFERENCES", bbox=[332, 360, 390, 371]),
            ],
        }
        page = SimpleNamespace(
            get_bboxlog=lambda: [
                ("fill-text", [316, 360, 325, 370]),
                ("fill-text", [313, 374, 556, 755]),
            ]
        )
        result = tighten_heading_markers([line], page)
        self.assertEqual(result[0]["bbox"], [316, 360, 390, 371])
        self.assertEqual(line["bbox"], [315, 351, 390, 383])

    def test_bibliography_mask_collision_is_a_hard_failure(self):
        from pdf2zh.retain_audit import page_quality

        item = dict(
            item_id="p1-h",
            bbox=[315, 351, 390, 383],
            layout_role="heading",
            source_text="References",
            translated_text="参考文献",
        )
        obs = dict(
            paragraph_id="p1-h",
            content_bbox=item["bbox"],
            cover_bbox=item["bbox"],
            actual_bbox=[316, 351, 388, 365],
            text="参考文献",
            font_size_pt=10,
        )
        q = page_quality(
            1,
            [0, 0, 600, 800],
            [item],
            [obs],
            [dict(page=1, reason="bibliography", bbox=[319, 375, 555, 755])],
        )
        self.assertIn("preserved_text_covered", [i["type"] for i in q["issues"]])
        self.assertTrue(q["hard_failure"])


class FormulaSurfaceRegressionTests(unittest.TestCase):
    def test_added_braces_around_a_native_formula_are_rejected(self):
        from pdf2zh.retain_quality import check_translation

        errors, _ = check_translation("O {v1} was generated.", "产生了{O{v1}}。")
        self.assertIn("added_formula_delimiters", errors)

    def test_source_attested_literal_braces_remain_allowed(self):
        from pdf2zh.retain_quality import check_translation

        self.assertNotIn(
            "added_formula_delimiters",
            check_translation("The set {A, B} is defined.", "定义集合{A, B}。")[0],
        )

    def test_charge_sign_is_preserved_with_the_chemical_identifier(self):
        from pdf2zh.retain_quality import prepare_translation_source, restore_protection

        prepared, terms, _, _ = prepare_translation_source("TMB2+ was generated.", "zh")
        self.assertIn("TMB2+", terms.values())
        self.assertIn("TMB2+", restore_protection(prepared, terms))

    def test_charge_loss_or_reversal_is_rejected(self):
        from pdf2zh.retain_quality import check_translation

        for target in ["生成TMB2。", "生成TMB2-。"]:
            self.assertIn(
                "chemical_charge_mismatch",
                check_translation("TMB2+ was generated.", target)[0],
            )

    def test_superscript_charge_spelling_is_equivalent(self):
        from pdf2zh.retain_quality import check_translation

        self.assertNotIn(
            "chemical_charge_mismatch",
            check_translation("Mg2+ is present.", "存在Mg²⁺。")[0],
        )


class NativeScriptBaselineTests(unittest.TestCase):
    def test_small_subscript_and_superscript_use_original_baselines(self):
        from pdf2zh.retain_math import protect_block_math

        spans = [
            dict(
                text="O",
                size=10,
                font="Times",
                origin=[50, 100],
                bbox=[50, 93, 57, 103],
            ),
            dict(
                text="2",
                size=6.7,
                font="Times",
                origin=[57, 103],
                bbox=[57, 98, 61, 105],
            ),
            dict(
                text=" and ",
                size=10,
                font="Times",
                origin=[61, 100],
                bbox=[61, 93, 90, 103],
            ),
            dict(
                text="1", size=6.7, font="Times", origin=[90, 96], bbox=[90, 90, 94, 97]
            ),
            dict(
                text="O",
                size=10,
                font="Times",
                origin=[94, 100],
                bbox=[94, 93, 101, 103],
            ),
        ]
        _, math = protect_block_math(dict(lines=[dict(spans=spans)]), 0)
        sub = next(m for m in math if m["text"] == "2")
        sup = next(m for m in math if m["text"] == "1")
        self.assertTrue(sub["subscript"])
        self.assertFalse(sub["superscript"])
        self.assertTrue(sup["superscript"])
        self.assertFalse(sup["subscript"])
