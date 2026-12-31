"""Regression checks for the cross-backend PDF layout audit."""

import unittest
from unittest.mock import patch

import fitz

from qa.layout_fidelity import audit_pdfs
from qa.layout_fidelity.audit_pdfs import compare_pdfs


class LayoutFidelityAuditTests(unittest.TestCase):
    @staticmethod
    def _set_transparency_group(document, page):
        group_xref = document.get_new_xref()
        document.update_object(
            group_xref,
            "<< /Type /Group /S /Transparency /CS /DeviceRGB /I true >>",
        )
        document.xref_set_key(page.xref, "Group", f"{group_xref} 0 R")

    @staticmethod
    def _rebuild_dual_with_transparency_groups(source, mono, dual):
        dual.delete_page(0)
        source_page, mono_page = source[0], mono[0]
        offset = source_page.rect.width
        page = dual.new_page(
            width=offset + mono_page.rect.width,
            height=max(source_page.rect.height, mono_page.rect.height),
        )
        forms = (
            page.show_pdf_page(source_page.rect, source, 0),
            page.show_pdf_page(mono_page.rect + (offset, 0, offset, 0), mono, 0),
        )
        for document, input_page, form_xref in (
            (source, source_page, forms[0]),
            (mono, mono_page, forms[1]),
        ):
            kind, value = document.xref_get_key(input_page.xref, "Group")
            if kind == "xref":
                group = document.xref_object(int(value.split()[0]), compressed=False)
                group_xref = dual.get_new_xref()
                dual.update_object(group_xref, group)
                dual.xref_set_key(form_xref, "Group", f"{group_xref} 0 R")

    @staticmethod
    def _side_by_side_documents(
        *, rotate_crop=False, omit_translation=False, translation_shift=0
    ):
        source, mono, dual = fitz.open(), fitz.open(), fitz.open()
        original = source.new_page(width=240.25, height=320)
        original.insert_text((24, 40), "Source article text")
        translated = mono.new_page(width=240.25, height=320)
        translated.insert_text((25.15, 70.38), "Translated panel at fractional points")
        if rotate_crop:
            for document in (source, mono):
                page = document[0]
                page.set_cropbox(fitz.Rect(12, 18, 228, 300))
                page.set_rotation(90)
        left = source[0]
        right = mono[0]
        page = dual.new_page(
            width=left.rect.width + right.rect.width,
            height=max(left.rect.height, right.rect.height),
        )
        page.show_pdf_page(left.rect, source, 0)
        if not omit_translation:
            shift = left.rect.width + translation_shift
            page.show_pdf_page(right.rect + (shift, 0, shift, 0), mono, 0)
        return source, mono, dual

    @staticmethod
    def _forced_straight_difference():
        original = audit_pdfs.compare_pixels
        calls = 0

        def compare(first, second):
            nonlocal calls
            calls += 1
            # Exercise the standalone-page/Form diagnostic on the translation
            # panel, while allowing its independent replay to perform a real
            # pixel-by-pixel comparison.
            if calls == 2:
                return {
                    "changed_pixels": 1,
                    "total_pixels": first.width * first.height,
                    "pixel_diff_bbox": [2, 3, 3, 4],
                }
            return original(first, second)

        return compare

    def test_exact_embedded_replay_diagnoses_without_erasing_direct_stats(self):
        source, mono, dual = self._side_by_side_documents()
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        with patch.object(
            audit_pdfs, "compare_pixels", side_effect=self._forced_straight_difference()
        ):
            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="side_by_side",
                translated_pages=[1],
                checks={},
                scale=2,
            )

        self.assertEqual(report["coverage"]["dual_translation_pixels"], 1)
        self.assertEqual(report["coverage"]["embedded_form_replay"], 1)
        self.assertEqual(report["issues"], [])
        self.assertEqual(len(report["diagnostics"]), 1)
        (diagnostic,) = report["diagnostics"]
        self.assertEqual(diagnostic["check"], "verified_form_rasterization")
        self.assertEqual(diagnostic["straight_page_diff"]["changed_pixels"], 1)
        self.assertTrue(diagnostic["embedded_form_replay"]["exact_without_annotations"])
        self.assertTrue(diagnostic["embedded_form_replay"]["exact_with_annotations"])

    def test_embedded_replay_copies_source_transparency_group_to_both_forms(self):
        source, mono, dual = self._side_by_side_documents()
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        self._set_transparency_group(source, source[0])
        self._set_transparency_group(mono, mono[0])
        self._rebuild_dual_with_transparency_groups(source, mono, dual)

        with patch.object(
            audit_pdfs, "compare_pixels", side_effect=self._forced_straight_difference()
        ):
            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="side_by_side",
                translated_pages=[1],
                checks={},
                scale=2,
            )

        self.assertEqual(report["issues"], [])
        (diagnostic,) = report["diagnostics"]
        replay = diagnostic["embedded_form_replay"]
        self.assertEqual(
            replay["transparency_groups"],
            {
                "source": "copied",
                "mono": "copied",
            },
        )
        self.assertTrue(replay["exact_without_annotations"])
        self.assertTrue(replay["exact_with_annotations"])

    def test_embedded_replay_uses_source_group_when_mono_page_dropped_it(self):
        source, mono, dual = self._side_by_side_documents()
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        self._set_transparency_group(source, source[0])

        original = audit_pdfs.compare_pixels
        calls = 0

        def force_translation_difference(first, second):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {}
            if calls == 2:
                return {
                    "changed_pixels": 1,
                    "total_pixels": first.width * first.height,
                    "pixel_diff_bbox": [2, 3, 3, 4],
                }
            return original(first, second)

        with patch.object(
            audit_pdfs, "compare_pixels", side_effect=force_translation_difference
        ):
            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="side_by_side",
                translated_pages=[1],
                checks={},
                scale=2,
            )

        (issue,) = [
            item
            for item in report["issues"]
            if item["check"] == "dual_translation_pixels"
        ]
        self.assertEqual(
            issue["embedded_form_replay"]["transparency_groups"],
            {
                "source": "copied",
                "mono": "source_fallback",
            },
        )

    def test_exact_embedded_replay_supports_rotated_cropboxed_pages(self):
        source, mono, dual = self._side_by_side_documents(rotate_crop=True)
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        report = compare_pdfs(
            source,
            mono,
            dual,
            layout="side_by_side",
            translated_pages=[1],
            checks={},
            scale=2,
        )

        self.assertGreaterEqual(report["coverage"]["embedded_form_replay"], 1)
        self.assertTrue(
            all(
                row["embedded_form_replay"]["exact_without_annotations"]
                for row in report["diagnostics"]
            )
        )
        self.assertEqual(report["issues"], [])

    def test_missing_translation_remains_a_pixel_failure(self):
        source, mono, dual = self._side_by_side_documents(omit_translation=True)
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        report = compare_pdfs(
            source,
            mono,
            dual,
            layout="side_by_side",
            translated_pages=[1],
            checks={},
            scale=2,
        )

        (issue,) = [
            item
            for item in report["issues"]
            if item["check"] == "dual_translation_pixels"
        ]
        self.assertGreater(issue["changed_pixels"], 0)
        self.assertTrue(issue["embedded_form_replay"]["eligible"])
        self.assertFalse(issue["embedded_form_replay"]["exact_without_annotations"])

    def test_moved_translation_remains_a_pixel_failure(self):
        source, mono, dual = self._side_by_side_documents(translation_shift=1)
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        report = compare_pdfs(
            source,
            mono,
            dual,
            layout="side_by_side",
            translated_pages=[1],
            checks={},
            scale=2,
        )

        (issue,) = [
            item
            for item in report["issues"]
            if item["check"] == "dual_translation_pixels"
        ]
        self.assertGreater(issue["changed_pixels"], 0)
        self.assertTrue(issue["embedded_form_replay"]["eligible"])
        self.assertFalse(issue["embedded_form_replay"]["exact_without_annotations"])

    def test_optional_content_group_prevents_replay_classification(self):
        source, mono, dual = self._side_by_side_documents()
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        mono.add_ocg("translation theme")
        with patch.object(
            audit_pdfs, "compare_pixels", side_effect=self._forced_straight_difference()
        ):
            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="side_by_side",
                translated_pages=[1],
                checks={},
                scale=2,
            )

        (issue,) = [
            item
            for item in report["issues"]
            if item["check"] == "dual_translation_pixels"
        ]
        self.assertEqual(
            issue["embedded_form_replay"]["reason"], "optional_content_groups_present"
        )

    def test_translation_annotation_is_not_hidden_by_form_replay(self):
        source, mono, dual = self._side_by_side_documents()
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        composite = dual[0]
        composite.add_rect_annot(
            fitz.Rect(source[0].rect.width + 20, 20, source[0].rect.width + 45, 42)
        )
        composite = dual.reload_page(composite)
        self.assertEqual(len(list(composite.annots() or [])), 1)
        report = compare_pdfs(
            source,
            mono,
            dual,
            layout="side_by_side",
            translated_pages=[1],
            checks={},
            scale=2,
        )

        (issue,) = [
            item
            for item in report["issues"]
            if item["check"] == "dual_translation_pixels"
        ]
        self.assertGreater(issue["changed_pixels"], 0)
        self.assertFalse(issue["embedded_form_replay"]["exact_with_annotations"])

    def test_widget_is_not_hidden_by_form_replay(self):
        source, mono, dual = self._side_by_side_documents()
        self.addCleanup(source.close)
        self.addCleanup(mono.close)
        self.addCleanup(dual.close)
        page = dual[0]
        widget = fitz.Widget()
        widget.field_name = "translation-check"
        widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
        widget.field_value = "Visible field"
        widget.text_fontsize = 10
        widget.rect = fitz.Rect(
            source[0].rect.width + 20, 20, source[0].rect.width + 122, 42
        )
        page.add_widget(widget)
        page = dual.reload_page(page)
        self.assertEqual(len(list(page.widgets() or [])), 1)
        report = compare_pdfs(
            source,
            mono,
            dual,
            layout="side_by_side",
            translated_pages=[1],
            checks={},
            scale=2,
        )

        (issue,) = [
            item
            for item in report["issues"]
            if item["check"] == "dual_translation_pixels"
        ]
        self.assertGreater(issue["changed_pixels"], 0)
        self.assertFalse(issue["embedded_form_replay"]["exact_with_annotations"])

    def test_side_by_side_preserves_panels_and_reports_source_anchored_differences(
        self,
    ):
        with fitz.open() as source, fitz.open() as mono, fitz.open() as dual:
            original = source.new_page(width=300.25, height=400)
            original.insert_text((30, 50), "Results")
            original.draw_rect(fitz.Rect(40, 200, 90, 230), fill=(0, 0, 0))
            original.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": fitz.Rect(30, 38, 70, 54),
                    "uri": "https://example.com",
                }
            )
            original = source.reload_page(original)
            translated = mono.new_page(width=300.25, height=400)
            translated.insert_text((30, 80), "Resultats")
            translated.draw_rect(fitz.Rect(40, 200, 90, 230), fill=(1, 0, 0))
            composite = dual.new_page(width=600.5, height=400)
            composite.show_pdf_page(original.rect, source, 0)
            composite.show_pdf_page(translated.rect + (300.25, 0, 300.25, 0), mono, 0)
            checks = {
                "protected_regions": [
                    {"page": 1, "name": "figure", "bbox": [39, 199, 91, 231]}
                ],
                "text_anchors": [
                    {
                        "page": 1,
                        "name": "heading",
                        "source": "Results",
                        "target": "Resultats",
                    }
                ],
            }

            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="side_by_side",
                translated_pages=[1],
                checks=checks,
                scale=2,
            )

        by_check = {issue["check"]: issue for issue in report["issues"]}
        self.assertEqual(
            set(by_check),
            {
                "mono_navigation",
                "dual_navigation",
                "protected_region_pixels",
                "text_anchor",
            },
        )
        self.assertEqual(by_check["text_anchor"]["result"]["delta_pt"], [0, 30])
        self.assertGreater(by_check["protected_region_pixels"]["changed_pixels"], 0)
        self.assertEqual(len(by_check["dual_navigation"]["missing"]), 1)

    def test_alternating_audit_keeps_original_page_order_and_tests_unselected_pages(
        self,
    ):
        with fitz.open() as source, fitz.open() as mono, fitz.open() as dual:
            for label in ("first", "second"):
                source.new_page().insert_text((30, 50), label)
            mono.insert_pdf(source)
            mono[1].insert_text((30, 85), "unexpected change")
            for i in range(2):
                dual.insert_pdf(source, from_page=i, to_page=i)
                dual.insert_pdf(mono, from_page=i, to_page=i)

            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="alternating",
                translated_pages=[1],
                checks={},
                scale=1,
            )

        self.assertEqual(report["coverage"]["dual_source_pixels"], 2)
        self.assertEqual(report["coverage"]["dual_translation_pixels"], 2)
        self.assertEqual(
            [(issue["check"], issue["page"]) for issue in report["issues"]],
            [("untouched_mono_page", 2)],
        )

    def test_wrong_number_of_pages_cannot_pass(self):
        with fitz.open() as source, fitz.open() as mono, fitz.open() as dual:
            source.new_page()
            mono.new_page()
            dual.new_page()
            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="alternating",
                translated_pages=None,
                checks={},
                scale=1,
            )

        self.assertEqual(report["issues"][0]["check"], "page_count")
        self.assertEqual(report["issues"][0]["expected_dual"], 2)

    def test_alternating_outline_targets_use_the_original_page_slots(self):
        with fitz.open() as source, fitz.open() as mono, fitz.open() as dual:
            for label in ("first", "second"):
                source.new_page().insert_text((30, 50), label)
            source.set_toc([[1, "Paper", 1], [2, "Methods", 2]])
            mono.insert_pdf(source)
            mono.set_toc(source.get_toc())
            for i in range(2):
                dual.insert_pdf(source, from_page=i, to_page=i)
                dual.insert_pdf(mono, from_page=i, to_page=i)
            dual.set_toc([[1, "Paper", 1], [2, "Methods", 2]])

            report = compare_pdfs(
                source,
                mono,
                dual,
                layout="alternating",
                translated_pages=None,
                checks={},
                scale=1,
            )

        self.assertEqual(len(report["issues"]), 1)
        self.assertEqual(report["issues"][0]["check"], "dual_outline")
        self.assertEqual(report["issues"][0]["expected"][1], [2, "Methods", 3])


if __name__ == "__main__":
    unittest.main()
