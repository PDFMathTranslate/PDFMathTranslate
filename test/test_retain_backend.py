import concurrent.futures
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import fitz
from pdf2zh.retain_backend import (
    extract_local_items,
    _translate_item,
    _run_renderer,
    merge_continuous_items,
    _split_heading_groups,
    preserve_rectangular_mask_overlaps,
    split_lines_at_protected_mask_boundaries,
    _has_unsafe_mask_overlap,
    _page_has_large_background_image,
    join_source_lines,
    _ollama_model_name,
)

from test.retain_test_helpers import fake_renderer_paths


class RetainBackendTests(unittest.TestCase):
    def test_explicit_work_root_reuses_assets_without_changing_worker_source(self):
        from pdf2zh.retain_backend import runtime_paths

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict("os.environ", {"PDF2ZH_WORK_ROOT": temp}),
        ):
            root = Path(temp).resolve()
            self.assertEqual(
                runtime_paths(),
                (
                    root / "retain-pdf-en",
                    root / "retain-runtime/.venv/bin/python",
                    root / "retain-runtime/bin/typst",
                ),
            )

    def test_ollama_model_resolution_falls_back_to_translator_defaults(self):
        from types import SimpleNamespace

        self.assertEqual(
            _ollama_model_name({}, SimpleNamespace(model="fallback-model")),
            "fallback-model",
        )
        self.assertEqual(
            _ollama_model_name(
                {"OLLAMA_MODEL": "configured-model"},
                SimpleNamespace(model="fallback-model"),
            ),
            "configured-model",
        )

    def test_preserves_formula_regions_without_deleting_adjacent_body(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((50, 80), "Cells were treated for 24 hours.")
            page.insert_text((50, 150), "E = mc2")
            with patch(
                "pdf2zh.retain_backend._regions",
                return_value=[("isolate_formula", fitz.Rect(45, 130, 180, 160))],
            ):
                pages, skipped = extract_local_items(doc, [0])
        self.assertEqual(len(pages[0]), 1)
        self.assertIn("24 hours", pages[0][0]["source_text"])
        self.assertEqual(skipped[0]["reason"], "isolate_formula")

    def test_scan_without_text_is_rejected_instead_of_false_success(self):
        with fitz.open() as doc:
            doc.new_page()
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                with self.assertRaisesRegex(ValueError, "OCR"):
                    extract_local_items(doc, [0])

    def test_noncontiguous_page_selection_does_not_translate_other_pages(self):
        with fitz.open() as doc:
            for index in range(3):
                doc.new_page().insert_text((40, 40), f"Page {index} body text.")
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                pages, _ = extract_local_items(doc, [0, 2])
        self.assertEqual(set(pages), {0, 2})
        self.assertIn("Page 2", pages[2][0]["source_text"])

    def test_cancellation_prevents_new_model_requests(self):
        event = Event()
        event.set()

        class Translator:
            def translate(self, text):
                raise AssertionError("must not call model")

        with self.assertRaises(concurrent.futures.CancelledError):
            _translate_item(
                {"source_text": "Cells survived.", "item_id": "test"},
                Translator(),
                event,
            )

    def test_long_paragraph_is_bounded_and_no_text_is_lost(self):
        calls = []

        class Translator:
            def translate(self, text):
                calls.append(text)
                return text

        text = "The cells were incubated for 24 hours. " * 160
        result = _translate_item(
            {"source_text": text.strip(), "item_id": "long"}, Translator(), None
        )
        self.assertTrue(all(len(part) <= 2200 for part in calls))
        self.assertEqual(result["translated_text"], text.strip())

    def test_missing_renderer_fails_with_clear_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch(
                "pdf2zh.retain_backend.runtime_paths",
                return_value=(root, root / "python", root / "typst"),
            ):
                with self.assertRaisesRegex(RuntimeError, "依赖未安装"):
                    _run_renderer({}, root, None)

    def test_double_spaced_manuscript_lines_form_a_complete_paragraph(self):
        items = []
        for i, text in enumerate(
            ["The cells were incubated", "for 24 hours.", "1. Separate affiliation"]
        ):
            bbox = [50, 50 + i * 28, 400, 64 + i * 28]
            items.append(
                {
                    "source_text": text,
                    "bbox": bbox,
                    "lines": [{"bbox": bbox}],
                    "local_region": 1,
                    "layout_role": "paragraph",
                }
            )
        merged = merge_continuous_items(items)
        self.assertEqual(len(merged), 2)
        self.assertEqual(
            merged[0]["source_text"], "The cells were incubated for 24 hours."
        )
        self.assertEqual(merged[1]["source_text"], "1. Separate affiliation")

    def test_reference_pages_dates_and_running_matter_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.pdf"
            with fitz.open() as doc:
                p1 = doc.new_page(width=600, height=800)
                p1.insert_text((40, 60), "Received: 19 August 2022")
                p1.insert_text((40, 80), "Accepted: 4 January 2023")
                p1.insert_text((40, 120), "Nature Communications | (2023) 14:160 1")
                p1.insert_text((40, 160), "Notes and references")
                p1.insert_text(
                    (40, 190),
                    "1. Smith, A. et al. First article. Journal 1, 1–5 (2020).",
                )
                p1.insert_text(
                    (40, 220),
                    "2. Jones, B. et al. Second article. Journal 2, 2–6 (2021).",
                )
                p1.insert_text(
                    (40, 250), "3. Lee, C. et al. Third article. Journal 3, 3–7 (2022)."
                )
                p2 = doc.new_page(width=600, height=800)
                p2.insert_text(
                    (40, 60),
                    "4. Park, D. et al. Fourth article. Journal 4, 4–8 (2023).",
                )
                p2.insert_text(
                    (40, 90), "5. Kim, E. et al. Fifth article. Journal 5, 5–9 (2024)."
                )
                p2.insert_text(
                    (40, 120),
                    "6. Zhao, F. et al. Sixth article. Journal 6, 6–10 (2025).",
                )
                p2.insert_text(
                    (40, 180),
                    "Acknowledgements This work was supported by the foundation.",
                )
                doc.save(source)
            with (
                fitz.open(source) as doc,
                patch("pdf2zh.retain_backend._regions", return_value=[]),
            ):
                pages, skipped = extract_local_items(doc, [0, 1])
            preserved = [
                (entry["page"], entry["reason"], entry["text"]) for entry in skipped
            ]
            self.assertTrue(
                any(
                    reason == "publisher_dates" and "Received:" in text
                    for _, reason, text in preserved
                )
            )
            self.assertTrue(
                any(
                    reason == "publisher_dates" and "Accepted:" in text
                    for _, reason, text in preserved
                )
            )
            self.assertTrue(
                any(reason == "publisher_running_footer" for _, reason, _ in preserved)
            )
            self.assertTrue(
                any(
                    reason == "bibliography" and "references" in text.lower()
                    for _, reason, text in preserved
                )
            )
            self.assertTrue(
                any(
                    reason == "bibliography" and "Zhao, F." in text
                    for _, reason, text in preserved
                )
            )
            self.assertTrue(
                any("Acknowledgements" in item["source_text"] for item in pages[1])
            )

    def test_image_free_caption_continuation_is_classified_by_attested_label(self):
        from pdf2zh.retain_backend import classify_caption_continuations

        items = [
            {
                "source_text": "Fig. 5 | Cell targeting and scavenging.",
                "bbox": [40, 50, 290, 166],
                "layout_role": "paragraph",
                "source_nodes": [{"role": "paragraph"}],
            },
            {
                "source_text": "Cy5.5 labelled particles and control.",
                "bbox": [306, 50, 560, 166],
                "layout_role": "paragraph",
                "source_nodes": [],
            },
            {
                "source_text": "The cells were cultured.",
                "bbox": [40, 190, 290, 350],
                "layout_role": "paragraph",
                "source_nodes": [],
            },
        ]
        classify_caption_continuations(items)
        self.assertEqual(
            [i["layout_role"] for i in items], ["caption", "caption", "paragraph"]
        )
        self.assertEqual(items[0]["source_nodes"][0]["role"], "caption")

    def test_repeated_indents_split_body_without_losing_nodes_or_protected_text(self):
        from pdf2zh.retain_backend import split_indented_body_item

        words = [
            "First paragraph ends.",
            "Second paragraph",
            "continues on",
            "this line.",
            "Third paragraph",
            "continues on",
            "the last line.",
        ]
        nodes = [{"original": word, "node_id": str(i)} for i, word in enumerate(words)]
        lines = [
            {"bbox": [52 if i in (1, 4) else 40, 12 * i, 260, 12 * i + 10]}
            for i in range(len(words))
        ]
        item = dict(
            lines=lines,
            source_nodes=nodes,
            bbox=[40, 0, 260, 82],
            source_text=" ".join(words),
            layout_role="paragraph",
            item_id="p1-b1-g0",
        )
        parts = split_indented_body_item(item, 600)
        self.assertEqual(
            [p["source_text"] for p in parts],
            [words[0], " ".join(words[1:4]), " ".join(words[4:])],
        )
        self.assertEqual([n for part in parts for n in part["source_nodes"]], nodes)
        self.assertEqual(len({p["item_id"] for p in parts}), 3)
        self.assertEqual(parts[2]["bbox"], [40, 48, 260, 82])
        for override in (
            {"inline_math": [{"token": "{v1}"}]},
            {"layout_role": "caption"},
            {"source_text": "Normalized text."},
            {
                "lines": [
                    dict(line, bbox=[40, *line["bbox"][1:]]) if i == 4 else line
                    for i, line in enumerate(lines)
                ]
            },
        ):
            with self.subTest(override=override):
                original = dict(item, **override)
                self.assertEqual(split_indented_body_item(original, 600), [original])

    def test_single_internal_indent_requires_a_matching_paragraph_start(self):
        from pdf2zh.retain_backend import (
            first_body_indent_examples,
            split_indented_body_item,
        )

        words = ["A long", "opening", "ends.", "Next paragraph", "continues", "here."]
        lines = [
            {"bbox": [310 if i == 3 else 300, 12 * i, 530, 12 * i + 10]}
            for i in range(6)
        ]
        nodes = [{"original": word, "node_id": i} for i, word in enumerate(words)]
        item = dict(
            item_id="body",
            layout_role="paragraph",
            bbox=[300, 0, 530, 70],
            lines=lines,
            source_nodes=nodes,
            source_text=" ".join(words),
        )
        peer = dict(
            layout_role="paragraph",
            bbox=[40, 0, 270, 34],
            lines=[
                {"bbox": [50, 0, 270, 10]},
                {"bbox": [40, 12, 270, 22]},
                {"bbox": [40, 24, 100, 34]},
            ],
        )
        examples = first_body_indent_examples([item, peer], 600)
        parts = split_indented_body_item(item, 600, examples)
        self.assertEqual([p["item_id"] for p in parts], ["body", "body-l3"])
        self.assertEqual([n for p in parts for n in p["source_nodes"]], nodes)
        self.assertEqual(split_indented_body_item(item, 600), [item])
        self.assertEqual(
            split_indented_body_item(item, 600, [(230, 10, 10, 16)]), [item]
        )

    def test_parser_layout_cache_version_is_separate_from_translation_version(self):
        from pdf2zh.retain_backend import LAYOUT_CACHE_VERSION, PARSER_VERSION

        self.assertEqual(PARSER_VERSION, "local-layout-audit-14")
        self.assertEqual(LAYOUT_CACHE_VERSION, "local-layout-audit-29-peer-indents")

    def test_pdf_control_characters_are_removed_before_translation(self):
        from pdf2zh.retain_backend import _clean_pdf_controls

        self.assertEqual(_clean_pdf_controls("A\x07B\x00C\x7fD"), "A B C D")
        self.assertEqual(_clean_pdf_controls("A\tB\nC\rD"), "A\tB\nC\rD")

    def test_numbered_plate_after_references_keeps_legend_and_continuation(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((40, 60), "References")
            page.insert_text((40, 100), "[1] Doe et al. A paper about figures.")
            page = doc.new_page()
            page.insert_text(
                (40, 60), "Attention Visualizations", fontname="hebo", fontsize=14
            )
            page.insert_text((40, 150), "A plotted label")
            page.insert_text((40, 225), "Figure 3: Attention weights across layers.")
            page.insert_text((40, 245), "The red line marks the final layer.")
            page.insert_text((40, 310), "[2] Doe et al. Another source.")
            regions = [
                ("title", fitz.Rect(30, 40, 240, 65)),
                ("figure", fitz.Rect(30, 70, 350, 205)),
                ("figure_caption", fitz.Rect(30, 210, 380, 255)),
            ]
            with patch("pdf2zh.retain_backend._regions", side_effect=[[], regions]):
                pages, skipped = extract_local_items(doc, [0, 1])
        text = " ".join(item["source_text"] for item in pages[1])
        for part in ("Visualizations", "Figure 3", "red line"):
            self.assertIn(part, text)
        self.assertEqual(pages[1][0]["layout_role"], "heading")
        self.assertNotIn("plotted label", text)
        self.assertTrue(
            any(
                "Another source" in item["text"] and item["reason"] == "bibliography"
                for item in skipped
            )
        )

    def test_reference_pages_with_parenthesized_numbers_are_preserved(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text(
                (40, 50), "Background methods describe this study.", fontsize=9
            )
            page.insert_textbox(
                fitz.Rect(40, 80, 560, 220),
                "(1) Seeman, N. C. Nature 2003, 421, 427-431.\n"
                "(2) Chen, Q.; Liu, Y. Small 2024, 20, 2405231.\n"
                "(3) Lu, B.; Vecchioni, S. Biophys. J. 2022, 121, 4759-4765.",
                fontsize=9,
                fontname="helv",
            )
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                pages, skipped = extract_local_items(doc, [0])
        self.assertFalse(any("(1) Seeman" in item["source_text"] for item in pages[0]))
        self.assertTrue(
            any(
                entry["reason"] == "bibliography" and "(1) Seeman" in entry["text"]
                for entry in skipped
            )
        )

    def test_reference_block_with_surname_initials_is_preserved(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text(
                (40, 50), "A short discussion remains translatable.", fontsize=9
            )
            page.insert_textbox(
                fitz.Rect(40, 80, 560, 240),
                "308. Phillips AC, Boghaert ER, Vaidya KS, et al. Mol Cancer Ther. 2016;15:661-9.\n"
                "309. Lassman AB, Pugh SL, Wang TJC, et al. Neuro Oncol. 2023;25:339-50.\n"
                "310. Decary S, Berne PF, Nicolazzi C, et al. Clin Cancer Res. 2020;26:6589-99.",
                fontsize=9,
                fontname="helv",
            )
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                pages, skipped = extract_local_items(doc, [0])
        self.assertFalse(any("Phillips AC" in item["source_text"] for item in pages[0]))
        self.assertTrue(
            any(
                entry["reason"] == "bibliography" and "Phillips AC" in entry["text"]
                for entry in skipped
            )
        )

    def test_line_runs_split_before_union_mask_crosses_figure(self):
        lines = [
            {"bbox": [50, 240, 380, 252], "_protected_text": "First abstract line."},
            {"bbox": [50, 253, 382, 265], "_protected_text": "Second abstract line."},
            {
                "bbox": [50, 393, 555, 405],
                "_protected_text": "Continuation below figure.",
            },
            {"bbox": [50, 406, 555, 418], "_protected_text": "Final abstract line."},
        ]
        regions = [("figure", fitz.Rect(392, 237, 555, 374))]
        runs = split_lines_at_protected_mask_boundaries(lines, regions)
        self.assertEqual([len(run) for run in runs], [2, 2])
        for run in runs:
            box = fitz.Rect(run[0]["bbox"])
            for line in run[1:]:
                box |= fitz.Rect(line["bbox"])
            self.assertFalse(_has_unsafe_mask_overlap(box, regions))

    def test_source_line_join_preserves_numeric_identifier_and_compound_hyphens(self):
        self.assertEqual(join_source_lines("RP-\n3467"), "RP-3467")
        self.assertEqual(
            join_source_lines("dose-\nlimiting toxicities"), "dose-limiting toxicities"
        )
        self.assertEqual(join_source_lines("pro-\nvided"), "provided")

    def test_rectangular_mask_falls_back_instead_of_covering_wrapped_figure(self):
        item = {
            "item_id": "p1-b0-g0",
            "page_idx": 0,
            "bbox": [100, 100, 300, 300],
            "source_text": "The paragraph wraps around the author photograph.",
            "source_nodes": [
                {"node_id": "p1-b0-l0", "page": 1, "disposition": "translate"}
            ],
            "lines": [{"bbox": [100, 100, 180, 110]}, {"bbox": [100, 290, 180, 300]}],
        }
        kept, preserved = preserve_rectangular_mask_overlaps(
            [item], [("figure", fitz.Rect(200, 190, 250, 240))], 1
        )
        self.assertEqual(kept, [])
        self.assertEqual(preserved[0]["reason"], "unsafe_rectangular_mask_overlap")
        self.assertEqual(preserved[0]["source_nodes"][0]["disposition"], "preserve")
        self.assertEqual(preserved[0]["overlap_bbox"], [200.0, 190.0, 250.0, 240.0])

    def test_rectangular_mask_padding_preserves_nearby_standalone_formula(self):
        item = {
            "item_id": "p1-b0-g0",
            "bbox": [100, 100, 200, 120],
            "source_text": "The adjacent paragraph.",
            "source_nodes": [{"node_id": "p1-b0-l0", "disposition": "translate"}],
        }
        kept, preserved = preserve_rectangular_mask_overlaps(
            [item], [("isolate_formula", fitz.Rect(201, 100, 205, 110))], 1
        )
        self.assertEqual(kept, [])
        self.assertEqual(preserved[0]["protected_region_type"], "isolate_formula")
        self.assertEqual(preserved[0]["source_nodes"][0]["disposition"], "preserve")

    def test_renderer_padding_is_included_when_mask_nearly_touches_figure(self):
        item = {
            "item_id": "p1-b0-g0",
            "bbox": [100, 100, 200, 120],
            "source_text": "A prose line",
            "source_nodes": [{"node_id": "p1-b0-l0"}],
        }
        kept, preserved = preserve_rectangular_mask_overlaps(
            [item], [("figure", fitz.Rect(200.5, 100, 220, 140))], 1
        )
        self.assertEqual(kept, [])
        self.assertEqual(preserved[0]["mask_bbox"], [98.5, 99.0, 201.5, 121.0])
        self.assertAlmostEqual(fitz.Rect(preserved[0]["overlap_bbox"]).width, 1.0)

    def test_background_page_uses_pinned_larger_mask_padding(self):
        item = {
            "item_id": "p1-b0-g0",
            "bbox": [100, 100, 200, 120],
            "source_text": "A prose line",
            "source_nodes": [{"node_id": "p1-b0-l0"}],
        }
        region = ("table", fitz.Rect(100, 121.5, 220, 160))
        regular_kept, regular_preserved = preserve_rectangular_mask_overlaps(
            [item], [region], 1
        )
        image_kept, image_preserved = preserve_rectangular_mask_overlaps(
            [item], [region], 1, image_page=True
        )
        self.assertEqual(len(regular_kept), 1)
        self.assertEqual(regular_preserved, [])
        self.assertEqual(image_kept, [])
        self.assertEqual(image_preserved[0]["mask_bbox"], [97.5, 94.0, 202.5, 123.0])

    def test_background_page_detection_uses_inclusive_75_percent_coverage(self):
        class Page:
            rect = fitz.Rect(0, 0, 100, 100)

            def __init__(self, image_rect, fail=False):
                self.image_rect = image_rect
                self.fail = fail

            def get_images(self, full=True):
                return [(42,)]

            def get_image_rects(self, xref):
                if self.fail:
                    raise RuntimeError("geometry unavailable")
                return [self.image_rect]

        self.assertTrue(
            _page_has_large_background_image(Page(fitz.Rect(0, 0, 75, 100)))
        )
        self.assertFalse(
            _page_has_large_background_image(Page(fitz.Rect(0, 0, 74.9, 100)))
        )
        self.assertTrue(
            _page_has_large_background_image(Page(fitz.Rect(0, 0, 1, 1), fail=True))
        )

    def test_rectangular_mask_overlap_area_threshold_is_strictly_greater_than_half_point(
        self,
    ):
        item = {
            "item_id": "p1-b0-g0",
            "bbox": [100, 100, 200, 120],
            "source_text": "A prose line",
            "source_nodes": [{"node_id": "p1-b0-l0"}],
        }
        at_threshold = preserve_rectangular_mask_overlaps(
            [item], [("figure", fitz.Rect(201, 100, 201.5, 101))], 1
        )
        above_threshold = preserve_rectangular_mask_overlaps(
            [item], [("figure", fitz.Rect(201, 100, 201.5, 101.02))], 1
        )
        self.assertEqual(len(at_threshold[0]), 1)
        self.assertEqual(at_threshold[1], [])
        self.assertEqual(above_threshold[0], [])
        overlap = fitz.Rect(above_threshold[1][0]["overlap_bbox"])
        self.assertAlmostEqual(overlap.width * overlap.height, 0.51, places=4)

    def test_author_name_line_inside_mixed_block_is_kept_literal_and_separate(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_textbox(
                fitz.Rect(60, 680, 500, 745),
                "The researcher studies interactions and develops new methods.\nAndrew M. Beekman",
                fontsize=9,
                fontname="helv",
            )
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                items, skipped = extract_local_items(doc, [0])
        self.assertEqual(len(items[0]), 1)
        self.assertIn("researcher studies", items[0][0]["source_text"])
        self.assertNotIn("Beekman", items[0][0]["source_text"])
        self.assertTrue(
            any(
                s["reason"] == "author_names" and "Beekman" in s["text"]
                for s in skipped
            )
        )

    def test_plain_comma_delimited_author_list_is_preserved(self):
        from pdf2zh.retain_backend import metadata_reason

        text = "Shan He, Yiyu Chen, Huiting Lian, Xuegong Cao, Bin Liu, * and Xiaofeng Wei *"
        self.assertEqual(
            metadata_reason(text, [50, 152, 560, 166], fitz.Rect(0, 0, 607, 800)),
            "author_names",
        )
        self.assertEqual(
            metadata_reason(
                "The assay, however, remained stable and produced reliable measurements.",
                [50, 152, 560, 180],
                fitz.Rect(0, 0, 607, 800),
            ),
            "",
        )

    def test_publisher_date_without_colon_is_preserved(self):
        from pdf2zh.retain_backend import metadata_reason

        page = fitz.Rect(0, 0, 600, 800)
        for text in (
            "Received 20th May 2024",
            "Revised 26 March 2026",
            "Accepted 16 July 2026",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    metadata_reason(text, [45, 278, 122, 298], page), "publisher_dates"
                )

    def test_top_article_type_kicker_is_preserved_as_publisher_matter(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text((50, 80), "TUTORIAL REVIEW", fontsize=14, fontname="helv")
            page.insert_text((500, 80), "OPEN", fontsize=14, fontname="helv")
            page.insert_text(
                (50, 180),
                "This review discusses peptide interactions.",
                fontsize=10,
                fontname="helv",
            )
            with patch("pdf2zh.retain_backend._regions", return_value=[]):
                items, skipped = extract_local_items(doc, [0])
        self.assertFalse(any("TUTORIAL REVIEW" in i["source_text"] for i in items[0]))
        self.assertFalse(any(i["source_text"] == "OPEN" for i in items[0]))
        self.assertTrue(
            any(
                s["reason"] == "publisher_header" and "TUTORIAL REVIEW" in s["text"]
                for s in skipped
            )
        )
        self.assertTrue(
            any(
                s["reason"] == "publisher_header" and "OPEN" in s["text"]
                for s in skipped
            )
        )
        from pdf2zh.retain_backend import metadata_reason

        self.assertEqual(
            metadata_reason(
                "OPEN", fitz.Rect(500, 65, 540, 84), fitz.Rect(0, 0, 600, 800)
            ),
            "publisher_header",
        )

    def test_crossmark_button_label_is_preserved_only_with_matching_link(self):
        from pdf2zh.retain_backend import extract_local_items, metadata_reason

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "crossmark.pdf"
            with fitz.open() as output:
                page = output.new_page(width=600, height=800)
                page.insert_text((50, 80), "Check for updates", fontsize=8)
                page.insert_text(
                    (50, 120),
                    "This article describes a method and its results.",
                    fontsize=10,
                )
                page.insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(48, 68, 150, 86),
                        "uri": "http://crossmark.crossref.org/dialog/?doi=10.1000/example&domain=pdf",
                    }
                )
                page = output.new_page(width=600, height=800)
                page.insert_text((50, 80), "Check for updates", fontsize=8)
                page.insert_text(
                    (50, 120),
                    "This article describes a method and its results.",
                    fontsize=10,
                )
                output.save(source)

            with (
                fitz.open(source) as doc,
                patch("pdf2zh.retain_backend._regions", return_value=[]),
            ):
                pages, skipped = extract_local_items(doc, [0, 1])

        self.assertFalse(
            any("Check for updates" in item["source_text"] for item in pages[0])
        )
        self.assertTrue(
            any("Check for updates" in item["source_text"] for item in pages[1])
        )
        self.assertTrue(
            any(
                entry["reason"] == "publisher_link_label"
                and entry["text"] == "Check for updates"
                for entry in skipped
            )
        )
        self.assertEqual(
            metadata_reason(
                "Check for updates",
                fitz.Rect(50, 70, 140, 82),
                fitz.Rect(0, 0, 600, 800),
            ),
            "",
        )
        self.assertEqual(
            metadata_reason(
                "Check for updates",
                fitz.Rect(50, 70, 140, 82),
                fitz.Rect(0, 0, 600, 800),
                links=[
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(50, 70, 140, 82),
                        "uri": "http://[",
                    }
                ],
            ),
            "",
        )

    def test_mixed_pdf_block_splits_and_styles_section_headings(self):
        def line(text, y, size=8.0, font="Body-Regular", flags=4):
            return {
                "bbox": [40, y, 360, y + size],
                "dir": (1, 0),
                "spans": [
                    {
                        "text": text,
                        "bbox": [40, y, 360, y + size],
                        "size": size,
                        "font": font,
                        "flags": flags,
                    }
                ],
            }

        lines = [
            line("The cells were grown in culture for three days.", 40),
            line("Methods", 60, 10.7, "Heading-Bold", 20),
            line("Materials", 75, 8.7, "Heading-Medium"),
            line("Chemicals were purchased from the supplier.", 89),
            line("All experiments used independent cultures.", 102),
        ]
        groups = _split_heading_groups(lines, lines)
        self.assertEqual(
            [(role, level) for _, role, level, _ in groups],
            [("paragraph", None), ("heading", 1), ("heading", 2), ("paragraph", None)],
        )
        self.assertEqual(
            ["".join(s["text"] for s in l["spans"]) for l in groups[1][0]], ["Methods"]
        )
        self.assertEqual(
            ["".join(s["text"] for s in l["spans"]) for l in groups[2][0]],
            ["Materials"],
        )

    def test_wrapped_subheading_stays_together_but_body_does_not(self):
        def line(text, y, size, font):
            return {
                "bbox": [40, y, 360, y + size],
                "dir": (1, 0),
                "spans": [
                    {
                        "text": text,
                        "bbox": [40, y, 360, y + size],
                        "size": size,
                        "font": font,
                        "flags": 4,
                    }
                ],
            }

        lines = [
            line("Long title for an experimental section", 40, 8.7, "Heading-Medium"),
            line("continues on its second source line", 51, 8.7, "Heading-Medium"),
            line("The experiment was performed as described.", 64, 8.2, "Body-Regular"),
            line("Three independent samples were included.", 75, 8.2, "Body-Regular"),
            line("The data were analysed with a fixed model.", 86, 8.2, "Body-Regular"),
        ]
        groups = _split_heading_groups(lines, lines)
        self.assertEqual(groups[0][1:3], ("heading", 2))
        self.assertEqual(len(groups[0][0]), 2)
        self.assertEqual(groups[1][1], "paragraph")
        self.assertEqual(len(groups[1][0]), 3)

    def test_numbered_heading_is_recognized_without_classifying_running_footer(self):
        from pdf2zh.retain_backend import _heading_candidate

        def line(text, size=8.0, font="Body-Regular", flags=4):
            return {
                "bbox": [40, 40, 350, 52],
                "spans": [{"text": text, "size": size, "font": font, "flags": flags}],
            }

        context = [
            line("1. Introduction", 13.9, "Heading-Regular"),
            line("Body text with several words.", 8.0),
            line("More body text across this section.", 8.0),
            line("Additional sentence continues here.", 8.0),
        ]
        self.assertEqual(
            _heading_candidate(context[0], context, context[0]["spans"][0]["text"])[
                "heading_level"
            ],
            1,
        )
        footer = "1684 | Chem. Soc. Rev., 2025, 54, 1684–1698"
        self.assertIsNone(_heading_candidate(line(footer), context, footer))
        self.assertIsNone(
            _heading_candidate(line("Andrew M. Beekman"), context, "Andrew M. Beekman")
        )
        self.assertIsNone(
            _heading_candidate(
                line("Solid phase peptide synthesis approaches. Although"),
                context,
                "Solid phase peptide synthesis approaches. Although",
            )
        )
        self.assertIsNone(_heading_candidate(line("Fig. 2"), context, "Fig. 2"))
        self.assertIsNone(_heading_candidate(line("results"), context, "results"))
        self.assertIsNotNone(
            _heading_candidate(line("Results", 8.0, "Heading-Bold"), context, "Results")
        )
        self.assertIsNone(
            _heading_candidate(
                line("REVIEW ARTICLE OPEN"), context, "REVIEW ARTICLE OPEN"
            )
        )
        supplementary = "Supplementary information The online version contains supplementary material"
        self.assertIsNone(
            _heading_candidate(line(supplementary), context, supplementary)
        )
        scientific = "WEE1, PKMYT1, CDKs and PLK1 inhibitors"
        self.assertIsNotNone(
            _heading_candidate(
                line(scientific, 9.0, "Heading-Bold", 20), context, scientific
            )
        )
        subsection = "2. Selection of an initial peptide"
        self.assertEqual(
            _heading_candidate(
                line(subsection, 13.9, "Heading-Regular"), context, subsection
            )["heading_level"],
            1,
        )
        list_item = "1. Proven methods"
        self.assertIsNone(_heading_candidate(line(list_item), context, list_item))

    def test_caption_lines_are_not_reclassified_as_section_headings(self):
        line = {
            "bbox": [40, 40, 360, 56],
            "spans": [
                {
                    "text": "Methods for observing cell growth",
                    "size": 11.0,
                    "font": "Heading-Bold",
                    "flags": 20,
                }
            ],
        }
        groups = _split_heading_groups([line], [line], caption=True)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][1], "paragraph")


if __name__ == "__main__":
    unittest.main()


class PrefetchTests(unittest.TestCase):
    def test_prefetches_one_paper_ahead_without_translation(self):
        from pdf2zh.retain_backend import LayoutPrefetch

        calls = []

        def prepare(source, pages, cancel):
            calls.append(source.name)
            return (source.name, pages)

        with patch("pdf2zh.retain_backend.prepare_local_document", side_effect=prepare):
            p = LayoutPrefetch(["first.pdf", "second.pdf"], [0], None)
            try:
                self.assertEqual(p.consume("first.pdf"), ("first.pdf", [0]))
                self.assertEqual(p.consume("second.pdf"), ("second.pdf", [0]))
            finally:
                p.close()
        self.assertEqual(calls, ["first.pdf", "second.pdf"])

    def test_next_paper_parse_failure_does_not_fail_current_paper(self):
        from pdf2zh.retain_backend import LayoutPrefetch

        def prepare(source, pages, cancel):
            if source.name == "bad.pdf":
                raise ValueError("scan needs OCR")
            return source.name

        with patch("pdf2zh.retain_backend.prepare_local_document", side_effect=prepare):
            p = LayoutPrefetch(["first.pdf", "bad.pdf"], None, None)
            try:
                self.assertEqual(p.consume("first.pdf"), "first.pdf")
                with self.assertRaisesRegex(ValueError, "OCR"):
                    p.consume("bad.pdf")
            finally:
                p.close()


class CheckpointTests(unittest.TestCase):
    def test_direct_cache_resume_corruption_and_model_option_invalidation(self):
        import json
        from pdf2zh.retain_backend import translate_retain

        calls = []

        class Translator:
            def __init__(self, lang_in, lang_out, model, envs, **kw):
                self.model = envs["MODEL"]
                self.options = {"seed": envs["SEED"]}

            def add_cache_impact_parameters(self, *a):
                pass

            def translate(self, text):
                calls.append(text)
                from pdf2zh.retain_quality import TOKEN

                return "细胞在" + TOKEN.findall(text)[0] + "后仍然存活。"

        def render(spec, out, cancel):
            for name in ["mono", "dual"]:
                with fitz.open() as d:
                    d.new_page().insert_text((40, 40), "Valid PDF")
                    d.save(spec[name])
            (out / "retain-work").mkdir(exist_ok=True)
            (out / "retain-work/render-quality.json").write_text(
                '{"pages":[],"unresolved_placeholders":0}'
            )
            (out / "quality-report.json").write_text(
                json.dumps(
                    {"hard_failure": False, "export_status": "rules_pass", "pages": []}
                )
            )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "paper.pdf"
            with fitz.open() as d:
                d.new_page().insert_text((50, 80), "The cells survived after 24 hours.")
                d.save(source)
            with (
                patch(
                    "pdf2zh.retain_backend.runtime_paths",
                    return_value=fake_renderer_paths(root),
                ),
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch("pdf2zh.retain_backend._run_renderer", side_effect=render),
            ):
                args = {
                    "envs": {"MODEL": "one", "SEED": 42},
                    "lang_in": "en",
                    "lang_out": "zh",
                }
                translate_retain(source, root / "first", Translator, **args)
                translate_retain(source, root / "second", Translator, **args)
                self.assertEqual(len(calls), 1)
                self.assertEqual(
                    json.loads((root / "second/retain-report.json").read_text())[
                        "cache"
                    ]["translation_hits"],
                    1,
                )
                record = next((root / "cache/direct-translations").rglob("*.json"))
                data = json.loads(record.read_text())
                data["translated_text"] = "被篡改的译文。"
                record.write_text(json.dumps(data))
                # Corrupt both paragraph and reusable chunk records, so inference is required.
                for chunk_record in (root / "cache/direct-chunks").rglob("*.json"):
                    chunk_data = json.loads(chunk_record.read_text())
                    chunk_data["target"] = "被篡改的译文。"
                    chunk_record.write_text(json.dumps(chunk_data))
                translate_retain(source, root / "third", Translator, **args)
                self.assertEqual(len(calls), 2)
                args["envs"]["SEED"] = 99
                translate_retain(source, root / "fourth", Translator, **args)
                self.assertEqual(len(calls), 3)
                layout = next((root / "cache/layouts").glob("*.json"))
                data = json.loads(layout.read_text())
                data["items"] = {}
                layout.write_text(json.dumps(data))
                with patch(
                    "pdf2zh.retain_backend.extract_local_items",
                    wraps=extract_local_items,
                ) as parser:
                    translate_retain(source, root / "fifth", Translator, **args)
                    self.assertEqual(parser.call_count, 1)


class MultiPageLayoutCacheTests(unittest.TestCase):
    def test_twelve_page_layout_survives_json_roundtrip(self):
        from pdf2zh.retain_backend import prepare_local_document

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "twelve.pdf"
            with fitz.open() as d:
                for i in range(12):
                    d.new_page().insert_text((40, 80), f"This is scientific page {i}.")
                d.save(source)
            with (
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]) as model,
            ):
                first = prepare_local_document(source)
                second = prepare_local_document(source)
                self.assertEqual(model.call_count, 12)
                self.assertFalse(first[4])
                self.assertTrue(second[4])
                self.assertEqual(len(second[2]), 12)
                self.assertIn("page 10", second[2][10][0]["source_text"])

    def test_ollama_explicit_unload_in_finally_releases_model(self):
        import json
        import os
        from pdf2zh.retain_backend import translate_retain

        class OllamaTranslator:
            model = "custom-ollama-model"

            def __init__(self, *args, **kwargs):
                self.envs = kwargs.get("envs") or {}
                self.options = {}

            def add_cache_impact_parameters(self, *a, **k):
                pass

            def translate(self, text):
                from pdf2zh.retain_quality import TOKEN

                return "细胞在" + TOKEN.findall(text)[0] + "后存活。"

        def render(spec, out, cancel):
            for name in ["mono", "dual"]:
                with fitz.open() as d:
                    d.new_page().insert_text((40, 40), "Valid PDF")
                    d.save(spec[name])
            (out / "retain-work").mkdir(exist_ok=True)
            (out / "retain-work/render-quality.json").write_text(
                '{"pages":[],"unresolved_placeholders":0}'
            )
            (out / "quality-report.json").write_text(
                json.dumps(
                    {"hard_failure": False, "export_status": "rules_pass", "pages": []}
                )
            )

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "paper.pdf"
            with fitz.open() as d:
                d.new_page().insert_text((50, 80), "The cells survived after 24 hours.")
                d.save(source)
            post_calls = []

            def fake_post(url, json=None, timeout=None):
                post_calls.append((url, json))
                from unittest.mock import MagicMock

                resp = MagicMock()
                resp.raise_for_status.return_value = None
                return resp

            with (
                patch(
                    "pdf2zh.retain_backend.runtime_paths",
                    return_value=fake_renderer_paths(root),
                ),
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch("pdf2zh.retain_backend._run_renderer", side_effect=render),
                patch("requests.post", side_effect=fake_post),
                patch("requests.get") as get,
                patch.dict(
                    os.environ,
                    {
                        "PDF2ZH_RETAIN_MANAGED_OLLAMA_HOST": "http://localhost:11434",
                    },
                ),
            ):
                get.return_value.json.return_value = {"models": []}
                args = {
                    "envs": {
                        "OLLAMA_HOST": "http://localhost:11434",
                        "OLLAMA_MODEL": "custom-ollama-model",
                    },
                    "lang_in": "en",
                    "lang_out": "zh",
                }
                translate_retain(source, root / "out", OllamaTranslator, **args)
            self.assertTrue(
                any(
                    call[0] == "http://localhost:11434/api/generate"
                    and call[1].get("keep_alive") == 0
                    for call in post_calls
                )
            )
