"""Exercise safe citation relocation across native RetainPDF layers."""

from pathlib import Path
import shutil
import tempfile
import unittest

import fitz
import pikepdf

from pdf2zh.pdf_destinations import LocalDestinations
from pdf2zh.pdf_navigation import _native_link_regions
from pdf2zh.retain_citation_links import repair_retain_citations
from pdf2zh.retain_text_cleanup import cleanup_covered_source_text


class RetainCitationLinksTests(unittest.TestCase):
    def _build_author_year_fixture(
        self, root: Path, *, covered: bool, multi_stream: bool = False
    ):
        source_path = root / "source.pdf"
        mono_path = root / "mono.pdf"
        overlay_path = root / "overlay.pdf"
        before_path = root / "before.pdf"
        author, year = "Sample-Writer et al.", "2015"
        with fitz.open() as source:
            source.new_page(width=300, height=400)
            source.new_page(width=300, height=400)
            source[0].insert_text((30, 60), f"{author} ({year}) began this work.")
            source[0].insert_text((30, 105), "Keep this original paragraph.")
            source[0].clean_contents()
            source[1].insert_text((32, 80), "Sample-Writer, J.")
            for marker in (author, year):
                (rect,) = source[0].search_for(marker)
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "page": 1,
                        "from": rect,
                        "to": fitz.Point(32, 80),
                    }
                )
            source.save(source_path)

        if multi_stream:
            with pikepdf.open(source_path) as pdf:
                page = pdf.pages[0]
                original = page.Contents
                second = pdf.make_stream(
                    b"BT /Helv 11 Tf 1 0 0 1 30 250 Tm (Second stream kept intact.) Tj ET"
                )
                page["/Contents"] = pikepdf.Array([original, second])
                staged = source_path.with_suffix(".multi.pdf")
                pdf.save(staged)
            staged.replace(source_path)

        with fitz.open() as overlay:
            page = overlay.new_page(width=300, height=400)
            page.insert_text((83, 87), f"{author} ({year}) translated this work.")
            overlay.save(overlay_path)
            with fitz.open(source_path) as mono:
                page = mono[0]
                claimed_cover = fitz.Rect(25, 41, 270, 70)
                white = claimed_cover if covered else fitz.Rect(25, 41, 60, 70)
                page.draw_rect(white, color=None, fill=(1, 1, 1), overlay=True)
                page.show_pdf_page(page.rect, overlay, 0)
                mono.save(mono_path)
        shutil.copyfile(mono_path, before_path)
        return (
            source_path,
            mono_path,
            overlay_path,
            before_path,
            claimed_cover,
            author,
            year,
        )

    def test_retain_moves_only_visually_covered_linked_citation(self):
        for covered in (True, False):
            with self.subTest(covered=covered), tempfile.TemporaryDirectory() as folder:
                (
                    source_path,
                    mono_path,
                    overlay_path,
                    before_path,
                    claimed_cover,
                    author,
                    year,
                ) = self._build_author_year_fixture(Path(folder), covered=covered)

                bound_streams = {}
                cleanup_covered_source_text(
                    source_path,
                    mono_path,
                    {0: []},
                    {0: [claimed_cover]},
                    bound_streams=bound_streams,
                )
                result = repair_retain_citations(
                    source_path,
                    mono_path,
                    {0: (overlay_path, 0)},
                    bound_streams,
                    {0: [claimed_cover]},
                )

                with fitz.open(source_path) as source, fitz.open(mono_path) as mono:
                    source_actions = LocalDestinations(source)
                    mono_actions = LocalDestinations(mono)
                    source_links = list(_native_link_regions(source[0]))
                    mono_links = list(_native_link_regions(mono[0]))
                    self.assertEqual(len(mono_links), 2)
                    self.assertEqual(len(source_links), 2)
                    for (old, _, _), (new, _, _) in zip(
                        source_links, mono_links, strict=True
                    ):
                        self.assertEqual(
                            source_actions.link(old), mono_actions.link(new)
                        )

                    if covered:
                        self.assertEqual(result["moved"], 2)
                        for marker, (_, rect, _) in zip(
                            (author, year), mono_links, strict=True
                        ):
                            (visible,) = mono[0].search_for(marker)
                            for a, b in zip(rect, visible, strict=True):
                                self.assertAlmostEqual(a, b, delta=0.001)
                    else:
                        self.assertEqual(result["moved"], 0)
                        self.assertEqual(
                            [link[1] for link in mono_links],
                            [link[1] for link in source_links],
                        )

                    with fitz.open(before_path) as before:
                        for scale in (1, 2, 3):
                            matrix = fitz.Matrix(scale, scale)
                            self.assertEqual(
                                before[0].get_pixmap(matrix=matrix).digest,
                                mono[0].get_pixmap(matrix=matrix).digest,
                            )

    def test_retain_relocates_links_after_ocg_attested_cleanup(self):
        for covered in (True, False):
            with self.subTest(covered=covered), tempfile.TemporaryDirectory() as folder:
                (
                    source_path,
                    mono_path,
                    overlay_path,
                    before_path,
                    claimed_cover,
                    author,
                    year,
                ) = self._build_author_year_fixture(Path(folder), covered=covered)

                with fitz.open(source_path) as source:
                    line_rect = fitz.Rect(25, 45, 265, 68)
                    cleanup_item = {
                        "source_text": f"{author} ({year}) began this work.",
                        "translated_text": f"{author} ({year}) translated this work.",
                        "bbox": list(line_rect),
                        "lines": [{"bbox": list(line_rect), "spans": []}],
                        "inline_math": [],
                    }
                    self.assertGreater(len(source[0].get_text()), 0)

                bound_streams = {}
                cleanup_report = cleanup_covered_source_text(
                    source_path,
                    mono_path,
                    {0: [cleanup_item]},
                    {0: [claimed_cover]},
                    renderer_masks_attested=True,
                    bound_streams=bound_streams,
                )
                result = repair_retain_citations(
                    source_path,
                    mono_path,
                    {0: (overlay_path, 0)},
                    bound_streams,
                    {0: [claimed_cover]},
                )

                with fitz.open(source_path) as source, fitz.open(mono_path) as mono:
                    source_links = list(_native_link_regions(source[0]))
                    mono_links = list(_native_link_regions(mono[0]))
                    if covered:
                        self.assertEqual(cleanup_report["changed_pages"], [0])
                        self.assertEqual(result, {"moved": 2, "skipped_pages": {}})
                        self.assertNotIn("began this work", mono[0].get_text())
                        for marker, (_, rect, _) in zip(
                            (author, year), mono_links, strict=True
                        ):
                            (visible,) = mono[0].search_for(marker)
                            for a, b in zip(rect, visible, strict=True):
                                self.assertAlmostEqual(a, b, delta=0.001)
                    else:
                        self.assertEqual(cleanup_report["changed_pages"], [])
                        self.assertEqual(result["moved"], 0)
                        self.assertEqual(
                            [link[1] for link in mono_links],
                            [link[1] for link in source_links],
                        )
                    with fitz.open(before_path) as before:
                        for scale in (1, 2, 3):
                            matrix = fitz.Matrix(scale, scale)
                            self.assertEqual(
                                before[0].get_pixmap(matrix=matrix).digest,
                                mono[0].get_pixmap(matrix=matrix).digest,
                            )

    def test_retain_relocates_citations_across_multiple_source_streams(self):
        with tempfile.TemporaryDirectory() as folder:
            (
                source_path,
                mono_path,
                overlay_path,
                before_path,
                claimed_cover,
                author,
                year,
            ) = self._build_author_year_fixture(
                Path(folder), covered=True, multi_stream=True
            )

            bound_streams = {}
            cleanup_covered_source_text(
                source_path,
                mono_path,
                {0: []},
                {0: [claimed_cover]},
                bound_streams=bound_streams,
            )
            self.assertEqual(bound_streams[0], (1, 2))
            result = repair_retain_citations(
                source_path,
                mono_path,
                {0: (overlay_path, 0)},
                bound_streams,
                {0: [claimed_cover]},
            )
            self.assertEqual(result, {"moved": 2, "skipped_pages": {}})
            with fitz.open(mono_path) as mono, fitz.open(before_path) as before:
                self.assertIn("Second stream kept intact.", mono[0].get_text())
                mono_links = list(_native_link_regions(mono[0]))
                for marker, (_, rect, _) in zip(
                    (author, year), mono_links, strict=True
                ):
                    (visible,) = mono[0].search_for(marker)
                    for a, b in zip(rect, visible, strict=True):
                        self.assertAlmostEqual(a, b, delta=0.001)
                for scale in (1, 2, 3):
                    matrix = fitz.Matrix(scale, scale)
                    self.assertEqual(
                        before[0].get_pixmap(matrix=matrix).digest,
                        mono[0].get_pixmap(matrix=matrix).digest,
                    )

    def test_retain_relocates_unique_bracket_citations_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source_path = root / "source.pdf"
            mono_path = root / "mono.pdf"
            overlay_path = root / "overlay.pdf"
            before_path = root / "before.pdf"

            with fitz.open() as source:
                source.new_page(width=360, height=420)
                source.new_page(width=360, height=420)
                p0, p1 = source[0], source[1]
                p0.insert_text((30, 60), "See [12] for details.")
                p0.insert_text((30, 84), "Read [Ref-Key] for context.")
                p0.insert_text((30, 110), "Repeated [99] and [99] stay untouched.")
                p0.insert_text((30, 155), "Uncovered [5] stays untouched.")
                p1.insert_text((32, 80), "[12] Reference")
                p1.insert_text((32, 110), "[Ref-Key] Spec")
                p1.insert_text((32, 140), "[99] Dup")
                p1.insert_text((32, 170), "[5] Uncovered")

                for idx, marker in enumerate(("[12]", "[Ref-Key]", "[5]")):
                    (rect,) = p0.search_for(marker)
                    p0.insert_link(
                        {
                            "kind": fitz.LINK_GOTO,
                            "page": 1,
                            "from": rect,
                            "to": fitz.Point(32, 80 + idx * 30),
                        }
                    )
                for rect in p0.search_for("[99]"):
                    p0.insert_link(
                        {
                            "kind": fitz.LINK_GOTO,
                            "page": 1,
                            "from": rect,
                            "to": fitz.Point(32, 140),
                        }
                    )
                source.save(source_path)

            with fitz.open() as overlay:
                opage = overlay.new_page(width=360, height=420)
                opage.insert_text((65, 92), "See [12] and [Ref-Key] plus [99] [99].")
                overlay.save(overlay_path)
                with fitz.open(source_path) as mono:
                    page = mono[0]
                    cover = fitz.Rect(25, 42, 300, 127)
                    page.draw_rect(cover, color=None, fill=(1, 1, 1), overlay=True)
                    page.show_pdf_page(page.rect, overlay, 0)
                    mono.save(mono_path)
            shutil.copyfile(mono_path, before_path)

            bound_streams = {}
            cleanup_covered_source_text(
                source_path,
                mono_path,
                {0: []},
                {0: [cover]},
                bound_streams=bound_streams,
            )
            self.assertGreater(len(bound_streams[0]), 1)
            result = repair_retain_citations(
                source_path,
                mono_path,
                {0: (overlay_path, 0)},
                bound_streams,
                {0: [cover]},
            )
            self.assertEqual(result, {"moved": 2, "skipped_pages": {}})

            with fitz.open(source_path) as source, fitz.open(mono_path) as mono:
                source_links = list(_native_link_regions(source[0]))
                mono_links = list(_native_link_regions(mono[0]))
                self.assertEqual(len(mono_links), len(source_links))
                for marker in ("[12]", "[Ref-Key]"):
                    (visible,) = mono[0].search_for(
                        marker, clip=fitz.Rect(25, 75, 320, 105)
                    )
                    self.assertTrue(
                        any(
                            all(abs(a - b) <= 0.001 for a, b in zip(rect, visible))
                            for _, rect, _ in mono_links
                        ),
                        marker,
                    )
                # Uncovered [5] and duplicate [99] keep exact original positions.
                (uncovered_src,) = source[0].search_for("[5]")
                self.assertTrue(
                    any(
                        all(abs(a - b) <= 0.01 for a, b in zip(rect, uncovered_src))
                        for _, rect, _ in mono_links
                    )
                )
                for dup_src in source[0].search_for("[99]"):
                    self.assertTrue(
                        any(
                            all(abs(a - b) <= 0.01 for a, b in zip(rect, dup_src))
                            for _, rect, _ in mono_links
                        )
                    )
                with fitz.open(before_path) as before:
                    for scale in (1, 2, 3):
                        matrix = fitz.Matrix(scale, scale)
                        self.assertEqual(
                            before[0].get_pixmap(matrix=matrix).digest,
                            mono[0].get_pixmap(matrix=matrix).digest,
                        )


if __name__ == "__main__":
    unittest.main()
