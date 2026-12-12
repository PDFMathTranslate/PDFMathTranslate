"""Validate that copied local citation actions follow reflowed text."""

import unittest

import fitz

from pdf2zh.babeldoc_citation_links import restore_inline_citation_links
from pdf2zh.pdf_destinations import LocalDestinations
from pdf2zh.pdf_navigation import _native_link_regions, copy_side_by_side_links


class CitationLinkTests(unittest.TestCase):
    def _documents(self, duplicate=False):
        with fitz.open() as original:
            original.new_page(width=300, height=400)
            original.new_page(width=300, height=400)
            page = original[0]
            page.insert_text((35, 60), "ABC [Ref123] DEF")
            (hotspot,) = page.search_for("[Ref123]")
            page.insert_link(
                {
                    "kind": fitz.LINK_GOTO,
                    "from": hotspot,
                    "page": 1,
                    "to": fitz.Point(12, 34),
                }
            )
            original[1].insert_text((12, 34), "[Ref123] Reference")
            source_data = original.tobytes()
        source = fitz.open(stream=source_data, filetype="pdf")
        translated = fitz.open(stream=source_data, filetype="pdf")
        self.addCleanup(source.close)
        self.addCleanup(translated.close)

        xref, rect, _ = next(_native_link_regions(source[0]))
        for doc in (source, translated):
            _, native = doc.xref_get_key(xref, "Rect")
            x0, y0, x1, y1 = native[1:-1].split()
            doc.xref_set_key(
                xref, "QuadPoints", f"[{x0} {y1} {x1} {y1} {x1} {y0} {x0} {y0}]"
            )

        page = translated[0]
        for content in page.get_contents():
            translated.update_stream(content, b"")
        page.insert_text((48, 60), "Different body wording without the reference.")
        page.insert_text((100, 100), "[Ref123] remains visible.")
        if duplicate:
            page.insert_text((100, 125), "Another [Ref123].")
        return source, translated, rect

    def _author_year_documents(self, different_actions=False):
        with fitz.open() as original:
            original.new_page(width=300, height=400)
            original.new_page(width=300, height=400)
            page = original[0]
            page.insert_text((35, 60), "(Example et al.,")
            page.insert_text((35, 72), "2020), body text")
            (author,) = page.search_for("Example et al.")
            (year,) = page.search_for("2020")
            for index, bounds in enumerate((author, year)):
                page.insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": bounds,
                        "page": 1,
                        "to": fitz.Point(12 + (index if different_actions else 0), 34),
                    }
                )
            original[1].insert_text((12, 34), "Example, T.")
            source_data = original.tobytes()
        source = fitz.open(stream=source_data, filetype="pdf")
        translated = fitz.open(stream=source_data, filetype="pdf")
        self.addCleanup(source.close)
        self.addCleanup(translated.close)

        page = translated[0]
        for content in page.get_contents():
            translated.update_stream(content, b"")
        page.insert_text((85, 140), "(Example et al., 2020), body text")
        return source, translated

    def _alias_documents(self, alias, *, alias_style=None):
        key = "[Ref123]"
        with fitz.open() as original:
            original.new_page(width=300, height=400)
            original.new_page(width=300, height=400)
            page = original[0]
            page.insert_text((35, 60), f"{alias} {key}")
            (alias_box,) = page.search_for(alias)
            (key_box,) = page.search_for(key)
            for bounds in (alias_box, key_box):
                page.insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": bounds,
                        "page": 1,
                        "to": fitz.Point(12, 34),
                    }
                )
            original[1].insert_text((12, 34), "[Ref123] Reference")
            source_data = original.tobytes()
        source = fitz.open(stream=source_data, filetype="pdf")
        translated = fitz.open(stream=source_data, filetype="pdf")
        self.addCleanup(source.close)
        self.addCleanup(translated.close)

        page = translated[0]
        for content in page.get_contents():
            translated.update_stream(content, b"")
        page.insert_text((85, 140), alias, **(alias_style or {}))
        key_x = 85 + fitz.get_text_length(f"{alias} ", fontsize=11)
        page.insert_text((key_x, 140), f"{key}.")
        return source, translated, key

    def test_repositions_rect_and_quadrilateral_before_bilingual_composition(self):
        source, translated, original_rect = self._documents()
        (original_action,) = [
            LocalDestinations(source).link(xref)
            for xref, _, _ in _native_link_regions(source[0])
        ]
        self.assertEqual(restore_inline_citation_links(source, translated, range(2)), 1)

        [(xref, rect, quads)] = list(_native_link_regions(translated[0]))
        (expected,) = translated[0].search_for("[Ref123]")
        for actual, coordinate in zip(rect, expected):
            self.assertAlmostEqual(actual, coordinate, places=3)
        self.assertEqual(quads, ((rect.tl, rect.tr, rect.br, rect.bl),))
        self.assertEqual(LocalDestinations(translated).link(xref), original_action)

        with fitz.open() as dual:
            for _ in range(2):
                dual.new_page(width=600, height=400)
            copy_side_by_side_links(source, translated, dual)
            with fitz.open(stream=dual.tobytes(), filetype="pdf") as reopened:
                left, right = sorted(
                    reopened[0].get_links(), key=lambda link: link["from"].x0
                )
                self.assertEqual(left["from"], original_rect)
                self.assertEqual(right["from"], rect + (300, 0, 300, 0))
                self.assertEqual((right["page"], right["to"]), (1, fitz.Point(312, 34)))

    def test_only_retires_adjacent_translated_alias_without_artwork(self):
        adjacent = fitz.Rect(35, 48, 58, 63)
        distant = fitz.Rect(38, 270, 140, 285)
        for appearance, removed in (
            (None, True),
            (b"q Q", True),
            (b"0 0 3 2 re f", False),
        ):
            with self.subTest(appearance=appearance):
                source, translated, _ = self._documents()
                for doc in (source, translated):
                    page = doc[0]
                    page.insert_text((40, 282), "Different mention")
                    for bounds in (adjacent, distant):
                        page.insert_link(
                            {
                                "kind": fitz.LINK_GOTO,
                                "from": bounds,
                                "page": 1,
                                "to": fitz.Point(12, 34),
                            }
                        )
                    doc.reload_page(page)
                    if appearance is not None:
                        alias = next(
                            xref
                            for xref, rect, _ in _native_link_regions(doc[0])
                            if rect == adjacent
                        )
                        stream = doc.get_new_xref()
                        doc.update_object(
                            stream,
                            "<< /Type /XObject /Subtype /Form /BBox [0 0 23 15] >>",
                        )
                        doc.update_stream(stream, appearance)
                        doc.xref_set_key(alias, "AP", f"<< /N {stream} 0 R >>")
                self.assertEqual(
                    restore_inline_citation_links(source, translated, range(2)), 1
                )
                self.assertEqual(len(list(_native_link_regions(source[0]))), 3)
                translated_rects = [
                    rect for _, rect, _ in _native_link_regions(translated[0])
                ]
                self.assertEqual(len(translated_rects), 2 if removed else 3)
                self.assertIn(distant, translated_rects)
                self.assertEqual(adjacent in translated_rects, not removed)

    def test_refuses_ambiguous_repeated_key(self):
        source, translated, original_rect = self._documents(duplicate=True)
        self.assertEqual(restore_inline_citation_links(source, translated, range(2)), 0)
        [(_, rect, _)] = list(_native_link_regions(translated[0]))
        self.assertEqual(rect, original_rect)

    def test_refuses_irregular_quadrilateral(self):
        source, translated, original_rect = self._documents()
        xref, rect, _ = next(_native_link_regions(translated[0]))
        _, native = translated.xref_get_key(xref, "Rect")
        x0, y0, x1, y1 = native[1:-1].split()
        translated.xref_set_key(
            xref, "QuadPoints", f"[{float(x0) + 1} {y1} {x1} {y1} {x1} {y0} {x0} {y0}]"
        )
        self.assertEqual(restore_inline_citation_links(source, translated, range(2)), 0)
        [(_, rect, _)] = list(_native_link_regions(translated[0]))
        self.assertEqual(rect, original_rect)

    def test_repositions_wrapped_author_year_link_fragments(self):
        source, translated = self._author_year_documents()
        original_actions = {
            xref: LocalDestinations(source).link(xref)
            for xref, _, _ in _native_link_regions(source[0])
        }
        self.assertEqual(restore_inline_citation_links(source, translated, range(2)), 2)

        actual_links = sorted(
            _native_link_regions(translated[0]),
            key=lambda link: link[1].x0,
        )
        actual = [rect for _, rect, _ in actual_links]
        self.assertEqual(
            {
                xref: LocalDestinations(translated).link(xref)
                for xref, _, _ in actual_links
            },
            original_actions,
        )
        (expected_author,) = translated[0].search_for("Example et al.")
        (expected_year,) = translated[0].search_for("2020")
        for found, wanted in zip(actual, (expected_author, expected_year)):
            for actual_coordinate, expected_coordinate in zip(found, wanted):
                self.assertAlmostEqual(actual_coordinate, expected_coordinate, places=3)

    def test_refuses_wrapped_author_year_fragments_with_different_actions(self):
        source, translated = self._author_year_documents(different_actions=True)
        before = {xref: rect for xref, rect, _ in _native_link_regions(translated[0])}
        self.assertEqual(restore_inline_citation_links(source, translated, range(2)), 0)
        self.assertEqual(
            {xref: rect for xref, rect, _ in _native_link_regions(translated[0])},
            before,
        )

    def test_repositions_unique_text_alias_before_relocated_key(self):
        for alias in ("Avian Carriers", "incompleteness theorem"):
            with self.subTest(alias=alias):
                source, translated, key = self._alias_documents(alias)
                original_actions = {
                    xref: LocalDestinations(source).link(xref)
                    for xref, _, _ in _native_link_regions(source[0])
                }
                self.assertEqual(
                    restore_inline_citation_links(source, translated, range(2)), 2
                )

                actual_links = sorted(
                    _native_link_regions(translated[0]), key=lambda link: link[1].x0
                )
                self.assertEqual(len(actual_links), 2)
                (expected_alias,) = translated[0].search_for(alias)
                (expected_key,) = translated[0].search_for(key)
                for (_, found, _), wanted in zip(
                    actual_links, (expected_alias, expected_key)
                ):
                    for actual_coordinate, expected_coordinate in zip(found, wanted):
                        self.assertAlmostEqual(
                            actual_coordinate, expected_coordinate, places=3
                        )
                self.assertEqual(
                    {
                        xref: LocalDestinations(translated).link(xref)
                        for xref, _, _ in actual_links
                    },
                    original_actions,
                )

    def test_does_not_relocate_alias_onto_invisible_text(self):
        for style in (
            {"render_mode": 3},
            {"fill_opacity": 0},
            {"fill": (1, 1, 1)},
        ):
            with self.subTest(style=style):
                source, translated, key = self._alias_documents(
                    "Avian Carriers", alias_style=style
                )
                self.assertEqual(
                    restore_inline_citation_links(source, translated, range(2)), 1
                )
                ((_, rect, _),) = _native_link_regions(translated[0])
                (visible_key,) = translated[0].search_for(key)
                for actual_coordinate, expected_coordinate in zip(rect, visible_key):
                    self.assertAlmostEqual(
                        actual_coordinate, expected_coordinate, places=3
                    )
