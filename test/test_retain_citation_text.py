"""Focused tests for RetainPDF author-year render-only spacing."""

import unittest

import fitz

from pdf2zh.retain_citation_text import (
    keep_linked_authors_together,
    linked_author_year_pairs,
)


class RetainCitationTextTests(unittest.TestCase):
    def _source(self, *, wrapped=True, different_actions=False, duplicate=False):
        with fitz.open() as original:
            original.new_page(width=300, height=400)
            original.new_page(width=300, height=400)
            page = original[0]
            if wrapped:
                page.insert_text((35, 60), "(Example et al.,")
                page.insert_text((35, 72), "2020), body text")
            else:
                page.insert_text((35, 60), "(Example et al., 2020), body text")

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
            if duplicate:
                page.insert_text((35, 110), "(Example et al.,")
                page.insert_text((35, 122), "2020), repeated citation")
                (second_author,) = page.search_for(
                    "Example et al.", clip=fitz.Rect(30, 95, 290, 130)
                )
                (second_year,) = page.search_for(
                    "2020", clip=fitz.Rect(30, 95, 290, 130)
                )
                for bounds in (second_author, second_year):
                    page.insert_link(
                        {
                            "kind": fitz.LINK_GOTO,
                            "from": bounds,
                            "page": 1,
                            "to": fitz.Point(12, 34),
                        }
                    )
            original[1].insert_text((12, 34), "Example, T.")
            data = original.tobytes()
        source = fitz.open(stream=data, filetype="pdf")
        self.addCleanup(source.close)
        return source

    def test_returns_marker_and_native_annotation_geometry_for_shared_action(self):
        source = self._source()
        pair = linked_author_year_pairs(source[0], wrapped_only=True)[
            "Exampleetal.2020"
        ]

        self.assertTrue(pair["wrapped"])
        self.assertEqual(
            pair["author"]["action"],
            pair["year"]["action"],
        )
        self.assertNotEqual(pair["author"]["xref"], pair["year"]["xref"])
        for part in (pair["author"], pair["year"]):
            self.assertIsInstance(part["glyph_rect"], fitz.Rect)
            self.assertIsInstance(part["annotation_rect"], fitz.Rect)
            self.assertEqual(len(part["native_rect"]), 4)

    def test_can_include_same_line_author_year_pair(self):
        source = self._source(wrapped=False)

        all_pairs = linked_author_year_pairs(source[0])
        wrapped_pairs = linked_author_year_pairs(source[0], wrapped_only=True)

        self.assertIn("Exampleetal.2020", all_pairs)
        self.assertFalse(all_pairs["Exampleetal.2020"]["wrapped"])
        self.assertNotIn("Exampleetal.2020", wrapped_pairs)

    def test_rejects_different_actions_for_author_and_year(self):
        source = self._source(different_actions=True)

        self.assertNotIn(
            "Exampleetal.2020",
            linked_author_year_pairs(source[0], wrapped_only=True),
        )

    def test_rejects_ambiguous_duplicate_citation_identity(self):
        source = self._source(duplicate=True)

        self.assertNotIn(
            "Exampleetal.2020",
            linked_author_year_pairs(source[0], wrapped_only=True),
        )

    def test_adds_nonbreaking_spaces_only_to_unique_render_copy(self):
        source = self._source()
        source_item = {
            "source_text": "Nearby wording (Example et al., 2020), then more prose.",
            "translated_text": "译文 (Example et al., 2020), 后续正文。",
            "bbox": [1, 2, 3, 4],
        }
        unrelated = {"source_text": "No citation.", "translated_text": "无引文。"}
        items = [source_item, unrelated]

        copied = keep_linked_authors_together(source[0], items)

        self.assertIsNot(copied, items)
        self.assertIsNot(copied[0], source_item)
        self.assertEqual(copied[0]["source_text"], source_item["source_text"])
        self.assertEqual(
            copied[0]["translated_text"],
            "译文 (Example\u00a0et\u00a0al., 2020), 后续正文。",
        )
        self.assertEqual(
            source_item["translated_text"], "译文 (Example et al., 2020), 后续正文。"
        )
        self.assertEqual(copied[1], unrelated)

    def test_leaves_repeated_or_missing_render_match_untouched(self):
        source = self._source()
        repeated = {
            "source_text": "(Example et al., 2020), source.",
            "translated_text": "(Example et al., 2020); (Example et al., 2020).",
        }
        missing = {
            "source_text": "(Example et al., 2020), source.",
            "translated_text": "译文，没有可对应的引文。",
        }

        self.assertEqual(
            keep_linked_authors_together(source[0], [repeated])[0], repeated
        )
        self.assertEqual(keep_linked_authors_together(source[0], [missing])[0], missing)


if __name__ == "__main__":
    unittest.main()
