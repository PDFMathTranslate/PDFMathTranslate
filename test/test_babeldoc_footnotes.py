"""Render a real PDF separator and verify changes stay above its footnote."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import fitz

from pdf2zh.babeldoc_footnotes import restore_footnote_separators


class FootnoteSeparatorTests(unittest.TestCase):
    def _page(self, text, *, marker_y=257, rule=False, collision=False):
        doc = fitz.open()
        page = doc.new_page(width=240, height=300)
        page.insert_text((35, marker_y), "4", fontsize=6)
        page.insert_text((39, marker_y + 3), text, fontsize=9)
        if rule:
            page.draw_line((30, 250), (125, 250), width=0.398)
        if collision:
            page.draw_line((60, 249), (70, 251), width=1)
        return doc

    def test_stationary_marker_restores_rule_without_moving_translated_prose(self):
        with (
            TemporaryDirectory() as temp,
            self._page("Original", rule=True) as source,
            self._page("Translation") as target,
        ):
            path = Path(temp) / "source.pdf"
            source.save(path)
            with restore_footnote_separators(
                path, target, [SimpleNamespace(page_number=0)]
            ) as fixed:
                self.assertEqual(fixed[0].get_text(), target[0].get_text())
                for scale in (1, 2, 3):
                    clip = fitz.Rect(27, 248, 128, 252)
                    matrix = fitz.Matrix(scale, scale)
                    self.assertEqual(
                        source[0].get_pixmap(matrix=matrix, clip=clip).digest,
                        fixed[0].get_pixmap(matrix=matrix, clip=clip).digest,
                    )

    def test_moved_marker_or_existing_ink_leaves_target_unchanged(self):
        with TemporaryDirectory() as temp, self._page("Original", rule=True) as source:
            path = Path(temp) / "source.pdf"
            source.save(path)
            for options in ({"marker_y": 239}, {"collision": True}, {"rule": True}):
                with (
                    self.subTest(options=options),
                    self._page("Translation", **options) as target,
                ):
                    self.assertIsNone(
                        restore_footnote_separators(
                            path, target, [SimpleNamespace(page_number=0)]
                        )
                    )

    def test_missing_title_underline_requires_a_stationary_framed_title(self):
        def title_doc(word, *, y=60, underline=False, top_bar=True):
            doc = fitz.open()
            page = doc.new_page(width=240, height=300)
            x = (240 - fitz.get_text_length(word, fontsize=16)) / 2
            page.insert_text((x, y), word, fontsize=16)
            if top_bar:
                page.draw_rect((30, 30, 210, 33), color=None, fill=(0, 0, 0))
            if underline:
                page.draw_line((30, 76), (210, 76), width=1)
            return doc

        pages = [SimpleNamespace(page_number=0)]
        with (
            TemporaryDirectory() as temp,
            title_doc("Original", underline=True) as source,
        ):
            path = Path(temp) / "source.pdf"
            source.save(path)
            with (
                title_doc("Translation") as target,
                restore_footnote_separators(path, target, pages) as restored,
            ):
                clip = fitz.Rect(29, 74, 211, 78)
                for scale in (1, 2, 3):
                    opts = dict(matrix=fitz.Matrix(scale, scale), clip=clip)
                    self.assertEqual(
                        source[0].get_pixmap(**opts).digest,
                        restored[0].get_pixmap(**opts).digest,
                    )
            with title_doc("Translation", y=85) as moved:
                self.assertIsNone(restore_footnote_separators(path, moved, pages))
            with (
                title_doc("Original", underline=True, top_bar=False) as one_rule,
                title_doc("Translation") as target,
            ):
                lone = Path(temp) / "lone.pdf"
                one_rule.save(lone)
                self.assertIsNone(restore_footnote_separators(lone, target, pages))
