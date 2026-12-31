import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import fitz

from pdf2zh.numbered_rows import native_pdf_rows
from pdf2zh.body_rows import (
    body_ranges,
    can_break_body_line,
    indented_body_rows,
    regular_body_rows,
)


class BodyRowTests(unittest.TestCase):
    def test_rows_must_share_column_and_pitch(self):
        rows = [(12, 0, 80, 9), (0, 12, 80, 21), (0, 24, 60, 33)]
        self.assertTrue(regular_body_rows(rows))
        for last in (None, (12, 24, 60, 33), (0, 18, 60, 27), (0, 45, 60, 54)):
            self.assertFalse(regular_body_rows([*rows[:2], last]))

    def test_flush_paragraph_requires_a_shared_right_edge_before_the_last_line(self):
        rows = [(10, 0, 110, 9), (10, 12, 110, 21), (10, 24, 60, 33)]
        self.assertTrue(regular_body_rows(rows))
        self.assertFalse(indented_body_rows(rows))
        self.assertFalse(regular_body_rows([rows[0], (10, 12, 76, 21), rows[2]]))

    def test_two_line_body_requires_matching_column_and_pitch_on_the_page(self):
        from pdf2zh.body_rows import body_column_examples

        with fitz.open() as doc:
            page = doc.new_page(width=240, height=200)
            for i in range(3):
                page.insert_text((20, 24 + 14 * i), "Regular column", fontsize=10)
            boxes = [
                line["bbox"]
                for b in page.get_text("dict", flags=0)["blocks"]
                for line in b["lines"]
            ]
            examples = body_column_examples(page)
            self.assertFalse(regular_body_rows(boxes[:2]))
            self.assertTrue(regular_body_rows(boxes[:2], examples))
            x0, y0, x1, y1 = boxes[1]
            self.assertFalse(
                regular_body_rows([boxes[0], (x0, y0 + 3, x1, y1 + 3)], examples)
            )
            self.assertFalse(
                regular_body_rows(
                    [(x + 20, y, z + 20, h) for x, y, z, h in boxes[:2]], examples
                )
            )

    def test_measured_closing_marks_can_fit_with_the_quantity_on_the_last_line(self):
        text = "本文测量实时变化平均用时3.5 天）。"
        widths = [5 if c.isascii() else 10 for c in text]
        rows = [SimpleNamespace(left=0, right=w, size=10) for w in (70, 70, 46)]
        compressed = body_ranges(
            rows, text, widths, compressions=[0] * (len(text) - 1) + [4]
        )
        self.assertEqual(text[slice(*compressed[-1])], "3.5 天）。")
        ordinary = body_ranges(rows, text, widths)
        self.assertEqual(text[slice(*ordinary[-1])], "天）。")

    def test_punctuation_compaction_uses_available_glyph_ink(self):
        from pdf2zh.babeldoc_body_rows import (
            _glyph_ink_interval,
            _punctuation_compressions,
        )

        font = fitz.Font("china-s")
        units = [
            SimpleNamespace(
                unicode=c,
                font=font,
                font_size=10,
                width=font.text_length(c, fontsize=10),
            )
            for c in "天）。"
        ]
        capacities = _punctuation_compressions(units)
        self.assertEqual(capacities[:2], [0, 0])
        self.assertGreater(capacities[2], 0)
        self.assertLessEqual(capacities[2], 5)
        ink_right = _glyph_ink_interval(units[1])[1] * 10
        self.assertGreater(units[1].width - capacities[2], ink_right)

    def test_unsuccessful_compaction_retries_ordinary_body_breaks(self):
        from unittest.mock import patch
        from pdf2zh import babeldoc_body_rows as layout

        units = [
            SimpleNamespace(formular=None, unicode=c, width=10, font_size=10)
            for c in "甲）。"
        ]
        plan = ([SimpleNamespace(size=10)], None)
        with (
            patch.object(layout, "_punctuation_compressions", return_value=[0, 0, 3]),
            patch.object(layout, "body_ranges", return_value=[(0, 3)]),
            patch.object(layout, "_place_rows", side_effect=[False, True]) as place,
        ):
            self.assertTrue(layout.typeset_body_rows(None, None, None, units, plan))
        self.assertEqual(
            [c.kwargs["compress"] for c in place.call_args_list], [True, False]
        )

    def test_long_paragraph_preserves_every_row_and_character(self):
        text = "甲乙" * 310
        boxes = [(0, 12 * i, 200, 12 * i + 10) for i in range(31)]
        self.assertTrue(regular_body_rows(boxes))
        rows = [SimpleNamespace(left=0, right=200, size=10) for _ in boxes]
        ranges = body_ranges(rows, text, [10] * len(text))
        self.assertEqual(ranges, [(i, i + 20) for i in range(0, 620, 20)])

    def test_breaks_allocate_enough_text_to_reach_every_source_endpoint(self):
        from pdf2zh.body_rows import justification_limit

        rows = [SimpleNamespace(left=0, right=w, size=8) for w in (90, 100, 100, 70)]
        text = "这段文字用于逐行验证每行两端的位置以及最后一行在原稿中的终点。"
        spans = body_ranges(rows, text, [8] * len(text))
        self.assertIsNotNone(spans)
        for row, (start, end) in zip(rows, spans):
            part = text[start:end]
            self.assertLessEqual(len(part) * 8, row.right)
            self.assertGreaterEqual(
                len(part) * 8 + justification_limit(part, 8), row.right
            )

    def test_sparse_rows_keep_enough_clusters_for_a_punctuated_last_line(self):
        from pdf2zh.body_rows import justification_limit

        text = "甲乙丙丁戊己庚辛壬癸子的文字。"
        rows = [SimpleNamespace(left=0, right=w, size=10) for w in (70, 86, 62)]
        spans = body_ranges(rows, text, [10] * len(text))
        self.assertIsNotNone(spans)
        for row, (start, end) in zip(rows, spans):
            part = text[start:end]
            slack = row.right - len(part) * row.size
            gaps = sum(can_break_body_line(part, i) for i in range(1, len(part)))
            self.assertLessEqual(slack, justification_limit(part, row.size))
            self.assertLessEqual(justification_limit(part, row.size), gaps * row.size)

    def test_no_break_inside_scientific_names_numbers_or_combining_marks(self):
        for run in (
            "Fo\ufffcrster",
            "Förster",
            "Fe\u0301rmi",
            "FRET",
            "3.25",
            "25%",
            "p-value",
        ):
            self.assertFalse(
                any(can_break_body_line(run, i) for i in range(1, len(run))), run
            )
        for fragment in ("（乙", "文，", "文）", "（ 乙", "5\u00a0g", "β\u2011X"):
            self.assertFalse(can_break_body_line(fragment, len(fragment) - 1))
        self.assertTrue(can_break_body_line("中文", 1))

    def test_sparse_line_keeps_identifier_shaped_and_shares_excess_only_between_han(
        self,
    ):
        from pdf2zh.babeldoc_body_rows import _justify_row
        from pdf2zh.retain_numbered_rows import _sparse_parts

        code = r"AB\C2/34"
        text = "甲乙" + code + "丙丁"
        parts = _sparse_parts(text, lambda s: s)
        self.assertIn(f'("{code}", false)', parts)
        self.assertIsNone(_sparse_parts(code, lambda s: s))
        groups = [
            [SimpleNamespace(box=SimpleNamespace(x=i * 10, x2=(i + 1) * 10))]
            for i in range(len(text))
        ]
        # Four legal seams take 10 pt each. Only the two Han-to-Han seams
        # can take the remaining 6 pt needed to reach the source edge.
        right = len(text) * 10 + 46
        _justify_row(groups, text, right, 10, [0] * len(text))
        self.assertAlmostEqual(groups[-1][0].box.x2, right)
        gaps = [b[0].box.x - a[0].box.x2 for a, b in zip(groups, groups[1:])]
        self.assertEqual(gaps, [13, 10] + [0] * (len(code) - 1) + [10, 13])

    def test_numeric_commas_are_neither_line_breaks_nor_justification_slots(self):
        from pdf2zh.body_rows import justification_limit

        for value in ("100,000", "1,00,000.50", "12:59", "0,25%"):
            self.assertFalse(
                any(can_break_body_line(value, i) for i in range(1, len(value))), value
            )
            self.assertEqual(justification_limit(value, 10), 0)
        self.assertTrue(can_break_body_line("结束,下一步", 3))

    def test_breaks_keep_content_order_and_stay_within_source_widths(self):
        rows = [SimpleNamespace(left=10, right=110)] * 3
        text = "按顺序检查这些数值，再复查全文中的全部数据。"
        spans = body_ranges(rows, text, [10] * len(text))
        self.assertIsNotNone(spans)
        parts = [text[a:b] for a, b in spans]
        self.assertEqual("".join(parts), text)
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(len(p) * 10 <= 100 for p in parts))
        self.assertFalse(any(p.startswith(("。", "，")) for p in parts))
        self.assertIsNone(body_ranges(rows, "文A" + "B" * 18, [10] * 20))

    def test_retain_uses_render_font_for_mixed_numeric_last_line(self):
        from pdf2zh.retain_numbered_rows import source_body_rows

        with fitz.open() as doc:
            page = doc.new_page(width=200, height=120)
            for i, word in enumerate(("First line 123", "First line 456", "0000000.")):
                page.insert_text((20, 30 + i * 15), word, fontname="helv", fontsize=10)
            lines = [
                line
                for block in page.get_text("dict", flags=0)["blocks"]
                for line in block["lines"]
            ]
            item = dict(
                item_id="p1",
                layout_role="paragraph",
                translated_text="开始测量每种情况(3.5天)。",
                lines=[
                    dict(
                        bbox=line["bbox"], spans=[{"content": line["spans"][0]["text"]}]
                    )
                    for line in lines
                ],
            )
            with_font = source_body_rows(page, [item], fitz.Font("china-s"))["p1"]
            self.assertEqual(with_font[-1][1], "(3.5天)。")
            self.assertEqual("".join(t for _, t in with_font), item["translated_text"])
            self.assertIn("p1", source_body_rows(page, [item]))

    def test_verified_native_baseline_survives_source_dehyphenation(self):
        from pdf2zh.retain_baseline import source_anchors

        with fitz.open() as doc:
            page = doc.new_page(width=200, height=120)
            words = ["Clear high-resolu-", "tion in this image", "under light."]
            for i, word in enumerate(words):
                page.insert_text((32 if i == 0 else 20, 30 + i * 14), word, fontsize=10)
            lines = [
                line
                for block in page.get_text("dict", flags=0)["blocks"]
                for line in block["lines"]
            ]
            boxes = [line["bbox"] for line in lines]
            rows = native_pdf_rows(page, words, 32, body_boxes=boxes)
            self.assertIsNotNone(rows)
            bounds = fitz.Rect(boxes[0])
            for box in boxes[1:]:
                bounds |= box
            item = dict(
                item_id="p",
                layout_role="paragraph",
                lines=lines,
                bbox=list(bounds),
                source_text="Clear high-resolution in this image under light.",
                translated_text="光照下图像清晰。",
            )
            self.assertEqual(source_anchors(page, [item]), {})
            plan = list(zip(rows, ["光照", "下图", "像清晰。"]))
            anchors = source_anchors(page, [item], numbered_plans={"p": plan})
            self.assertEqual(anchors["p"][1], 30)

    def test_babel_uses_native_rows_when_ink_height_varies(self):
        from pdf2zh.babeldoc_body_rows import attach_body_rows

        with TemporaryDirectory() as directory, fitz.open() as doc:
            page = doc.new_page(width=200, height=140)
            words = ["Equal row width", "Equal row width", "End."]
            for index, word in enumerate(words):
                page.insert_text((25, 30 + index * 12), word, fontsize=9)
            lines = [
                line
                for block in page.get_text("dict", flags=0)["blocks"]
                for line in block["lines"]
            ]
            il_boxes, compositions = [], []
            for i, line in enumerate(lines):
                box = fitz.Rect(line["bbox"])
                box.y0 += 2 if i == 2 else -1
                il_boxes.append(tuple(box))
                pdf_box = box * ~page.transformation_matrix
                glyph = SimpleNamespace(char_unicode=words[i])
                il = SimpleNamespace(
                    box=SimpleNamespace(
                        x=pdf_box.x0, y=pdf_box.y0, x2=pdf_box.x1, y2=pdf_box.y1
                    ),
                    pdf_character=[glyph],
                )
                compositions.append(SimpleNamespace(pdf_line=il))
            self.assertFalse(regular_body_rows(il_boxes))
            paragraph = SimpleNamespace(
                layout_label="text", pdf_paragraph_composition=compositions
            )
            source = Path(directory) / "source.pdf"
            doc.save(source)
            attach_body_rows(
                SimpleNamespace(page_number=0, pdf_paragraph=[paragraph]), source
            )
            rows, _ = paragraph._pdfmath_body_rows
            self.assertEqual([r.baseline for r in rows], [30, 42, 54])

    def test_native_body_rows_accept_black_text_and_preserve_colored_text(self):
        words = ["First line", "Next line", "Last line"]
        for color in [(0, 0, 0), (0, 0, 1)]:
            with self.subTest(color=color), fitz.open() as doc:
                page = doc.new_page(width=200, height=140)
                for x, y, word in zip((32, 20, 20), (30, 45, 60), words):
                    page.insert_text((x, y), word, fontsize=10, color=color)
                boxes = [
                    l["bbox"]
                    for b in page.get_text("dict", flags=0)["blocks"]
                    for l in b["lines"]
                ]
                rows = native_pdf_rows(page, words, 32, body_boxes=boxes)
                if color == (0, 0, 0):
                    self.assertEqual([r.baseline for r in rows], [30, 45, 60])
                    self.assertTrue(rows[-1].justify)
                else:
                    self.assertIsNone(rows)
