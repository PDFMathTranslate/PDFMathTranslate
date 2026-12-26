import unittest
from dataclasses import replace
from types import SimpleNamespace

import fitz

from pdf2zh.numbered_rows import NumberedRow, native_pdf_rows, numbered_ranges
from pdf2zh.retain_numbered_rows import source_numbered_rows, typst_rows
from pdf2zh.babeldoc_numbered_rows import typeset_list


class NumberedRowTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            NumberedRow("1. First", 10, 10, 80, 20, 17, 8),
            NumberedRow("2. Second", 10, 22, 80, 32, 29, 8),
        ]

    def test_native_sequence_splits_only_at_verified_translation_markers(self):
        text = "1. 数值为 2.75。2. 第二项。"
        spans = numbered_ranges(self.rows, text)
        self.assertEqual(
            [text[a:b] for a, b in spans], ["1. 数值为 2.75。", "2. 第二项。"]
        )
        for bad in [
            "1. 第一项。3. 第三项。",
            "1. 第一项。2. 第二项。2. 重复。",
            "前言：1. 一。2. 二。",
            "1. 一。2. ",
        ]:
            self.assertIsNone(numbered_ranges(self.rows, bad))

    def test_source_rows_must_be_separate_and_aligned(self):
        for bad in [dict(left=18), dict(top=18), dict(size=12), dict(text="Note")]:
            rows = [self.rows[0], replace(self.rows[1], **bad)]
            self.assertIsNone(numbered_ranges(rows, "1. A 2. B"))

    def test_colored_panel_with_a_crossing_rule_keeps_its_layout(self):
        with fitz.open() as doc:
            page = doc.new_page(width=160, height=120)
            color = (0.8, 0.8, 0.8)
            page.draw_rect((5, 5, 152, 100), color=None, fill=color)
            page.draw_rect((8, 35, 147, 40), color=color, fill=color)
            lines = ["1. First item", "2. Second item"]
            for line, baseline in zip(lines, (35, 58)):
                page.insert_text((18, baseline), line)
            self.assertEqual(len(native_pdf_rows(page, lines, 18)), 2)
            page.draw_line((22, 53), (60, 53), color=(0, 0, 0))
            self.assertIsNone(native_pdf_rows(page, lines, 18))

    def test_heading_anchors_only_to_its_adjacent_numbered_rows(self):
        with fitz.open() as doc:
            page = doc.new_page(width=250, height=140)
            for y, text in [
                (25, "Overview"),
                (55, "Key points"),
                (72, "1. First"),
                (89, "2. Second"),
            ]:
                page.insert_text(
                    (18, y), text, fontname="hebo" if text == "Key points" else "helv"
                )
            lines = [
                l for b in page.get_text("dict", flags=0)["blocks"] for l in b["lines"]
            ]

            def item(key, role, native, target):
                return dict(
                    item_id=key,
                    layout_role=role,
                    source_text=" ".join(l["spans"][0]["text"] for l in native),
                    translated_text=target,
                    bbox=native[0]["bbox"],
                    lines=[
                        dict(spans=[dict(content=l["spans"][0]["text"])])
                        for l in native
                    ],
                )

            items = [
                item("a", "heading", lines[:1], "概览"),
                item("b", "heading", lines[1:2], "要点"),
                item("c", "paragraph", lines[2:], "1. 第一条。2. 第二条。"),
            ]
            plans = source_numbered_rows(page, items)
            self.assertEqual(set(plans), {"b", "c"})
            self.assertEqual(plans["b"][0][0].weight, "bold")

    def test_babel_rejects_wrapped_row_without_replacing_the_paragraph(self):
        paragraph = SimpleNamespace(pdf_paragraph_composition=["original"], scale=0.9)
        units = [SimpleNamespace(unicode=c, font_size=8) for c in "1. A 2. B"]
        engine = SimpleNamespace(_layout_typesetting_units=lambda *args: ([], False))
        self.assertFalse(
            typeset_list(
                engine, paragraph, None, units, (self.rows, fitz.Matrix(1, -1))
            )
        )
        self.assertEqual(paragraph.pdf_paragraph_composition, ["original"])
        self.assertEqual(paragraph.scale, 0.9)

    def test_unavailable_bold_font_keeps_original_heading_and_units(self):
        row = replace(self.rows[0], text="Key points", weight="bold")
        paragraph = SimpleNamespace(pdf_paragraph_composition=["original"], scale=1)
        regular = SimpleNamespace(is_bold=False, font_id="serif-regular")
        unit = SimpleNamespace(
            unicode="字", font_size=8, font=regular, original_font=SimpleNamespace()
        )
        mapper = SimpleNamespace(map_in_type=lambda *args: None)
        engine = SimpleNamespace(font_mapper=mapper)
        self.assertFalse(
            typeset_list(engine, paragraph, None, [unit], ([row], fitz.Matrix(1, -1)))
        )
        self.assertIs(unit.font, regular)
        self.assertEqual(paragraph.pdf_paragraph_composition, ["original"])

    def test_width_fallback_retains_original_placement_and_literal_text(self):
        original = "  place(top + left, dx: 3pt, dy: 4pt, original_body)\n"
        plan = list(zip(self.rows, ['1. A "quote"', "2. B"]))
        code = typst_rows(plan, original, lambda s: s.replace('"', '\\"'))
        self.assertIn(original, code)
        self.assertIn("measure(pdfm_item_0).width <= 70.000000pt", code)
        self.assertIn(r"1. A \"quote\"", code)
