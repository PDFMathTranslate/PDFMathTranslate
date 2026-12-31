import unittest

from pdf2zh.retain_flow_anchor import (
    column_indent_examples,
    native_first_line_indent,
    restore_paragraph_source_positions,
)


class ParagraphAnchorTests(unittest.TestCase):
    def paragraph(self):
        return {
            "item": {
                "layout_role": "paragraph",
                "item_id": "block",
                "bbox": [100, 60, 350, 360],
                "lines": [
                    {"bbox": [100, 60 + 12 * i, 350, 69 + 12 * i]} for i in range(25)
                ],
            },
            "inner_bbox": [106, 76, 344, 344],
            "cover_bbox": [100, 60, 350, 360],
        }

    def apply(self, items, obstacles):
        return restore_paragraph_source_positions(
            items, page_width=600, page_height=800, obstacles=obstacles
        )

    def test_move_preserves_height_and_ignores_its_own_source_ink(self):
        block = self.paragraph()
        original_lines = [line["bbox"] for line in block["item"]["lines"]]
        self.assertEqual(self.apply([block], original_lines), ["block"])
        self.assertEqual(block["inner_bbox"], [106, 60, 344, 328])
        self.assertEqual(block["cover_bbox"], [100, 60, 350, 360])

    def test_short_multiline_text_with_a_clear_inset_moves_without_resizing(self):
        block = self.paragraph()
        block["item"]["lines"] = block["item"]["lines"][:4]
        block["item"]["bbox"][3] = 105
        block["inner_bbox"] = [106, 64, 344, 104]
        self.assertEqual(self.apply([block], []), ["block"])
        self.assertEqual(block["inner_bbox"], [106, 60, 344, 100])

    def test_preserved_rule_inside_cover_or_neighbor_blocks_the_move(self):
        for obstacles, others in [
            ([(140, 74, 280, 75)], []),
            ([], [{"item": {}, "inner_bbox": [80, 51, 128, 64]}]),
        ]:
            with self.subTest(obstacles=obstacles):
                block = self.paragraph()
                self.assertEqual(self.apply([block, *others], obstacles), [])
                self.assertEqual(block["inner_bbox"], [106, 76, 344, 344])

    def test_flush_first_row_keeps_its_column_edge_when_later_rows_indent(self):
        block = self.paragraph()
        block["item"]["lines"][8]["bbox"][0] += 12
        self.assertEqual(self.apply([block], []), ["block"])
        self.assertEqual(block["inner_bbox"], [100, 60, 338, 328])

    def test_preserved_ink_in_left_strip_blocks_only_horizontal_motion(self):
        block = self.paragraph()
        block["item"]["lines"][8]["bbox"][0] += 12
        self.assertEqual(self.apply([block], [(100, 102, 105, 110)]), ["block"])
        self.assertEqual(block["inner_bbox"], [106, 60, 344, 328])

    def test_indent_uses_only_the_missing_distance_to_native_first_row(self):
        block = self.paragraph()
        block["translated_text"] = "首行正文"
        block["item"]["lines"][0]["bbox"][0] += 12
        block["item"]["lines"].insert(1, {"bbox": [245, 60, 304, 69]})
        self.assertEqual(
            native_first_line_indent(block, page_width=600, page_height=800), 6
        )
        block["inner_bbox"][0] = 113
        self.assertEqual(
            native_first_line_indent(block, page_width=600, page_height=800), 0
        )

    def test_indent_requires_one_body_paragraph_and_aligned_continuations(self):
        for case in [
            "multi",
            "caption",
            "override",
            "variable-margin",
            "deep-indent",
            "short",
        ]:
            with self.subTest(case=case):
                block = self.paragraph()
                item = block["item"]
                block["translated_text"] = "正文"
                item["lines"][0]["bbox"][0] += 12
                if case == "multi":
                    block["translated_text"] = "正文\n  \n第二段"
                elif case == "caption":
                    item["layout_role"] = "caption"
                elif case == "override":
                    item["render_override"] = {"leading_em": 0.5}
                elif case == "variable-margin":
                    item["lines"][2]["bbox"][0] += 9
                elif case == "deep-indent":
                    item["lines"][0]["bbox"][0] += 50
                elif case == "short":
                    item["lines"] = item["lines"][:2]
                self.assertEqual(
                    native_first_line_indent(block, page_width=600, page_height=800), 0
                )

    def test_short_paragraph_needs_an_indent_from_the_same_column_and_size(self):
        peer = self.paragraph()["item"]
        peer["lines"][0]["bbox"][0] += 12
        block = self.paragraph()
        block["translated_text"] = "短段落"
        block["item"]["lines"] = block["item"]["lines"][:2]
        block["item"]["lines"][0]["bbox"][0] += 12
        dims = dict(page_width=600, page_height=800)
        examples = column_indent_examples([peer], **dims)
        self.assertEqual(
            native_first_line_indent(block, column_examples=examples, **dims), 6
        )
        for mismatch in [(400, 650, 412, 9), (100, 300, 112, 9), (100, 350, 112, 15)]:
            self.assertEqual(
                native_first_line_indent(block, column_examples=[mismatch], **dims), 0
            )

    def test_repeated_inset_in_one_source_block_needs_flush_continuations(self):
        block = self.paragraph()
        block["translated_text"] = "正文"
        lines = block["item"]["lines"]
        lines[0]["bbox"][0] += 12
        lines[5]["bbox"][0] += 12
        self.assertEqual(
            native_first_line_indent(block, page_width=600, page_height=800), 6
        )
        lines[6]["bbox"][0] += 12
        self.assertEqual(
            native_first_line_indent(block, page_width=600, page_height=800), 0
        )

    def test_two_short_runs_can_share_one_translated_paragraph(self):
        peer = self.paragraph()["item"]
        peer["lines"][0]["bbox"][0] += 12
        block = self.paragraph()
        block["translated_text"] = "正文"
        item = block["item"]
        item["lines"] = item["lines"][:4]
        for i in (0, 2):
            item["lines"][i]["bbox"][0] += 12
        dims = dict(page_width=600, page_height=800)
        self.assertEqual(native_first_line_indent(block, **dims), 0)
        self.assertEqual(
            native_first_line_indent(
                block, column_examples=column_indent_examples([peer], **dims), **dims
            ),
            6,
        )

    def test_single_line_moves_only_at_a_proven_column_margin(self):
        peer = self.paragraph()
        item = dict(
            layout_role="paragraph",
            item_id="single",
            bbox=[100, 390, 230, 399],
            lines=[{"bbox": [100, 390, 230, 399]}],
        )
        block = dict(
            item=item, inner_bbox=[103, 390, 227, 399], cover_bbox=item["bbox"]
        )
        self.assertEqual(self.apply([block], []), [])
        self.assertNotIn("single", self.apply([peer, block], [(100, 393, 104, 396)]))
        self.assertIn("single", self.apply([peer, block], []))
        self.assertEqual(block["inner_bbox"], [100, 390, 224, 399])

    def test_horizontal_alignment_preserves_flow_height_and_avoids_neighbors(self):
        block = self.paragraph()
        block["item"]["lines"][7]["bbox"][0] += 12
        block["item"]["_flow_top_pt"] = 76
        self.assertEqual(self.apply([block], [(103, 96, 105, 99)]), [])
        self.assertEqual(self.apply([block], []), ["block"])
        self.assertEqual(block["inner_bbox"], [100, 76, 338, 344])

    def test_flowed_block_and_subpoint_inset_are_preserved(self):
        block = self.paragraph()
        block["item"]["_flow_top_pt"] = 64
        self.assertEqual(self.apply([block], []), [])
        block = self.paragraph()
        block["inner_bbox"][1] = 60.75
        self.assertEqual(self.apply([block], []), [])


class MeasuredParagraphExtensionTests(unittest.TestCase):
    def test_clearance_before_next_object_controls_measured_extension(self):
        from types import SimpleNamespace
        from pdf2zh.retain_worker import _restore_fitting_paragraphs

        flow = SimpleNamespace(
            flow_cursor_height_pt=lambda height: height,
            payload_height_pt=lambda block: 30,
        )
        item = dict(
            layout_role="paragraph",
            bbox=[20, 100, 180, 130],
            page_idx=2,
            item_id="column",
        )
        block = dict(
            index=1,
            item=item,
            inner_bbox=[22, 102, 178, 128],
            cover_bbox=item["bbox"],
            render_font_size_pt=10,
        )
        for obstacles, allowed in [
            ([(20, 141, 180, 143)], True),
            ([(20, 132, 180, 134)], False),
        ]:
            with self.subTest(obstacles=obstacles):
                plan, bottoms = {1: 85}, {}
                _restore_fitting_paragraphs(
                    plan,
                    [block],
                    {1: 37},
                    obstacles,
                    flow,
                    240,
                    expanded_bounds=bottoms,
                )
                self.assertEqual(plan, {1: 100 if allowed else 85})
                self.assertEqual(
                    bottoms, {(2, "column"): (100, 137)} if allowed else {}
                )
