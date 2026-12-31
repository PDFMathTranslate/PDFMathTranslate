"""Retain flow should preserve a new two-column row's source position."""

import tempfile
import unittest
from pathlib import Path

from pdf2zh.retain_worker import split_flow_columns_at_layout_anchors


def payload(index, *, role, region, bbox):
    return {
        "index": index,
        "inner_bbox": bbox,
        "cover_bbox": bbox,
        "render_font_size_pt": 9.0,
        "render_leading_em": 0.64,
        "item": {"layout_role": role, "local_region": region, "bbox": bbox},
    }


class RetainFlowAnchorTests(unittest.TestCase):
    def test_aligned_region_start_splits_after_single_column_abstract(self):
        abstract = payload(0, role="paragraph", region=0, bbox=[217, 292, 561, 581])
        left_body = payload(1, role="paragraph", region=3, bbox=[40, 616.6, 295, 678])
        right_body = payload(
            2, role="paragraph", region=5, bbox=[306, 615.4, 561, 676.6]
        )
        next_right = payload(3, role="paragraph", region=5, bbox=[306, 683, 561, 710])

        result = split_flow_columns_at_layout_anchors(
            [[abstract, right_body, next_right], [left_body]], heights={2: 65.11}
        )

        self.assertEqual(
            [[item["index"] for item in column] for column in result],
            [[0], [2, 3], [1]],
        )

    def test_long_or_unmeasured_translation_keeps_space_above_the_row(self):
        abstract = payload(0, role="paragraph", region=0, bbox=[217, 292, 561, 581])
        left_body = payload(1, role="paragraph", region=3, bbox=[40, 616.6, 295, 678])
        right_body = payload(
            2, role="paragraph", region=5, bbox=[306, 615.4, 561, 676.6]
        )
        columns = [[abstract, right_body], [left_body]]

        for heights in ({}, {2: 93.61}):
            with self.subTest(heights=heights):
                self.assertEqual(
                    split_flow_columns_at_layout_anchors(columns, heights=heights),
                    columns,
                )

    def test_aligned_mid_column_row_keeps_compacting_within_region(self):
        previous_right = payload(
            0, role="paragraph", region=5, bbox=[306, 500, 561, 590]
        )
        left_body = payload(1, role="paragraph", region=3, bbox=[40, 616.6, 295, 678])
        right_body = payload(2, role="paragraph", region=5, bbox=[306, 615.4, 561, 678])

        result = split_flow_columns_at_layout_anchors(
            [[previous_right, right_body], [left_body]], heights={2: 65.11}
        )

        self.assertEqual(
            [[item["index"] for item in column] for column in result], [[0, 2], [1]]
        )

    def test_nonparagraph_or_unaligned_content_does_not_anchor_flow(self):
        abstract = payload(0, role="paragraph", region=0, bbox=[217, 292, 561, 581])
        caption = payload(1, role="caption", region=3, bbox=[40, 619, 295, 650])
        unaligned = payload(3, role="paragraph", region=3, bbox=[40, 610, 295, 650])
        right_body = payload(2, role="paragraph", region=5, bbox=[306, 620, 561, 678])

        for left_item in (caption, unaligned):
            columns = [[abstract, right_body], [left_item]]
            with self.subTest(left_item=left_item["index"]):
                self.assertEqual(
                    split_flow_columns_at_layout_anchors(columns, heights={2: 55}),
                    columns,
                )

    def test_local_region_changes_render_cache_key(self):
        from pdf2zh.retain_backend import _render_key

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.pdf"
            source.write_bytes(b"source bytes")
            item = {
                "item_id": "p1-b0-g0",
                "bbox": [40, 100, 250, 200],
                "source_text": "Source paragraph.",
                "translated_text": "译文段落。",
                "layout_role": "paragraph",
                "local_region": 1,
            }
            spec = {
                "source": str(source),
                "pages": {"0": [item]},
                "selected_pages": [0],
            }

            original_key = _render_key(spec)
            item["local_region"] = 2
            changed_key = _render_key(spec)
            item["lines"] = [
                {
                    "bbox": [40, 100, 250, 110],
                    "spans": [{"content": "Source paragraph."}],
                }
            ]
            line_key = _render_key(spec)
            item["lines"][0]["bbox"][2] -= 1
            self.assertNotEqual(line_key, _render_key(spec))

        self.assertNotEqual(original_key, changed_key)


if __name__ == "__main__":
    unittest.main()
