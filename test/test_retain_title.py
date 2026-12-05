import unittest

from pdf2zh.retain_title import (
    centered_title_content_bbox,
    expand_centered_title_content_boxes,
)

TITLE_TEXT = "多栏页面中的表格排版几何示例"


def title_payload(*, bbox=(211.488, 148.83, 399.893, 166.045), text=TITLE_TEXT):
    return {
        "inner_bbox": [216.198, 149.346, 395.183, 165.529],
        "cover_bbox": list(bbox),
        "translated_text": text,
        "item": {
            "item_id": "p1-b1-g0",
            "layout_role": "title",
            "source_text": "A Geometric Example for Table Layout",
            "translated_text": text,
            "source_font_size_pt": 17.22,
            "bbox": list(bbox),
            "lines": [{"bbox": list(bbox)}],
        },
    }


class RetainTitleGeometryTests(unittest.TestCase):
    def test_centered_title_reuses_source_baseline_and_source_font_size(self):
        payload = title_payload()
        cover_before = payload["cover_bbox"][:]
        original_item = payload["item"]

        applied = expand_centered_title_content_boxes(
            [payload],
            obstacles=[list(cover_before), [100, 90, 510, 112]],
            page_width=612,
            page_height=792,
            source_baselines={"p1-b1-g0": 162.043},
        )

        self.assertEqual(applied, ["p1-b1-g0"])
        bbox = payload["inner_bbox"]
        expected_width = len(TITLE_TEXT) * 17.22
        text_left = 305.6905 - expected_width / 2
        self.assertAlmostEqual(bbox[0], text_left, places=2)
        self.assertGreaterEqual(bbox[2] - bbox[0], expected_width)
        self.assertAlmostEqual(bbox[1] + 0.875 * 17.22, 162.043, places=3)
        self.assertAlmostEqual(bbox[3] - bbox[1], 1.35 * 17.22, places=2)
        self.assertEqual(payload["cover_bbox"], cover_before)
        self.assertIsNot(payload["item"], original_item)
        self.assertEqual(original_item.get("render_override"), None)
        self.assertEqual(payload["item"]["render_override"]["content_bbox"], bbox)

    def test_preserved_source_ink_inside_the_title_band_blocks_the_move(self):
        payload = title_payload()
        original_box = payload["inner_bbox"][:]
        blocked = centered_title_content_bbox(
            payload,
            obstacles=[
                payload["cover_bbox"],
                [200, 150, 220, 170],
            ],
            page_width=612,
            page_height=792,
            source_baseline_pt=162.043,
        )

        self.assertIsNone(blocked)
        self.assertEqual(payload["inner_bbox"], original_box)

    def test_skips_noncentered_multiline_or_unmatched_titles(self):
        cases = [
            title_payload(bbox=(100, 148.83, 280, 166.045)),
            title_payload(text="第一行\n第二行"),
        ]
        for payload in cases:
            with self.subTest(item=payload["item"]):
                self.assertIsNone(
                    centered_title_content_bbox(
                        payload,
                        obstacles=[],
                        page_width=612,
                        page_height=792,
                        source_baseline_pt=162.043,
                    )
                )

        self.assertIsNone(
            centered_title_content_bbox(
                title_payload(),
                obstacles=[],
                page_width=612,
                page_height=792,
                source_baseline_pt=None,
            )
        )


if __name__ == "__main__":
    unittest.main()
