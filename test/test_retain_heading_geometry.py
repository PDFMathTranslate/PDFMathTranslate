import unittest

from pdf2zh.retain_worker import (
    expand_heading_content_boxes,
    local_block_typography,
    promote_body_section_labels,
)


def payload(item_id, role, bbox, *, source_text="", render_override=None):
    return {
        "inner_bbox": list(bbox),
        "cover_bbox": list(bbox),
        "item": {
            "item_id": item_id,
            "layout_role": role,
            "bbox": list(bbox),
            "source_text": source_text,
            "render_override": render_override,
        },
    }


class RetainHeadingGeometryTests(unittest.TestCase):
    def setUp(self):
        self.heading = payload(
            "heading", "heading", [100, 400, 140, 410], source_text="Results"
        )
        self.above = payload(
            "above", "paragraph", [100, 300, 340, 390], source_text="Earlier prose."
        )
        self.below = payload(
            "below", "paragraph", [100, 420, 340, 470], source_text="Later prose."
        )

    def test_narrow_left_aligned_heading_uses_the_surrounding_column_width(self):
        payloads = [self.above, self.heading, self.below]
        cover_before = self.heading["cover_bbox"][:]
        source_before = self.heading["item"]["bbox"][:]

        expand_heading_content_boxes(
            payloads, obstacles=[], page_width=400, page_height=800
        )

        self.assertEqual(self.heading["inner_bbox"], [100, 400, 337, 410])
        self.assertEqual(self.heading["cover_bbox"], cover_before)
        self.assertEqual(self.heading["item"]["bbox"], source_before)

    def test_source_obstacle_limits_expansion_before_figure_ink(self):
        payloads = [self.above, self.heading, self.below]

        expand_heading_content_boxes(
            payloads,
            obstacles=[[260, 405, 290, 415]],
            page_width=400,
            page_height=800,
        )

        self.assertEqual(self.heading["inner_bbox"], [100, 400, 258, 410])

    def test_distant_full_width_blocks_do_not_expand_past_the_local_column(self):
        payloads = [
            self.above,
            self.heading,
            self.below,
            payload("distant-1", "paragraph", [100, 520, 580, 560]),
            payload("distant-2", "paragraph", [100, 570, 580, 610]),
            payload("distant-3", "paragraph", [100, 620, 580, 660]),
        ]

        expand_heading_content_boxes(
            payloads, obstacles=[], page_width=600, page_height=800
        )

        self.assertEqual(self.heading["inner_bbox"][2], 337)

    def test_centered_numbered_and_running_labels_keep_their_source_width(self):
        centered = payload(
            "centered", "heading", [180, 400, 220, 410], source_text="Results"
        )
        numbered = payload(
            "numbered", "heading", [100, 400, 140, 410], source_text="2. Results"
        )
        running = payload(
            "running", "heading", [100, 20, 140, 30], source_text="Results"
        )
        payloads = [self.above, self.below, centered, numbered, running]

        expand_heading_content_boxes(
            payloads, obstacles=[], page_width=400, page_height=800
        )

        self.assertEqual(centered["inner_bbox"][2], 220)
        self.assertEqual(numbered["inner_bbox"][2], 140)
        self.assertEqual(running["inner_bbox"][2], 140)

    def test_explicit_content_box_override_remains_authoritative(self):
        heading = payload(
            "heading",
            "heading",
            [100, 400, 140, 410],
            source_text="Results",
            render_override={"content_bbox": [100, 400, 180, 410]},
        )

        expand_heading_content_boxes(
            [self.above, heading, self.below],
            obstacles=[],
            page_width=400,
            page_height=800,
        )

        self.assertEqual(heading["inner_bbox"], [100, 400, 140, 410])

    def test_requires_paragraphs_above_and_below_in_the_same_column(self):
        payloads = [
            self.heading,
            self.above,
            payload("other-column", "paragraph", [20, 420, 90, 470]),
        ]

        expand_heading_content_boxes(
            payloads, obstacles=[], page_width=400, page_height=800
        )

        self.assertEqual(self.heading["inner_bbox"][2], 140)

    def test_verified_body_section_uses_full_source_slot_when_clear(self):
        heading = payload(
            "heading",
            "heading",
            [100, 400, 140, 410],
            source_text="Data availability",
            render_override={"maximum_font_pt": 13.95, "source_section_anchor": True},
        )
        heading["inner_bbox"] = [102, 400.5, 140, 409.5]

        expand_heading_content_boxes(
            [self.above, heading, self.below],
            obstacles=[],
            page_width=400,
            page_height=800,
        )

        self.assertEqual(heading["inner_bbox"], [100, 400, 337, 410])
        self.assertEqual(heading["cover_bbox"], [100, 400, 140, 410])

    def test_verified_body_section_keeps_source_height_when_an_obstacle_crosses_it(
        self,
    ):
        heading = payload(
            "heading",
            "heading",
            [100, 400, 140, 410],
            source_text="Data availability",
            render_override={"maximum_font_pt": 13.95, "source_section_anchor": True},
        )
        heading["inner_bbox"] = [102, 400.5, 140, 409.5]

        expand_heading_content_boxes(
            [self.above, heading, self.below],
            obstacles=[[110, 405, 130, 415]],
            page_width=400,
            page_height=800,
        )

        self.assertEqual(heading["inner_bbox"], [102, 400.5, 337, 409.5])
        self.assertEqual(heading["cover_bbox"], [100, 400, 140, 410])

    def test_known_body_section_between_aligned_paragraphs_becomes_heading(self):
        source = {
            "item_id": "section",
            "layout_role": "title",
            "source_text": "  Data availability  ",
            "bbox": [100, 200, 180, 214],
            "source_font_size_pt": 13.95,
            "lines": [{"bbox": [100, 200, 180, 214]}],
        }
        items = [
            {
                "item_id": "above",
                "layout_role": "paragraph",
                "bbox": [100, 145, 350, 180],
            },
            source,
            {
                "item_id": "below",
                "layout_role": "paragraph",
                "bbox": [100, 235, 350, 270],
            },
        ]

        promoted = promote_body_section_labels(items, page_width=400, page_height=600)

        self.assertEqual(source["layout_role"], "title")
        self.assertEqual(promoted[1]["layout_role"], "heading")
        self.assertEqual(promoted[1]["heading_level"], 2)
        self.assertEqual(promoted[1]["source_text"], source["source_text"])
        self.assertEqual(
            promoted[1]["render_override"],
            {
                "maximum_font_pt": 13.95,
                "source_section_anchor": True,
            },
        )
        font_size, _ = local_block_typography(promoted[1], 12.5, 0.9)
        self.assertAlmostEqual(font_size, 13.95)

    def test_section_label_promotion_requires_known_label_body_slot_and_two_neighbors(
        self,
    ):
        cases = [
            ("unknown", "A unique title", [100, 200, 180, 214], True),
            ("header", "Data availability", [100, 20, 180, 34], True),
            ("missing-below", "Conflicts of interest", [100, 200, 220, 214], False),
        ]
        for name, text, bbox, has_below in cases:
            with self.subTest(name=name):
                items = [
                    {
                        "item_id": "above",
                        "layout_role": "paragraph",
                        "bbox": [100, 145, 350, 180],
                    },
                    {
                        "item_id": "section",
                        "layout_role": "title",
                        "source_text": text,
                        "bbox": bbox,
                        "source_font_size_pt": 13.95,
                    },
                ]
                if has_below:
                    items.append(
                        {
                            "item_id": "below",
                            "layout_role": "paragraph",
                            "bbox": [100, 235, 350, 270],
                        }
                    )

                promoted = promote_body_section_labels(
                    items, page_width=400, page_height=600
                )

                self.assertEqual(promoted[1]["layout_role"], "title")
                self.assertNotIn("render_override", promoted[1])


if __name__ == "__main__":
    unittest.main()
