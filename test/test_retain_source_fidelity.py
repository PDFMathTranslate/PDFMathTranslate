import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from pdf2zh.retain_worker import align_flush_paragraph, plan_source_aligned_columns


def payload(index, top, cover_bottom, left=100, right=340):
    return {
        "index": index,
        "inner_bbox": [left, top, right, top + 10],
        "cover_bbox": [left, top, right, cover_bottom],
    }


def heading_payload(index, top, cover_bottom, font_size=11):
    block = payload(index, top, cover_bottom)
    block["font_size_pt"] = font_size
    block["render_font_size_pt"] = font_size
    block["item"] = {"layout_role": "heading", "heading_level": 2}
    return block


class SourceAlignedFlowTests(unittest.TestCase):
    def setUp(self):
        self.flow = SimpleNamespace(
            group_flow_columns=lambda payloads: [payloads],
            flow_cursor_height_pt=lambda height: height * 1.02 + 1,
            payload_height_pt=lambda block: block.get("estimated_height", 1),
            FLOW_HEIGHT_SAFETY=1.02,
            FLOW_NEIGHBOUR_TOLERANCE_PT=2,
        )

    def test_native_line_edges_control_flush_paragraph_geometry(self):
        block = payload(0, 105, 180)
        block["item"] = {
            "layout_role": "paragraph",
            "bbox": [95, 100, 350, 180],
            "lines": [{"bbox": [95, 100, 350, 113]}, {"bbox": [95, 117, 280, 130]}],
        }
        block["cover_bbox"][0] = 95
        self.assertEqual(
            align_flush_paragraph(block)["inner_bbox"], [95, 105, 335, 115]
        )
        block["inner_bbox"] = [100, 80, 340, 175]
        self.assertIs(align_flush_paragraph(block), block)
        block["inner_bbox"] = [100, 105, 340, 175]
        block["item"]["lines"][0]["bbox"][0] += 10
        self.assertIs(align_flush_paragraph(block), block)

    def test_safe_column_keeps_source_tops_instead_of_reflowing_short_text(self):
        blocks = [payload(0, 100, 150), payload(1, 165, 215)]
        fallback = Mock(return_value={1: 105})

        plan = plan_source_aligned_columns(
            blocks,
            heights={0: 12, 1: 13},
            obstacles=[],
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {})
        fallback.assert_not_called()
        self.assertEqual([block["inner_bbox"][1] for block in blocks], [100, 165])

    def test_long_block_keeps_the_existing_safe_reflow_fallback(self):
        blocks = [payload(0, 100, 150), payload(1, 165, 215)]
        fallback = Mock(return_value={1: 110})
        obstacles = [(115, 130, 160, 150)]

        plan = plan_source_aligned_columns(
            blocks,
            heights={0: 12, 1: 60},
            obstacles=obstacles,
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {1: 110})
        fallback.assert_called_once_with(
            blocks, heights={0: 12, 1: 60}, obstacles=obstacles
        )

    def test_heading_uses_renderer_minimum_size_when_that_proves_source_fit(self):
        blocks = [heading_payload(0, 100, 110.4)]
        fallback = Mock(return_value={})

        plan = plan_source_aligned_columns(
            blocks,
            heights={0: 11.03},
            obstacles=[],
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {})
        fallback.assert_not_called()

    def test_small_terminal_spill_does_not_displace_fitting_paragraphs(self):
        blocks = [payload(0, 100, 180), payload(1, 190, 260), payload(2, 265, 310)]
        for block in blocks:
            block.update(item={"layout_role": "paragraph"}, render_font_size_pt=10)
        heights = {0: 50, 1: 45, 2: 47}
        fallback = Mock(return_value={1: 160, 2: 215})

        plan = plan_source_aligned_columns(
            blocks,
            heights=heights,
            obstacles=[(100, 320, 340, 326)],
            vertical_flow=self.flow,
            fallback_plan=fallback,
            page_height=350,
        )

        self.assertEqual(plan, {})
        fallback.assert_not_called()

        for obstacles, page_height, estimated_height in (
            ([(100, 312, 340, 318)], 350, 1),
            ([], 313, 1),
            ([], 350, 47),
        ):
            with self.subTest(
                obstacles=obstacles, page_height=page_height, estimate=estimated_height
            ):
                blocks[-1]["estimated_height"] = estimated_height
                fallback.reset_mock()
                plan = plan_source_aligned_columns(
                    blocks,
                    heights=heights,
                    obstacles=obstacles,
                    vertical_flow=self.flow,
                    fallback_plan=fallback,
                    page_height=page_height,
                )
                self.assertEqual(plan, {1: 160, 2: 215})
                fallback.assert_called_once_with(
                    blocks, heights=heights, obstacles=obstacles
                )

    def test_clear_paragraph_recovers_its_source_top_after_an_oversized_neighbour(self):
        blocks = [payload(0, 100, 150), payload(1, 155, 200), payload(2, 225, 300)]
        for block in blocks:
            block["item"] = {"layout_role": "paragraph"}
        heights = {0: 20, 1: 60, 2: 35}

        def planned(obstacles):
            return plan_source_aligned_columns(
                blocks,
                heights=heights,
                obstacles=obstacles,
                vertical_flow=self.flow,
                fallback_plan=lambda *args, **kwargs: {1: 130, 2: 202},
                page_height=350,
            )

        self.assertEqual(planned([]), {1: 130})
        blocks[2]["item"]["bbox"] = [100, 222, 340, 300]
        blocks[2]["cover_bbox"][1] = 222
        self.assertEqual(planned([]), {1: 130, 2: 222})
        self.assertEqual(planned([(110, 251, 140, 256)]), {1: 130, 2: 202})
        blocks[1]["item"]["render_override"] = {"content_bbox": [100, 180, 340, 240]}
        self.assertEqual(planned([]), {1: 130, 2: 202})
        blocks[1]["item"].pop("render_override")
        blocks[-1]["estimated_height"] = 35
        self.assertEqual(planned([]), {1: 130, 2: 202})

    def test_measured_compact_paragraph_keeps_its_slot_and_reserves_full_height(self):
        blocks = [payload(0, 100, 160), payload(1, 170, 220)]
        for block in blocks:
            block["item"] = {"layout_role": "paragraph"}
        blocks[1]["compact_height_pt"] = 40

        def planned(obstacles):
            return plan_source_aligned_columns(
                blocks,
                heights={0: 30, 1: 60},
                obstacles=obstacles,
                vertical_flow=self.flow,
                fallback_plan=lambda *args, **kwargs: {1: 145},
                page_height=300,
            )

        self.assertEqual(planned([]), {})
        self.assertEqual(planned([(120, 216, 125, 219)]), {1: 145})
        blocks[1]["compact_height_pt"] = 51
        self.assertEqual(planned([]), {1: 145})

    def test_short_slot_borrows_only_measured_space_above_it(self):
        blocks = [payload(0, 100, 150), payload(1, 170, 220)]
        blocks[1].update(
            item={"layout_role": "paragraph", "bbox": [100, 170, 340, 220]},
            compact_height_pt=50,
            render_font_size_pt=9,
        )

        def planned(obstacles):
            return plan_source_aligned_columns(
                blocks,
                heights={0: 35, 1: 54},
                obstacles=obstacles,
                vertical_flow=self.flow,
                fallback_plan=lambda *args, **kwargs: {1: 142},
                page_height=300,
            )

        self.assertAlmostEqual(
            planned([])[1], 220 - self.flow.flow_cursor_height_pt(54)
        )
        self.assertEqual(planned([(110, 165, 140, 168)]), {1: 142})
        blocks[1]["render_font_size_pt"] = 5
        self.assertEqual(planned([]), {1: 142})

    def test_single_line_numbered_title_needs_clear_space_for_its_headroom(self):
        blocks = [payload(0, 100, 155), payload(1, 170, 179)]
        blocks[1].update(
            item={
                "layout_role": "title",
                "source_text": "3.1 Alanine scan",
                "lines": [
                    {"bbox": [100, 170, 117, 179]},
                    {"bbox": [121, 170, 200, 179]},
                ],
            },
            render_font_size_pt=9,
        )

        def planned(obstacles):
            return plan_source_aligned_columns(
                blocks,
                heights={0: 30, 1: 9},
                obstacles=obstacles,
                vertical_flow=self.flow,
                fallback_plan=lambda *args, **kwargs: {1: 150},
                page_height=300,
            )

        self.assertEqual(planned([]), {})
        self.assertEqual(planned([(120, 179, 125, 181)]), {1: 150})
        blocks[1]["item"]["source_text"] = "Unnumbered title"
        self.assertEqual(planned([]), {1: 150})

    def test_heading_that_cannot_fit_at_minimum_size_uses_existing_fallback(self):
        blocks = [heading_payload(0, 100, 110.4)]
        fallback = Mock(return_value={0: 100})

        plan = plan_source_aligned_columns(
            blocks,
            heights={0: 30},
            obstacles=[],
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {0: 100})
        fallback.assert_called_once_with(blocks, heights={0: 30}, obstacles=[])

    def test_heading_with_explicit_render_override_keeps_conservative_fallback(self):
        blocks = [heading_payload(0, 100, 110.4)]
        blocks[0]["item"]["render_override"] = {"leading_em": 0.9}
        fallback = Mock(return_value={0: 100})

        plan = plan_source_aligned_columns(
            blocks,
            heights={0: 11.03},
            obstacles=[],
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {0: 100})
        fallback.assert_called_once_with(blocks, heights={0: 11.03}, obstacles=[])

    def test_source_font_cap_does_not_disable_source_slot_fit(self):
        blocks = [heading_payload(0, 100, 110.4)]
        blocks[0]["item"]["render_override"] = {
            "maximum_font_pt": 13.95,
            "source_section_anchor": True,
        }
        fallback = Mock(return_value={0: 100})

        plan = plan_source_aligned_columns(
            blocks,
            heights={0: 11.03},
            obstacles=[],
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {})
        fallback.assert_not_called()

    def test_tiny_measured_spill_uses_only_the_clear_gap_before_next_block(self):
        paragraph = payload(0, 100, 110)
        paragraph["item"] = {"layout_role": "paragraph"}
        heading = heading_payload(1, 130, 140)
        fallback = Mock(return_value={1: 105})

        plan = plan_source_aligned_columns(
            [paragraph, heading],
            heights={0: 10.2, 1: 9},
            obstacles=[],
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {})
        fallback.assert_not_called()

    def test_tiny_measured_spill_is_rejected_when_gap_or_obstacle_is_not_clear(self):
        for next_top, obstacles in (
            (111, []),
            (130, [(200, 108, 230, 111)]),
        ):
            with self.subTest(next_top=next_top, obstacles=obstacles):
                paragraph = payload(0, 100, 110)
                paragraph["item"] = {"layout_role": "paragraph"}
                heading = heading_payload(1, next_top, next_top + 10)
                fallback = Mock(return_value={1: 105})

                plan = plan_source_aligned_columns(
                    [paragraph, heading],
                    heights={0: 10.2, 1: 9},
                    obstacles=obstacles,
                    vertical_flow=self.flow,
                    fallback_plan=fallback,
                )

                self.assertEqual(plan, {1: 105})
                fallback.assert_called_once()

    def test_overlapping_source_slots_use_existing_reflow_fallback(self):
        blocks = [payload(0, 100, 155), payload(1, 150, 200)]
        fallback = Mock(return_value={1: 151})

        plan = plan_source_aligned_columns(
            blocks,
            heights={0: 12, 1: 13},
            obstacles=[],
            vertical_flow=self.flow,
            fallback_plan=fallback,
        )

        self.assertEqual(plan, {1: 151})
        fallback.assert_called_once()


if __name__ == "__main__":
    unittest.main()
