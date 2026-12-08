"""Subprocess entry point: use RetainPDF's own payload contract and renderer."""

import json
import math
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import fitz

# This file is deliberately executable as a script by the isolated renderer.
# Put the repository root ahead of this package directory so ``import pdf2zh``
# resolves the package instead of the sibling ``pdf2zh.py`` module.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdf2zh.pdf_destinations import restore_destination_names
from pdf2zh.pdf_geometry import display_panel_with_forms
from pdf2zh.pdf_navigation import (
    copy_side_by_side_links,
    copy_source_page_labels,
    insert_alternating_pdf_pages,
    interleave_native_pages,
)
from pdf2zh.pdf_outline import copy_source_outline
from pdf2zh.pdf_page_boundaries import copy_side_by_side_page_boundaries
from pdf2zh.pdf_optional_content import (
    has_optional_content,
    merge_panel_layers,
    prepare_layer_source,
    restore_mono_layers,
)
from pdf2zh.pdf_panel_annotations import restore_side_by_side_notes
from pdf2zh.pdf_panel_forms import restore_side_by_side_forms
from pdf2zh.retain_ink import apply_text_fill, source_text_fills
from pdf2zh.retain_audit import (
    _page_has_large_background_image,
    _renderer_mask_bbox,
    caption_font_floor,
)
from pdf2zh.retain_paths import work_root
from pdf2zh.retain_geometry import (
    make_rotation_work_copy,
    restore_retain_form_page_tree,
    restore_retain_links,
    restore_rotation_work_output,
)
from pdf2zh.retain_title import (
    expand_centered_title_content_boxes,
    find_source_title_baseline,
)
from pdf2zh.retain_flow_anchor import (
    column_indent_examples,
    is_column_paragraph,
    native_first_line_indent,
    restore_paragraph_source_positions,
)

import re

# The overlay declares where each inline formula was drawn so the quality audit
# can prove the asset landed inside its paragraph. Typst's inline origin is only
# final once the line has been broken, so the probe has to run *inside* the
# image box: there `here()` reports the post-break bottom-left corner, which is
# exact. Probing before the box reports the pre-break cursor and can be a whole
# line out.
INLINE_IMAGE_HELPER = (
    "#let pdfm_inline_image(src, alt: none) = context {"
    ' let alt_parts = if alt == none { ("1.0",) } else { str(alt).split("|") };'
    " let alt_val = float(alt_parts.at(0));"
    ' let prefix = alt_parts.at(1, default: "");'
    ' let suffix = alt_parts.at(2, default: "");'
    " let is_super = alt_val < 0;"
    " let is_sub = alt_val > 100;"
    " let h = (if is_sub { alt_val - 100 } else { calc.abs(alt_val) }) * 1em;"
    " let raw_svg = pdfm_assets.at(src, default: none);"
    " if raw_svg == none { box(width: 0pt, height: 0pt) } else {"
    '  let img = image(bytes(raw_svg), format: "svg", height: h);'
    "  let m_img = measure(img);"
    "  let h_pt = m_img.height;"
    "  let w_pt = m_img.width;"
    "  let shift = if is_super { -0.35 * h_pt } else if is_sub { 0.35 * h_pt } else { 0pt };"
    "  let base = if is_super { 18% } else if h > 1.2em { calc.min(36%, 50% - (0.24em / h) * 100%) } else { 18% };"
    "  let formula = box(baseline: base, move(dy: shift, img));"
    '  let marked = box[#formula#context[#metadata((kind: "formula", asset: src, bbox: (here().position().x, here().position().y - h_pt + shift, here().position().x + w_pt, here().position().y + shift), position: here().position(), dimensions: (width: w_pt, height: h_pt), shift: shift, is_super: is_super)) <pdfm_formula>]];'
    '  if prefix == "" and suffix == "" { marked } else { box[#text(prefix)#marked#text(suffix)] }'
    " }"
    "}"
)
# Translated text is set at the optical size of the English it replaces, the
# way a professional bilingual edition is typeset: body copy tracks the source
# size, headings keep their hierarchy, and captions/footnotes stay subordinate.
SOURCE_FONT_RATIO = {"body": 1.03, "heading": 1.035, "small": 0.86}
HEADING_PREFERRED_FONT_PT = {1: 10.4, 2: 9.35}
HEADING_MAX_FONT_PT = 12.5
HEADING_MIN_LEADING_EM = 0.90
CAPTION_MIN_LEADING_EM = 0.35
CAPTION_RULE_MIN_LEADING_EM = 0.14
CAPTION_RULE_GAP_PT = 8.0
CAPTION_RULE_CLEARANCE_PT = 1.0
HEADING_COLUMN_ORIGIN_TOLERANCE_PT = 4.0
HEADING_MIN_COLUMN_WIDTH_PT = 90.0
HEADING_MIN_WIDTH_RATIO = 1.8
HEADING_COLUMN_EDGE_INSET_PT = 3.0
HEADING_OBSTACLE_GAP_PT = 2.0
HEADING_CONTENT_GUARD_PT = 1.0
HEADING_NEARBY_PARAGRAPH_GAP_PT = 72.0


def promote_body_section_labels(items, *, page_width, page_height):
    """Promote verified in-body section labels to headings for rendering.

    Some papers classify annex-like body sections as front-matter titles.
    Only exact parser-known section labels, in a safe body position and between
    aligned prose blocks, are promoted. Copies keep the frozen parser spec
    unchanged.
    """
    from pdf2zh.retain_backend import _KNOWN_SECTION_HEADINGS

    known_labels = {str(label).casefold() for label in _KNOWN_SECTION_HEADINGS}
    promoted = [dict(item) for item in items]
    paragraphs = [
        item
        for item in promoted
        if item.get("layout_role") == "paragraph" and _valid_bbox(item.get("bbox"))
    ]
    for item in promoted:
        normalized_label = (
            re.sub(r"\s+", " ", str(item.get("source_text", ""))).strip().casefold()
        )
        if (
            item.get("layout_role") != "title"
            or normalized_label not in known_labels
            or item.get("inline_math")
            or item.get("render_override")
        ):
            continue
        bbox = item.get("bbox")
        if not _valid_bbox(bbox):
            continue
        x0, y0, x1, y1 = map(float, bbox)
        source_size = float(item.get("source_font_size_pt") or 0)
        if (
            source_size < 9
            or x0 < 0
            or x1 > float(page_width)
            or y0 < 36
            or y1 > float(page_height) - 36
            or y1 - y0 > source_size * 1.5
            or _is_numbered_heading(item.get("source_text", ""))
        ):
            continue
        source_width = x1 - x0
        aligned = [
            tuple(map(float, paragraph["bbox"]))
            for paragraph in paragraphs
            if abs(float(paragraph["bbox"][0]) - x0)
            <= HEADING_COLUMN_ORIGIN_TOLERANCE_PT
            and float(paragraph["bbox"][2]) - float(paragraph["bbox"][0])
            >= max(HEADING_MIN_COLUMN_WIDTH_PT, source_width * HEADING_MIN_WIDTH_RATIO)
        ]
        above = [
            box
            for box in aligned
            if box[3] <= y0 and y0 - box[3] <= HEADING_NEARBY_PARAGRAPH_GAP_PT
        ]
        below = [
            box
            for box in aligned
            if box[1] >= y1 and box[1] - y1 <= HEADING_NEARBY_PARAGRAPH_GAP_PT
        ]
        if not above or not below:
            continue
        item["layout_role"] = "heading"
        item["heading_level"] = 2
        item["render_override"] = {
            "maximum_font_pt": source_size,
            "source_section_anchor": True,
        }
    return promoted


def source_caption_line_tops(item):
    """Group source caption line boxes using their vertical positions."""
    positions = []
    for node in item.get("source_nodes") or item.get("lines", []):
        bbox = node.get("bbox")
        if not _valid_bbox(bbox):
            continue
        positions.append(float(bbox[1]))
    positions.sort()
    line_groups = []
    for position in positions:
        if not line_groups or position - line_groups[-1][-1] > 1.0:
            line_groups.append([position])
        else:
            line_groups[-1].append(position)
    return [sum(group) / len(group) for group in line_groups]


def source_caption_line_step(item):
    """Estimate source caption leading from its source line boxes."""
    line_tops = source_caption_line_tops(item)
    steps = [current - previous for previous, current in zip(line_tops, line_tops[1:])]
    steps = [step for step in steps if step > 2.0]
    if not steps:
        return None
    return sorted(steps)[len(steps) // 2]


def caption_leading_em(item, font_size_pt):
    """Keep translated caption lines at the source's measured vertical step."""
    source_step = source_caption_line_step(item)
    if source_step is None or font_size_pt <= 0:
        return None
    return max(CAPTION_RULE_MIN_LEADING_EM, min(0.66, source_step / font_size_pt - 1.0))


def is_centered_single_line_caption(item, page_width):
    """Recognize a one-line caption centered on its source page."""
    bbox = item.get("bbox")
    if (
        item.get("layout_role") != "caption"
        or page_width is None
        or not _valid_bbox(bbox)
        or len(source_caption_line_tops(item)) != 1
    ):
        return False
    center = (float(bbox[0]) + float(bbox[2])) / 2
    return abs(center - float(page_width) / 2) <= 3.0


def has_typst_hanging_cjk_caption_terminator(text):
    """Whether Typst's line-end punctuation adjustment shifts the ink box."""
    cleaned = re.sub(r"\{v\d+\}", "", str(text or "")).rstrip()
    return bool(cleaned) and cleaned[-1] in "，。！？；：、）】〕〉》」』〗〙〛"


def typst_hanging_punctuation_center_shift_pt(text, font_size_pt):
    """Return half of Typst's half-em line-end punctuation hang."""
    if font_size_pt <= 0 or not has_typst_hanging_cjk_caption_terminator(text):
        return 0.0
    return float(font_size_pt) * 0.25


def local_block_typography(item, font_size_pt, leading_em):
    """Final draw-time typography for one translated block.

    The overlay vertical flow planner asks this question too, so the height it
    measures is the height this bridge will actually draw. Keeping one function
    for both callers is what stops the two from drifting apart.

    Chinese is set at the optical size of the English it replaces. Deriving the
    size from the source block, instead of from a page-level estimate that is
    then trimmed to fit, is what keeps the translated page looking like the
    original page rather than a shrunken copy of it (measured before this
    change: body 0.90-0.93x the source, captions and footnotes 0.80-0.89x).
    """
    role = item.get("layout_role")
    heading_level = int(item.get("heading_level", 2) or 2)
    floor = (
        7
        if role == "footnote"
        else (
            8
            if role == "caption"
            else (9.4 if heading_level == 1 else 9.0) if role == "heading" else 9
        )
    )
    source_size = float(item.get("source_font_size_pt") or 0)
    if os.environ.get("RETAIN_PDF_DISABLE_SOURCE_FONT", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        source_size = 0.0
    if source_size > 0:
        # Take the source-matched size as the target. The fit function still
        # shrinks a block that genuinely cannot fit its box, so this decides
        # the optical size and fitting only ever relieves pressure.
        ratio = (
            1.0
            if role == "title"
            else SOURCE_FONT_RATIO.get(
                (
                    "small"
                    if role in {"caption", "footnote"}
                    else "heading" if role == "heading" else "body"
                ),
                1.03,
            )
        )
        font_size_pt = source_size * ratio
        if role == "heading":
            font_size_pt = max(
                font_size_pt,
                HEADING_PREFERRED_FONT_PT.get(1 if heading_level == 1 else 2, 9.35),
            )
            leading_em = max(leading_em, HEADING_MIN_LEADING_EM)
    if role == "heading":
        # Source heading typography is usually a little larger than the page
        # body. Keep that hierarchy in Chinese while bounding growth to the
        # original heading box so it cannot collide with prose.
        preferred = HEADING_PREFERRED_FONT_PT.get(1 if heading_level == 1 else 2, 9.35)
        override = item.get("render_override") or {}
        maximum_font_pt = HEADING_MAX_FONT_PT
        if override.get("source_section_anchor") is True:
            try:
                candidate_font_cap = float(override.get("maximum_font_pt"))
            except (TypeError, ValueError):
                candidate_font_cap = 0
            if (
                math.isfinite(candidate_font_cap)
                and candidate_font_cap >= floor
                and source_size > 0
                and candidate_font_cap <= source_size + 0.01
            ):
                maximum_font_pt = candidate_font_cap
        font_size_pt = min(maximum_font_pt, max(font_size_pt, preferred))
        leading_em = max(leading_em, HEADING_MIN_LEADING_EM)
    font_size_pt = max(floor, font_size_pt)
    if role == "caption":
        source_leading = caption_leading_em(item, font_size_pt)
        leading_em = (
            source_leading
            if source_leading is not None
            else max(leading_em, CAPTION_MIN_LEADING_EM)
        )
    return font_size_pt, leading_em


def install_local_rendering(
    assets, render_blocks, source_pdf_path, page_items, *, conditions=None
):
    """Keep upstream untouched; render literal prose and trusted native SVGs."""
    from services.rendering.layout.payload import emit
    from services.rendering.layout.payload import blocks as payload_blocks
    from services.rendering.layout import render_model
    from services.rendering.layout import vertical_flow
    from services.rendering.layout.render_typography import set_typography_adapter
    from services.rendering.typst import source_builder, emitter
    from services.rendering.typst.shared import escape_typst_string
    from services.rendering.typst import compiler, overlay_flow
    from pdf2zh.retain_baseline import install_baseline_pass, source_anchors

    original_obstacles = overlay_flow.source_page_obstacles
    source_obstacles_by_page = {}
    source_title_obstacles_by_page = {}
    source_title_baselines_by_page = {}
    source_paragraph_anchor_obstacles_by_page = {}
    page_heights = {}
    page_widths = {}
    page_column_indents = {}
    from pdf2zh.retain_numbered_rows import source_body_rows, source_numbered_rows

    font_path = os.environ.get("RETAIN_PDF_FONT_PATH")
    try:
        body_font = fitz.Font(fontfile=font_path) if font_path else None
    except (OSError, RuntimeError, ValueError):
        body_font = None
    native_lists = {}
    native_baselines = {}
    baseline_variables = {}
    caption_bottoms = {}
    text_fills = {}
    with fitz.open(source_pdf_path) as source:
        for page_index, items in page_items.items():
            page_index = int(page_index)
            if not 0 <= page_index < len(source):
                continue
            page = source[page_index]
            page_heights[page_index] = page.rect.height
            page_widths[page_index] = page.rect.width
            caption_bottoms.update(caption_bottoms_above_rules(page, items))
            text_fills.update(source_text_fills(page, items))
            needs_heading_obstacles = any(
                item.get("layout_role") in {"heading", "title"} for item in items
            )
            needs_title_obstacles = any(
                item.get("layout_role") == "title" for item in items
            )
            native_lists[page_index] = source_numbered_rows(page, items)
            native_lists[page_index].update(source_body_rows(page, items, body_font))
            needs_paragraph_anchor_obstacles = bool(native_lists[page_index]) or any(
                is_column_paragraph(
                    item, page_width=page.rect.width, page_height=page.rect.height
                )
                for item in items
            )
            if not (needs_heading_obstacles or needs_paragraph_anchor_obstacles):
                continue
            source_obstacles = original_obstacles(page, [])
            if needs_title_obstacles or needs_paragraph_anchor_obstacles:
                protected_ink = source_obstacles_with_rules(page, [], source_obstacles)
            if needs_heading_obstacles:
                source_obstacles_by_page[page_index] = source_obstacles
            if needs_title_obstacles:
                source_title_obstacles_by_page[page_index] = protected_ink
                source_title_baselines_by_page[page_index] = {
                    str(item.get("item_id")): baseline
                    for item in items
                    if item.get("layout_role") == "title"
                    and (baseline := find_source_title_baseline(page, item)) is not None
                }
            if needs_paragraph_anchor_obstacles:
                page_column_indents[page_index] = column_indent_examples(
                    items, page_width=page.rect.width, page_height=page.rect.height
                )
                source_paragraph_anchor_obstacles_by_page[page_index] = protected_ink
                native_baselines[page_index] = source_anchors(
                    page, items, numbered_plans=native_lists[page_index]
                )

    install_baseline_pass(
        compiler,
        baseline_variables,
        native_baselines,
        source_paragraph_anchor_obstacles_by_page,
        render_blocks,
        numbered_lists=native_lists,
        escape_string=escape_typst_string,
    )
    overlay_flow.source_page_obstacles = (
        lambda page, covers: source_obstacles_with_rules(
            page, covers, original_obstacles(page, covers)
        )
    )

    # Measure the tighter leading that the fixed-box renderer can actually
    # use. Keep this separate from natural heights used by the column planner.
    fit_payloads = {}
    measure = overlay_flow.measure_natural_heights
    measurement_indents = {}
    block_indents = {}

    def paragraph_indent(payload):
        page_index = int(payload["item"].get("page_idx", -1))
        return native_first_line_indent(
            payload,
            page_width=page_widths.get(page_index),
            page_height=page_heights.get(page_index),
            column_examples=page_column_indents.get(page_index, ()),
        )

    original_body = source_builder.markdown_body_expression

    def measured_body(name, **kwargs):
        body = original_body(name, **kwargs)
        amount = measurement_indents.get(name)
        if amount:
            call = f"cmarker.render({name}, math: mitex)"
            body = body.replace(
                call,
                f"par(first-line-indent: (amount: {amount:.4f}pt, all: true), {call})",
            )
        return body

    source_builder.markdown_body_expression = measured_body

    def measure_source_slots(entries, **kwargs):
        variants = []
        for entry in entries:
            key = entry["key"]
            payload = fit_payloads.get(key)
            if payload is None:
                continue
            leading = max(0.20, min(entry["leading_em"], 0.35))
            if leading < entry["leading_em"]:
                variants.append({**entry, "key": "slot-" + key, "leading_em": leading})
        requests = entries + variants
        for index, entry in enumerate(requests):
            payload = fit_payloads.get(entry["key"].removeprefix("slot-"))
            if payload and (amount := paragraph_indent(payload)):
                measurement_indents[f"pdfm_measure_{index}"] = amount
        try:
            measured = measure(requests, **kwargs)
        finally:
            measurement_indents.clear()
        for entry in variants:
            key = entry["key"]
            height = measured.pop(key, None)
            if height is not None and math.isfinite(height) and height > 0:
                fit_payloads[key[5:]]["compact_height_pt"] = height
        return measured

    overlay_flow.measure_natural_heights = measure_source_slots

    original_plan_vertical_flow = overlay_flow.plan_vertical_flow
    measured_paragraph_bounds = {}

    def plan_source_aligned_vertical_flow(
        payloads, *, heights=None, obstacles=None, page_height=None
    ):
        return plan_source_aligned_columns(
            payloads,
            heights=heights or {},
            obstacles=obstacles,
            vertical_flow=vertical_flow,
            fallback_plan=original_plan_vertical_flow,
            page_height=page_height,
            expanded_bounds=measured_paragraph_bounds,
        )

    def guarded_plan_vertical_flow(payloads, *, heights=None, obstacles=None):
        page_index = payloads[0]["item"].get("page_idx", -1) if payloads else -1
        page_height = page_heights.get(page_index)
        if heights:
            columns = vertical_flow.group_flow_columns(payloads)
            segments = split_flow_columns_at_layout_anchors(columns, heights=heights)
            if len(segments) > len(columns):
                plan = {}
                for segment in segments:
                    plan.update(
                        plan_source_aligned_vertical_flow(
                            segment, heights=heights, obstacles=obstacles
                        )
                    )
                if plan and page_height and obstacles is not None:
                    _restore_fitting_paragraphs(
                        plan,
                        payloads,
                        heights,
                        obstacles,
                        vertical_flow,
                        page_height,
                        expanded_bounds=measured_paragraph_bounds,
                    )
                return plan
        return plan_source_aligned_vertical_flow(
            payloads, heights=heights, obstacles=obstacles, page_height=page_height
        )

    overlay_flow.plan_vertical_flow = guarded_plan_vertical_flow

    original_payloads = overlay_flow.build_block_payloads

    def expanded_payloads(*args, **kwargs):
        payloads, width = original_payloads(*args, **kwargs)
        page_index = next(
            (int(payload["item"].get("page_idx", -1)) for payload in payloads), -1
        )
        page_width = kwargs.get("page_width")
        page_height = kwargs.get("page_height")
        expand_heading_content_boxes(
            payloads,
            obstacles=source_obstacles_by_page.get(page_index, ()),
            page_width=page_width,
            page_height=page_height,
        )
        expand_centered_title_content_boxes(
            payloads,
            obstacles=source_title_obstacles_by_page.get(page_index, ()),
            page_width=page_width,
            page_height=page_height,
            source_baselines=source_title_baselines_by_page.get(page_index, {}),
        )
        return payloads, width

    def measured_payloads(*args, **kwargs):
        payloads, width = expanded_payloads(*args, **kwargs)
        fit_payloads.clear()
        for payload in payloads:
            item = payload["item"]
            if item.get("layout_role") == "paragraph" and not item.get(
                "render_override"
            ):
                fit_payloads[str(payload["index"])] = payload
            # Emission below always uses measured markdown, including short
            # headings. Do not let the planner skip them as plain_line or
            # measure regular glyphs and then draw wider bold glyphs.
            payload["render_kind"] = "markdown"
            if payload["item"].get("layout_role") == "heading":
                payload["font_weight"] = "bold"
        return payloads, width

    overlay_flow.build_block_payloads = measured_payloads

    # Resolve native insets only after the column planner has placed its neighbors.
    def anchored_payloads(*args, **kwargs):
        payloads, width = expanded_payloads(*args, **kwargs)
        page_index = next((int(p["item"].get("page_idx", -1)) for p in payloads), -1)
        restore_paragraph_source_positions(
            payloads,
            obstacles=source_paragraph_anchor_obstacles_by_page.get(page_index),
            page_width=kwargs.get("page_width"),
            page_height=kwargs.get("page_height"),
        )
        for payload in payloads:
            item = payload["item"]
            key = (page_index, item.get("item_id"))
            bounds = measured_paragraph_bounds.get(key)
            if bounds and item.get("_flow_top_pt") == bounds[0]:
                payload["inner_bbox"][3] = max(payload["inner_bbox"][3], bounds[1])
        return payloads, width

    payload_blocks.build_block_payloads = anchored_payloads

    set_typography_adapter(local_block_typography)

    centered_caption_hang_blocks = {}

    def markdown(item, text, formula_map):
        page_index = int(item.get("page_idx", -1))
        if (
            item.get("item_id")
            and is_centered_single_line_caption(item, page_widths.get(page_index))
            and has_typst_hanging_cjk_caption_terminator(text)
        ):
            centered_caption_hang_blocks[item["item_id"]] = text
        pieces = re.split(r"(\{v\d+\})", text)
        rendered = []
        inline = {m["token"]: m for m in item.get("inline_math", [])}
        for index, part in enumerate(pieces):
            if part in inline:
                m = inline[part]
                height = m["height_em"]
                alt = (
                    -height
                    if m.get("superscript")
                    else 100 + height if m.get("subscript") else height
                )
                # Keep a chemical base and its native subscript/charge in one
                # Typst box. The letters still render as searchable text; only
                # the original script glyph is a vector image.
                prefix = (
                    re.search(r"(?:[A-Z][a-z]?)+$", pieces[index - 1])
                    if index and m.get("subscript")
                    else None
                )
                if prefix:
                    value = prefix.group()
                    rendered[-1] = rendered[-1][: -len(value)]
                    suffix = (
                        re.match(r"[+−\-·]+", pieces[index + 1])
                        if index + 1 < len(pieces)
                        else None
                    )
                    tail = suffix.group() if suffix else ""
                    if tail:
                        pieces[index + 1] = pieces[index + 1][len(tail) :]
                    alt = f"{alt}|{value}|{tail}"
                rendered.append(f'![{alt}]({m["asset"]})')
            else:
                rendered.append(re.sub(r"([\\`*_{}\[\]()<>#!$|])", r"\\\1", part))
        return "".join(rendered)

    emit.build_item_render_markdown = markdown
    original_emit = emit.payload_to_render_block
    centered_caption_blocks = set()
    baseline_pages = {
        item_id: page for page, items in native_baselines.items() for item_id in items
    }

    def emit_with_native_math(payload):
        payload = align_flush_paragraph(payload)
        block = original_emit(payload)
        item = payload["item"]
        block.block_id = item["item_id"]
        if amount := paragraph_indent(payload):
            block_indents[block.block_id] = amount
        role = item.get("layout_role")
        heading_level = int(item.get("heading_level", 2) or 2)
        page_index = int(item.get("page_idx", -1))
        if is_centered_single_line_caption(item, page_widths.get(page_index)):
            centered_caption_blocks.add(block.block_id)
        # Shared with the overlay planner so the height it measures is the
        # height this bridge draws.
        block.font_size_pt, block.leading_em = local_block_typography(
            item, block.font_size_pt, block.leading_em
        )
        if role == "heading":
            block.font_weight = "bold"
        floor = (
            7
            if role == "footnote"
            else (
                8
                if role == "caption"
                else (9.4 if heading_level == 1 else 9.0) if role == "heading" else 9
            )
        )
        override = item.get("render_override") or {}
        override_floor = override.get("minimum_font_pt")
        if override_floor is not None and role not in {
            "footnote",
            "caption",
            "heading",
        }:
            floor = max(8.0, min(floor, float(override_floor)))
        block.fit_min_font_size_pt = floor
        # Literal prose must use the same measured fit as prose with formulas.
        # Upstream plain blocks otherwise ignore the box height after the local
        # readable-font floor is applied and silently run into the next block.
        block.render_kind = "markdown"
        block.fit_to_box = True
        source_caption_leading = (
            caption_leading_em(item, block.font_size_pt) if role == "caption" else None
        )
        block.fit_min_leading_em = (
            0.70
            if role == "heading"
            else (
                source_caption_leading
                if source_caption_leading is not None
                else (
                    CAPTION_MIN_LEADING_EM
                    if role == "caption"
                    else max(0.20, min(block.leading_em, 0.35))
                )
            )
        )
        block.inner_bbox = (
            *block.inner_bbox[:3],
            max(block.inner_bbox[3], block.cover_bbox[3]),
        )
        block.fit_max_height_pt = max(1, block.cover_bbox[3] - block.inner_bbox[1])
        if override.get("leading_em") is not None:
            min_lead = CAPTION_MIN_LEADING_EM if role == "caption" else 0.20
            block.leading_em = max(
                min_lead, min(block.leading_em, float(override["leading_em"]))
            )
            block.fit_min_leading_em = min(block.fit_min_leading_em, block.leading_em)
        if override.get("fit_min_leading_em") is not None:
            min_lead = CAPTION_MIN_LEADING_EM if role == "caption" else 0.20
            block.fit_min_leading_em = max(
                min_lead, min(block.leading_em, float(override["fit_min_leading_em"]))
            )
        if override.get("content_bbox"):
            block.inner_bbox = tuple(override["content_bbox"])
            block.fit_max_height_pt = block.inner_bbox[3] - block.inner_bbox[1]
        elif not override and item["item_id"] in caption_bottoms:
            bottom = caption_bottoms[item["item_id"]]
            x0, top, x1, _ = item["bbox"]
            block.inner_bbox = (x0, top, x1, bottom)
            block.fit_max_height_pt = bottom - top
            block.fit_min_leading_em = min(
                block.fit_min_leading_em, CAPTION_RULE_MIN_LEADING_EM
            )
            floor = caption_font_floor(item)
            block.fit_min_font_size_pt = floor
        if item["item_id"] in centered_caption_hang_blocks:
            x0, top, x1, bottom = block.inner_bbox
            hanging_center_shift = typst_hanging_punctuation_center_shift_pt(
                centered_caption_hang_blocks[item["item_id"]], block.font_size_pt
            )
            block.inner_bbox = (
                x0 - hanging_center_shift,
                top,
                x1 - hanging_center_shift,
                bottom,
            )
        render_blocks.setdefault(int(item["page_idx"]), {})[item["item_id"]] = {
            "paragraph_id": item["item_id"],
            "content_bbox": list(block.inner_bbox),
            "cover_bbox": list(block.cover_bbox),
            "requested_font_pt": block.font_size_pt,
            "requested_leading_em": block.leading_em,
            "minimum_font_pt": floor,
            "layout_role": role,
            "heading_level": heading_level if role == "heading" else None,
        }

        if payload["item"].get("inline_math") and block.render_kind != "markdown":
            block.render_kind = "markdown"
            block.fit_to_box = True
        return block

    emit.payload_to_render_block = emit_with_native_math
    render_model.build_item_render_markdown = markdown
    dictionary = (
        "#let pdfm_assets = ("
        + ",".join(
            f'"{name}": "{escape_typst_string(svg)}"' for name, svg in assets.items()
        )
        + ",)"
        if assets
        else "#let pdfm_assets = (:)"
    )
    helpers = [dictionary, INLINE_IMAGE_HELPER]

    def adapt(text):
        text = text.replace(
            "set text(",
            'set text(top-edge: "bounds", bottom-edge: "bounds", lang: "zh", ',
        )
        text = text.replace(
            'fit_height: none, weight: "regular", eps: 0.08pt) = {',
            'fit_height: none, weight: "regular", paragraph_align: left, first_indent: 0pt, eps: 0.08pt) = {',
        )
        text = text.replace(
            "fit_height: none, eps: 0.08pt) = {",
            "fit_height: none, paragraph_align: left, first_indent: 0pt, eps: 0.08pt) = {",
        )
        text = text.replace(
            "set par(leading: leading)",
            "set par(leading: leading, justify: paragraph_align != center)",
        )
        text = text.replace(
            "cmarker.render(markdown, math: mitex)",
            "if paragraph_align == center { align(center, cmarker.render(markdown, math: mitex)) } "
            "else if first_indent > 0pt { par(first-line-indent: (amount: first_indent, all: true), "
            "cmarker.render(markdown, math: mitex)) } else { cmarker.render(markdown, math: mitex) }",
        )
        text = text.replace("5.4pt", "min_size").replace("4.8pt", "min_size")
        text = text.replace("min_size - 1.6pt", "min_size").replace(
            "fallback_min_size - 1.2pt", "min_size"
        )
        text = text.replace("fallback_min_leading - 0.08em", "min_leading").replace(
            "min_leading - 0.12em", "min_leading"
        )
        return text.replace(
            "math: mitex)",
            "math: mitex, raw-typst: false, scope: (image: pdfm_inline_image))",
        )

    for module, builder_name in (
        (source_builder, "_build_typst_block"),
        (emitter, "_build_layout_block"),
    ):
        original_helpers = module._fit_markdown_typst_helpers
        original_builder = getattr(module, builder_name)
        module._fit_markdown_typst_helpers = (
            lambda original=original_helpers: helpers
            + [adapt(line) for line in original()]
        )

        def build(block_id, block, *, original=original_builder):
            text = adapt(original(block_id, block))
            if block.block_id in baseline_pages:
                baseline_variables[block_id.replace("-", "_") + "_body"] = (
                    baseline_pages[block.block_id],
                    block.block_id,
                )
            fit_option = None
            if block.block_id in block_indents:
                fit_option = f"first_indent: {block_indents[block.block_id]:.4f}pt"
            elif block.block_id in centered_caption_blocks:
                fit_option = "paragraph_align: center"
            if fit_option:
                variable = re.escape(block_id.replace("-", "_"))
                pattern = rf"(^#let {variable}_body = block\([^\n]*?pdftr_fit_markdown\({variable}_md,[^\n)]*)(\))"
                text, replacements = re.subn(
                    pattern,
                    lambda m: f"{m[1]}, {fit_option}{m[2]}",
                    text,
                    count=1,
                    flags=re.MULTILINE,
                )
                if not replacements:
                    raise ValueError(
                        f"Could not apply source alignment to {block.block_id}"
                    )
            if block.block_id in text_fills:
                text = apply_text_fill(text, text_fills[block.block_id])
            if conditions and block.block_id in conditions:
                from pdf2zh.retain_overlay_marks import tag_typst_block

                text = tag_typst_block(text, block.block_id)
            return text

        setattr(module, builder_name, build)
    # The vertical flow planner asks Typst how tall a paragraph really is. That
    # measurement must describe the adapted body above, otherwise the numbers
    # would describe a document this bridge never renders.
    source_builder.set_generated_source_adapter(adapt)


def align_flush_paragraph(payload):
    """Place flush body text at its native left edge using the measured width."""
    item = payload["item"]
    if item.get("layout_role") != "paragraph" or item.get("render_override"):
        return payload
    bbox = item.get("bbox")
    lines = [line.get("bbox") for line in item.get("lines", [])]
    if (
        not _valid_bbox(bbox)
        or len(lines) < 2
        or not all(_valid_bbox(line) for line in lines)
        or any(abs(line[0] - bbox[0]) > 1 for line in lines)
    ):
        return payload
    left, top, right, bottom = payload["inner_bbox"]
    inset = left - bbox[0]
    cover = payload["cover_bbox"]
    if inset <= 0 or bbox[0] < cover[0] or top < cover[1]:
        return payload
    return {**payload, "inner_bbox": [bbox[0], top, right - inset, bottom]}


def expand_heading_content_boxes(payloads, *, obstacles, page_width, page_height):
    """Use verified column whitespace to fit short, left-aligned headings.

    Only the renderer's inner content box grows. The source bbox and white
    cover stay untouched, preserving nearby source ink and figure geometry.
    """
    if page_width is None or page_height is None:
        return

    paragraph_boxes = []
    for payload in payloads:
        item = payload.get("item", {})
        bbox = item.get("bbox")
        if item.get("layout_role") != "paragraph" or not _valid_bbox(bbox):
            continue
        paragraph_boxes.append(tuple(map(float, bbox)))

    for payload in payloads:
        item = payload.get("item", {})
        override = item.get("render_override") or {}
        if item.get("layout_role") != "heading" or override.get("content_bbox"):
            continue
        source_bbox = item.get("bbox")
        inner_bbox = payload.get("inner_bbox")
        if not _valid_bbox(source_bbox) or not _valid_bbox(inner_bbox):
            continue
        source_bbox = tuple(map(float, source_bbox))
        inner_bbox = list(map(float, inner_bbox))
        x0, y0, x1, y1 = source_bbox
        source_width = x1 - x0
        if (
            source_width <= 0
            or y0 < 36
            or y1 > float(page_height) - 36
            or _is_numbered_heading(item.get("source_text", ""))
        ):
            continue

        neighbor_min_width_ratio = (
            HEADING_MIN_WIDTH_RATIO
            if override.get("source_section_anchor") is True
            else 2.0
        )
        aligned_paragraphs = [
            box
            for box in paragraph_boxes
            if abs(box[0] - x0) <= HEADING_COLUMN_ORIGIN_TOLERANCE_PT
            and box[2] - box[0]
            >= max(HEADING_MIN_COLUMN_WIDTH_PT, source_width * neighbor_min_width_ratio)
        ]
        if len(aligned_paragraphs) < 2:
            continue

        above = [
            box
            for box in aligned_paragraphs
            if box[3] <= y0 and y0 - box[3] <= HEADING_NEARBY_PARAGRAPH_GAP_PT
        ]
        below = [
            box
            for box in aligned_paragraphs
            if box[1] >= y1 and box[1] - y1 <= HEADING_NEARBY_PARAGRAPH_GAP_PT
        ]
        if not above or not below:
            continue

        nearest_above = max(above, key=lambda box: box[3])
        nearest_below = min(below, key=lambda box: box[1])
        column_right = min(nearest_above[2], nearest_below[2])
        expanded_right = min(
            column_right - HEADING_COLUMN_EDGE_INSET_PT,
            float(page_width) - HEADING_COLUMN_EDGE_INSET_PT,
        )
        if expanded_right - x0 < source_width * HEADING_MIN_WIDTH_RATIO:
            continue

        expanded_y0 = y0 - HEADING_CONTENT_GUARD_PT
        expanded_y1 = y1 + HEADING_CONTENT_GUARD_PT
        blocker_right_edges = []
        for box in paragraph_boxes:
            if _overlaps_vertical_band(box, expanded_y0, expanded_y1):
                blocker_right_edges.append(box)
        for obstacle in obstacles:
            if not _valid_bbox(obstacle):
                continue
            box = tuple(map(float, obstacle))
            if _bbox_is_within(box, source_bbox, tolerance=HEADING_CONTENT_GUARD_PT):
                continue
            if _overlaps_vertical_band(box, expanded_y0, expanded_y1):
                blocker_right_edges.append(box)

        for blocker in blocker_right_edges:
            blocker_x0 = blocker[0]
            blocker_x1 = blocker[2]
            if blocker_x1 <= x1 or blocker_x0 >= expanded_right:
                continue
            expanded_right = min(expanded_right, blocker_x0 - HEADING_OBSTACLE_GAP_PT)

        if expanded_right <= inner_bbox[2] + HEADING_OBSTACLE_GAP_PT:
            continue
        content_left = inner_bbox[0]
        content_top, content_bottom = inner_bbox[1], inner_bbox[3]
        if override.get(
            "source_section_anchor"
        ) is True and _source_section_vertical_box_clear(
            source_bbox, paragraph_boxes, obstacles
        ):
            # Give a verified one-line section label its entire original source
            # slot. The cover remains the original bbox, so this adds no paint
            # area over neighboring text or artwork.
            content_left = x0
            content_top, content_bottom = y0, y1
        payload["inner_bbox"] = [
            content_left,
            content_top,
            expanded_right,
            content_bottom,
        ]


def _source_section_vertical_box_clear(source_bbox, paragraph_boxes, obstacles):
    """Whether the source label's own vertical bbox is clear for full-size text."""
    if obstacles is None:
        return False
    x0, y0, x1, y1 = source_bbox
    if any(
        box[0] < x1 and box[2] > x0 and _overlaps_vertical_band(box, y0, y1)
        for box in paragraph_boxes
    ):
        return False
    for obstacle in obstacles:
        if not _valid_bbox(obstacle):
            continue
        box = tuple(map(float, obstacle))
        if _bbox_is_within(box, source_bbox, tolerance=HEADING_CONTENT_GUARD_PT):
            continue
        if box[0] < x1 and box[2] > x0 and _overlaps_vertical_band(box, y0, y1):
            return False
    return True


def _source_slot_cursor_height(payload, height, vertical_flow):
    """Reserve a heading at its minimum supported size when its box requires it."""
    item = payload.get("item") or {}
    override = item.get("render_override") or {}
    geometry_overrides = set(override)
    if override.get("source_section_anchor") is True:
        geometry_overrides -= {"maximum_font_pt", "source_section_anchor"}
    if (
        item.get("layout_role") != "heading"
        or item.get("inline_math")
        or geometry_overrides
    ):
        return vertical_flow.flow_cursor_height_pt(height)

    font_size = float(
        payload.get("render_font_size_pt") or payload.get("font_size_pt") or 0
    )
    if font_size <= 0:
        return vertical_flow.flow_cursor_height_pt(height)
    try:
        heading_level = int(item.get("heading_level", 2) or 2)
    except (TypeError, ValueError):
        heading_level = 2
    minimum_font = 9.4 if heading_level == 1 else 9.0
    minimum_font = min(font_size, minimum_font)
    minimum_height = height * minimum_font / font_size
    # This heading is drawn in its original fixed-height Typst box, which
    # already enforces the minimum font. Keep relative headroom, without the
    # extra cursor pad used when moving paragraphs through a column.
    safety = getattr(vertical_flow, "FLOW_HEIGHT_SAFETY", 1.02)
    return max(1.0, minimum_height) * safety


SOURCE_SLOT_MAX_MEASURED_SPILL_PT = 0.5


def _measured_spill_fits_before_next(payload, next_payload, height, obstacles):
    """Accept tiny measured paragraph spill only when the next source slot clears it."""
    item = payload.get("item") or {}
    if (
        item.get("layout_role") != "paragraph"
        or item.get("inline_math")
        or item.get("render_override")
        or obstacles is None
    ):
        return False
    top = float(payload["inner_bbox"][1])
    measured_bottom = top + float(height)
    spill = measured_bottom - float(payload["cover_bbox"][3])
    next_top = float(next_payload["inner_bbox"][1])
    if spill > SOURCE_SLOT_MAX_MEASURED_SPILL_PT or measured_bottom + 2 > next_top:
        return False
    x0, x1 = float(payload["inner_bbox"][0]), float(payload["inner_bbox"][2])
    for obstacle in obstacles:
        if not _valid_bbox(obstacle):
            continue
        ox0, oy0, ox1, oy1 = map(float, obstacle)
        if x0 < ox1 and x1 > ox0 and top < oy1 and measured_bottom > oy0:
            return False
    return True


def column_fits_source_slots(column, heights, vertical_flow, obstacles=None):
    """Keep a column at its source tops when each block fits its source slot."""
    previous_cover_bottom = None
    for position, payload in enumerate(column):
        index = payload["index"]
        height = heights.get(index)
        if height is None or height <= 0:
            return False

        top = payload["inner_bbox"][1]
        available = payload["cover_bbox"][3] - top
        if _source_slot_cursor_height(payload, height, vertical_flow) > available:
            next_payload = column[position + 1] if position + 1 < len(column) else None
            is_measured = height != vertical_flow.payload_height_pt(payload)
            if (
                next_payload is None
                or not is_measured
                or not _measured_spill_fits_before_next(
                    payload, next_payload, height, obstacles
                )
            ):
                return False
        if (
            previous_cover_bottom is not None
            and top < previous_cover_bottom - vertical_flow.FLOW_NEIGHBOUR_TOLERANCE_PT
        ):
            return False
        previous_cover_bottom = payload["cover_bbox"][3]
    return True


def plan_source_aligned_columns(
    payloads,
    *,
    heights,
    obstacles,
    vertical_flow,
    fallback_plan,
    page_height=None,
    expanded_bounds=None,
):
    """Use original paragraph tops unless a source column cannot fit there."""
    plan = {}
    for column in vertical_flow.group_flow_columns(payloads):
        if column_fits_source_slots(
            column, heights, vertical_flow, obstacles=obstacles
        ):
            continue
        if page_height and _terminal_paragraph_fits(
            column, payloads, heights, page_height, obstacles, vertical_flow
        ):
            continue
        fallback = fallback_plan(column, heights=heights, obstacles=obstacles)
        plan.update(fallback)
    if plan and page_height and obstacles is not None:
        _restore_fitting_paragraphs(
            plan,
            payloads,
            heights,
            obstacles,
            vertical_flow,
            page_height,
            expanded_bounds=expanded_bounds,
        )
    return plan


def _single_row_numbered_heading(item):
    if item.get("layout_role") not in {"heading", "title"} or not _is_numbered_heading(
        item.get("source_text", "")
    ):
        return False
    # Publishers sometimes place the section number and label in separate
    # text runs. Compare their native vertical bounds to recognize one row.
    boxes = [line.get("bbox") for line in item.get("lines", [])]
    return bool(
        boxes
        and all(_valid_bbox(box) for box in boxes)
        and all(
            abs(box[1] - boxes[0][1]) <= 0.5 and abs(box[3] - boxes[0][3]) <= 0.5
            for box in boxes
        )
    )


def _restore_fitting_paragraphs(
    plan,
    payloads,
    heights,
    obstacles,
    vertical_flow,
    page_height,
    *,
    expanded_bounds=None,
):
    """Restore individual measured paragraphs when their source slots remain clear."""
    occupied = {}
    for block in payloads:
        index = block["index"]
        left, top, right, bottom = block["inner_bbox"]
        actual_top = plan.get(index, top)
        height = heights.get(index)
        if not height or height <= 0:
            return
        # A moved block can still draw through the bottom of its source box.
        occupied[index] = fitz.Rect(
            left,
            actual_top,
            right,
            max(
                bottom,
                block["cover_bbox"][3],
                actual_top + vertical_flow.flow_cursor_height_pt(height),
            ),
        )

        override = (block.get("item") or {}).get("render_override") or {}
        if _valid_bbox(override.get("content_bbox")):
            occupied[index] |= fitz.Rect(override["content_bbox"])

    def clear(index, target):
        return not any(
            target.intersects(fitz.Rect(box)) for box in obstacles
        ) and not any(
            target.intersects(box) for other, box in occupied.items() if other != index
        )

    # Resolve lower neighbours first so earlier blocks can reclaim the space
    # above them without changing reading order or crossing another column.
    for block in sorted(
        payloads, key=lambda entry: entry["inner_bbox"][1], reverse=True
    ):
        index = block["index"]
        item = block.get("item") or {}
        left, top, right, _ = block["inner_bbox"]
        numbered_heading = _single_row_numbered_heading(item)
        if (
            index not in plan
            or plan[index] >= top
            or item.get("render_override")
            or (item.get("layout_role") != "paragraph" and not numbered_heading)
            or heights[index] == vertical_flow.payload_height_pt(block)
        ):
            continue
        native_box = item.get("bbox")
        if _valid_bbox(native_box):
            top = min(top, max(native_box[1], block["cover_bbox"][1]))
        if plan[index] >= top:
            continue
        bottom = top + vertical_flow.flow_cursor_height_pt(heights[index])
        slot_bottom = min(page_height, block["cover_bbox"][3])
        if top < 0:
            continue
        # Short numbered headings may have a source box barely taller than
        # their glyphs. Allow measured headroom only in clear space below.
        if numbered_heading:
            slot_bottom = min(
                page_height, slot_bottom + 0.25 * block.get("render_font_size_pt", 0)
            )
        # Some translated paragraphs need less than one extra line of height.
        # Keep the source top if the measured body fits the clear gap below it.
        # The shared collision check proves the extension before the emitter uses it.
        extend = (
            expanded_bounds is not None
            and item.get("item_id")
            and item.get("layout_role") == "paragraph"
            and not item.get("inline_math")
            and 0 < bottom - slot_bottom <= block.get("render_font_size_pt", 0)
            and bottom + 1 <= page_height
            and clear(
                index,
                fitz.Rect(
                    min(left, block["cover_bbox"][0]),
                    top,
                    max(right, block["cover_bbox"][2]),
                    bottom + 1,
                ),
            )
        )
        if bottom > slot_bottom and not extend:
            compact = block.get("compact_height_pt")
            if compact is None:
                continue
            if top + vertical_flow.flow_cursor_height_pt(compact) > slot_bottom:
                # The available source height is too small even at compact
                # leading. Reclaim only the measured deficit above it, within
                # one text line, and check that entire rectangle for collisions.
                shortfall = bottom - slot_bottom
                if not _valid_bbox(native_box) or shortfall > block.get(
                    "render_font_size_pt", 0
                ):
                    continue
                top -= shortfall
                if top < 0 or top <= plan[index]:
                    continue
            # Typst picks the largest fitting typography; reserve the entire
            # slot rather than just the height at the smaller leading.
            bottom = slot_bottom
        target = fitz.Rect(left, top, right, bottom + 1)
        if not extend and not clear(index, target):
            continue
        if extend:
            expanded_bounds[(item.get("page_idx"), item["item_id"])] = (top, bottom)
            plan[index] = top
        elif top == block["inner_bbox"][1]:
            del plan[index]
        else:
            plan[index] = top
        occupied[index].y0 = top
        occupied[index].y1 = max(occupied[index].y1, bottom)


def _terminal_paragraph_fits(
    column, payloads, heights, page_height, obstacles, vertical_flow
):
    """Keep a fitting prefix if the final paragraph needs only clear space below its slot."""
    if len(column) < 2 or any(
        block.get("item", {}).get("layout_role") != "paragraph" for block in column
    ):
        return False
    tail = column[-1]
    if tail["item"].get("inline_math") or tail["item"].get("render_override"):
        return False
    height = heights.get(tail["index"])
    font_size = tail.get("render_font_size_pt", 0)
    if not height or height <= 0 or not font_size or obstacles is None:
        return False

    x0, top, x1, _ = tail["inner_bbox"]
    bottom = top + vertical_flow.flow_cursor_height_pt(height)
    spill = bottom - tail["cover_bbox"][3]
    if (
        not 0 < spill <= font_size
        or bottom + 1 > page_height
        or top < column[-2]["cover_bbox"][3]
        or not column_fits_source_slots(column[:-1], heights, vertical_flow)
    ):
        return False

    # The upstream planner supplies its estimate when Typst has no measurement.
    if any(
        heights[block["index"]] == vertical_flow.payload_height_pt(block)
        for block in column
    ):
        return False
    if any(
        x0 < obstacle[2]
        and x1 > obstacle[0]
        and top < obstacle[3]
        and bottom + 1 > obstacle[1]
        for obstacle in obstacles
    ):
        return False
    # Other columns may be moved by their own plans. Keep this optimization
    # within an isolated horizontal band so those plans cannot collide.
    indices = {block["index"] for block in column}
    return not any(
        x0 < block["inner_bbox"][2] and x1 > block["inner_bbox"][0]
        for block in payloads
        if block["index"] not in indices
    )


def _valid_bbox(bbox):
    return (
        isinstance(bbox, (list, tuple))
        and len(bbox) == 4
        and all(math.isfinite(float(value)) for value in bbox)
        and float(bbox[2]) > float(bbox[0])
        and float(bbox[3]) > float(bbox[1])
    )


def _is_numbered_heading(text):
    return bool(
        re.match(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+|[IVXLCDM]+[.)]\s+)", text, re.I)
    )


def _overlaps_vertical_band(bbox, top, bottom):
    return bbox[1] < bottom and bbox[3] > top


def _bbox_is_within(bbox, container, *, tolerance=0.0):
    return (
        bbox[0] >= container[0] - tolerance
        and bbox[1] >= container[1] - tolerance
        and bbox[2] <= container[2] + tolerance
        and bbox[3] <= container[3] + tolerance
    )


def source_obstacles_with_rules(page, covers, obstacles):
    """Keep thin source separators visible when paragraphs move upward."""
    result = list(obstacles)
    for rule in audit_module().preserved_horizontal_rules(page, covers):
        left, top, right, bottom = rule
        padded = (left, top - 1, right, bottom + 1)
        if padded not in result:
            result.append(padded)
    return result


def caption_bottoms_above_rules(page, items):
    """Leave clearance above a nearby rule aligned with the source caption."""
    boxes = {
        item["item_id"]: fitz.Rect(item["bbox"])
        for item in items
        if _valid_bbox(item.get("bbox"))
    }
    captions = [
        item
        for item in items
        if item.get("layout_role") == "caption" and item["item_id"] in boxes
    ]
    if not captions:
        return {}
    rules = audit_module().preserved_horizontal_rules(page)
    bottoms = {}
    for item in captions:
        ident = item["item_id"]
        x0, y0, x1, y1 = boxes[ident]
        below = [
            top
            for left, top, right, _ in rules
            if CAPTION_RULE_CLEARANCE_PT <= top - y1 <= CAPTION_RULE_GAP_PT
            and min(x1, right) - max(x0, left) >= (x1 - x0) * 0.8
        ]
        if not below:
            continue
        bottom = min(below) - CAPTION_RULE_CLEARANCE_PT
        expanded = fitz.Rect(x0, y0, x1, bottom)
        if any(
            other != ident and expanded.intersects(bounds)
            for other, bounds in boxes.items()
        ):
            continue
        bottoms[ident] = bottom
    return bottoms


def split_flow_columns_at_layout_anchors(columns, *, heights, top_tolerance_pt=3.0):
    """Keep the first aligned row of new two-column regions at its source top.

    A page may switch from a single-column abstract to a two-column body. If
    the right column is treated as a continuation of the abstract, its shorter
    translation can move above the left-column body that starts on the same
    source row. Split that right-column flow at the aligned row so later
    paragraphs can still compact beneath it. Long translations keep the
    original flow so they can use the space above the source row.
    """
    payloads = [payload for column in columns for payload in column]
    aligned_rows = set()
    for index, payload in enumerate(payloads):
        item = payload.get("item", {})
        bbox = item.get("bbox")
        region = item.get("local_region")
        if item.get("layout_role") != "paragraph" or not bbox or region is None:
            continue
        for other in payloads[index + 1 :]:
            other_item = other.get("item", {})
            other_bbox = other_item.get("bbox")
            other_region = other_item.get("local_region")
            if (
                other_item.get("layout_role") != "paragraph"
                or not other_bbox
                or other_region is None
                or other_region == region
                or abs(float(bbox[1]) - float(other_bbox[1])) > top_tolerance_pt
            ):
                continue
            if min(float(bbox[2]), float(other_bbox[2])) <= max(
                float(bbox[0]), float(other_bbox[0])
            ):
                aligned_rows.update((payload["index"], other["index"]))

    result = []
    for column in columns:
        segment = []
        for payload in column:
            item = payload.get("item", {})
            index = payload["index"]
            if (
                segment
                and index in aligned_rows
                and _flow_anchor_fits(payload, heights.get(index))
            ):
                previous_region = segment[-1].get("item", {}).get("local_region")
                current_region = item.get("local_region")
                if (
                    previous_region is not None
                    and current_region is not None
                    and previous_region != current_region
                ):
                    result.append(segment)
                    segment = []
            segment.append(payload)
        if segment:
            result.append(segment)
    return result


def _flow_anchor_fits(payload, height):
    """Keep upstream flow when the text needs substantially more height."""
    if height is None or height <= 0:
        return False
    available = payload["cover_bbox"][3] - payload["inner_bbox"][1]
    font_size = payload["render_font_size_pt"]
    leading = payload["render_leading_em"]
    # Multi-line text can reclaim a little space by tightening its leading.
    # Cap the allowance below one line so longer text can still flow upward.
    extra = (
        min(available * 0.08, font_size / 2)
        if leading > 0.35 and height >= 2 * font_size
        else 0
    )
    return available > 0 and height <= available + extra


def audit_module():
    import importlib.util

    loader = importlib.util.spec_from_file_location(
        "retain_audit", Path(__file__).with_name("retain_audit.py")
    )
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def capture_translation_layers(work, layer_paths, *, source=None, conditions=None):
    """Capture the exact PDF passed to source overlay, before compositing."""
    import shutil
    from services.rendering.typst import overlay_ops, overlay_book, page_ops

    original = page_ops.overlay_pages_from_single_pdf

    def bind_overlay(path, items):
        if not conditions:
            return path
        active = {
            item["item_id"]: conditions[item["item_id"]]
            for item in items
            if item.get("item_id") in conditions
        }
        if not active:
            return path
        from pdf2zh.retain_overlay_marks import bind_translation_scopes

        path = Path(path)
        bound = path.with_name(f"{path.stem}-layers.pdf")
        if bind_translation_scopes(path, source, active, bound) != active.keys():
            raise ValueError(
                "Typst output did not retain the expected translation layer anchors"
            )
        return bound

    def capture(doc, ordered_page_indices, translated_pages, overlay_pdf_path, **kw):
        overlay_pdf_path = bind_overlay(
            overlay_pdf_path,
            (
                item
                for index in ordered_page_indices
                for item in translated_pages[index]
            ),
        )
        dest = work / "translation-layers" / ("book-" + str(len(layer_paths)) + ".pdf")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(overlay_pdf_path, dest)
        for number, index in enumerate(ordered_page_indices):
            layer_paths[index] = (str(dest), number)
        return original(
            doc, ordered_page_indices, translated_pages, overlay_pdf_path, **kw
        )

    overlay_ops.overlay_pages_from_single_pdf = capture
    overlay_book.overlay_pages_from_single_pdf = capture
    original_page = overlay_book.compile_page_overlay_pdf

    def single(*a, **kw):
        path = original_page(*a, **kw)
        items = kw.get("translated_items", a[2] if len(a) > 2 else ())
        if items:
            path = bind_overlay(path, items)
            index = int(items[0]["page_idx"])
            dest = work / "translation-layers" / f"page-{index}.pdf"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            layer_paths[index] = (str(dest), 0)
        return path

    overlay_book.compile_page_overlay_pdf = single
    overlay_ops.compile_page_overlay_pdf = single


def formula_locations(work):
    import os, subprocess, shutil

    positions = {}
    default_typst = work_root() / "retain-runtime/bin/typst"
    typst_cmd = os.environ.get("TYPST_BIN") or (
        str(default_typst)
        if default_typst.exists()
        else shutil.which("typst") or "typst"
    )
    for path in work.glob("typst/**/*.typ"):
        result = subprocess.run(
            [
                typst_cmd,
                "query",
                "--root",
                str(Path("/")),
                str(path),
                "<pdfm_formula>",
                "--field",
                "value",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            continue
        try:
            for record in json.loads(result.stdout):
                if record.get("kind") != "formula":
                    continue

                def points(value):
                    return float(str(value).removesuffix("pt"))

                if "bbox" in record:
                    b = [points(v) for v in record["bbox"]]
                    positions.setdefault(record["asset"], []).append(b)
                elif "position" in record and "dimensions" in record:
                    pos = record["position"]
                    dim = record["dimensions"]
                    x, y = points(pos["x"]), points(pos["y"])
                    w, h = points(dim["width"]), points(dim["height"])
                    shift = (
                        points(record["shift"])
                        if "shift" in record
                        else (-0.35 * h if record.get("is_super") else 0.0)
                    )
                    positions.setdefault(record["asset"], []).append(
                        [x, y - 0.82 * h + shift, x + w, y + 0.18 * h + shift]
                    )
        except (ValueError, KeyError, TypeError):
            continue
    return positions


def prepare_render_source(spec, work):
    """Remove only explicitly marked draft watermark objects from a copy.

    The original PDF and the horizontal ARTICLE IN PRESS header stay intact.
    Removing rectangular regions could damage scientific text, so never do it.
    """
    import fitz, pikepdf

    selected = []
    with fitz.open(spec["source"]) as source:
        for index in spec["pages"]:
            page = source[int(index)]
            found = [
                s["text"].strip()
                for b in page.get_text("dict")["blocks"]
                for l in b.get("lines", [])
                for s in l["spans"]
                if s["size"] >= 25 and tuple(l["dir"]) != (1.0, 0.0)
            ]
            if found and all(
                re.sub(r"\s+", "", t).upper() == "ARTICLEINPRESS" for t in found
            ):
                selected.append(int(index))
    if not selected:
        return Path(spec["source"]), 0
    path = work / "render-source.pdf"
    removed = 0
    with pikepdf.open(spec["source"]) as pdf:
        for index in selected:
            instructions = pikepdf.parse_content_stream(pdf.pages[index])
            output = []
            skipped = 0
            for instruction in instructions:
                if not isinstance(instruction, pikepdf.ContentStreamInstruction):
                    if not skipped:
                        output.append(instruction)
                    continue
                operands, operator = instruction
                op = str(operator)
                if skipped:
                    if op in {"BDC", "BMC"}:
                        skipped += 1
                    elif op == "EMC":
                        skipped -= 1
                    continue
                if (
                    op == "BDC"
                    and len(operands) == 2
                    and str(operands[0]) == "/Artifact"
                    and isinstance(operands[1], pikepdf.Dictionary)
                    and str(operands[1].get("/Subtype", "")) == "/Watermark"
                    and "/AsposeTag" in operands[1]
                ):
                    skipped = 1
                    removed += 1
                    continue
                output.append(instruction)
            if skipped:
                raise RuntimeError("PDF 水印对象边界不完整，已停止排版")
            pdf.pages[index].Contents = pdf.make_stream(
                pikepdf.unparse_content_stream(output)
            )
        pdf.save(path)
    return path, removed


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    repo = Path(sys.argv[2]).resolve()
    sys.path.insert(0, str(repo / "backend/scripts"))
    import fitz
    from services.translation.ocr.models import TextItem
    from services.translation.payload.template_records import build_translation_record
    from services.translation.payload import (
        save_translations,
        write_translation_manifest,
    )
    from runtime.pipeline.render_stage import run_render_stage

    root = Path(spec["mono"]).parent / "retain-work/translations"
    root.mkdir(parents=True, exist_ok=True)
    render_spec = spec
    render_input = Path(spec["source"])
    layer_source = prepare_layer_source(render_input, root.parent / "source-layers.pdf")
    if layer_source is not None:
        render_input = layer_source.working
    unrotated_input = root.parent / "source-unrotated.pdf"
    display_pages = {
        int(index)
        for index, items in spec["pages"].items()
        if any(item.get("layout_frame") == "display" for item in items)
    }
    display_pages.update(
        region["page"] - 1
        for region in spec.get("preserved_regions", ())
        if region.get("layout_frame") == "display"
    )
    rotations = make_rotation_work_copy(
        render_input, unrotated_input, display_pages=display_pages
    )
    if rotations is not None:
        render_input = unrotated_input
    if render_input != Path(spec["source"]):
        render_spec = {**spec, "source": str(render_input)}
    import importlib.util

    helper_spec = importlib.util.spec_from_file_location(
        "retain_math", Path(__file__).with_name("retain_math.py")
    )
    math_helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(math_helper)
    assets = {}
    asset_root = root.parent / "formula-assets"
    asset_root.mkdir(parents=True, exist_ok=True)
    render_pages = {}
    from pdf2zh.retain_citation_text import keep_linked_authors_together

    with fitz.open(render_input) as source:
        for index, items in spec["pages"].items():
            page = source[int(index)]
            page_items = promote_body_section_labels(
                items, page_width=page.rect.width, page_height=page.rect.height
            )
            if rotations is None and layer_source is None:
                page_items = keep_linked_authors_together(page, page_items)
            render_pages[index] = page_items
            for item in render_pages[index]:
                for m in item.get("inline_math", []):
                    name = f"math-{index}-{m['token'][1:-1]}"
                    m["asset"] = name
                    path = asset_root / (name + ".svg")
                    math_helper.export_math_svg(page, m["bbox"], path)
                    assets[name] = path.read_text()
    render_spec = {**render_spec, "pages": render_pages}
    render_blocks, layer_paths = {}, {}
    conditions = {}
    covers = None
    if layer_source is not None:
        from pdf2zh.retain_layer_masks import ConditionalCovers
        from pdf2zh.retain_source_layers import source_layer_conditions

        conditions = source_layer_conditions(render_input, render_pages)
        if conditions:
            covers = ConditionalCovers(conditions, f"{layer_source.key[1:]}Cover")
            covers.install()
    install_local_rendering(
        assets, render_blocks, render_input, render_spec["pages"], conditions=conditions
    )
    from runtime.pipeline import render_stage

    render_stage.default_typst_temp_root = lambda output: root.parent / "typst"
    capture_translation_layers(
        root.parent, layer_paths, source=render_input, conditions=conditions
    )
    paths = {}
    for index, items in render_spec["pages"].items():
        records = []
        for item in items:
            if not item.get("translated_text", "").strip():
                continue  # Failed nodes keep source ink intact in the diagnostic PDF.
            role = item["layout_role"]
            model = TextItem(
                item_id=item["item_id"],
                page_idx=int(index),
                block_idx=item["block_idx"],
                block_type="text",
                bbox=item["bbox"],
                text=item["source_text"],
                segments=[],
                lines=item["lines"],
                block_kind="text",
                layout_role=role,
                semantic_role="body",
                structure_role=(
                    "title"
                    if role == "title"
                    else "section_heading" if role == "heading" else "body"
                ),
                policy_translate=True,
                raw_block_type="text",
                normalized_sub_type="body",
            )
            record = build_translation_record(model, math_mode="placeholder")
            record.update(
                protected_source_text=item["source_text"],
                translation_unit_protected_source_text=item["source_text"],
                protected_translated_text=item["translated_text"],
                translated_text=item["translated_text"],
                translation_unit_protected_translated_text=item["translated_text"],
                translation_unit_translated_text=item["translated_text"],
                final_status="translated",
                formula_map={},
                protected_map={},
                inline_math=item.get("inline_math", []),
                render_override=item.get("render_override", {}),
                heading_level=item.get("heading_level"),
                source_font_size_pt=item.get("source_font_size_pt"),
                local_region=item.get("local_region"),
            )
            records.append(record)
        path = root / f"page-{int(index):04d}.json"
        save_translations(path, records)
        paths[int(index)] = path
    write_translation_manifest(
        root, paths, summary={"adapter": "pdfmathtranslate-local-v1"}
    )
    render_source, watermark_count = prepare_render_source(render_spec, root.parent)
    result = run_render_stage(
        source_pdf_path=render_source,
        translations_dir=root,
        output_pdf_path=Path(spec["mono"]),
        start_page=min(paths),
        end_page=max(paths),
        render_mode="overlay",
        compile_workers=spec["workers"],
        pdf_compress_dpi=0,
    )
    if covers is not None:
        covers.bind(spec["mono"], render_input)
    restore_mono_layers(spec["mono"], layer_source, keep_markers=True)
    from pdf2zh.retain_text_cleanup import cleanup_covered_source_text

    covers_by_page = {}
    with fitz.open(render_source) as source:
        for index, blocks in render_blocks.items():
            image_page = _page_has_large_background_image(source[index])
            # Redaction expands the requested block before drawing its mask.
            # Cleanup also checks that the expanded region was painted white.
            covers_by_page[index] = [
                _renderer_mask_bbox(block["cover_bbox"], image_page=image_page)
                for item_id, block in blocks.items()
                if item_id not in conditions
            ]
    cleanup_pages = {
        index: [item for item in items if item["item_id"] not in conditions]
        for index, items in render_pages.items()
    }
    bound_streams = {}
    result["source_text_cleanup"] = cleanup_covered_source_text(
        render_source,
        spec["mono"],
        cleanup_pages,
        covers_by_page,
        renderer_masks_attested=True,
        bound_streams=bound_streams,
    )
    native_source = layer_source.working if layer_source is not None else spec["source"]
    forms_restored = False
    if rotations is not None:
        restore_rotation_work_output(
            native_source,
            spec["mono"],
            display_pages=display_pages,
            work_source=render_input,
            translated_pages=spec.get("selected_pages"),
        )
    else:
        forms_restored = restore_retain_form_page_tree(
            native_source, spec["mono"], pages=spec.get("selected_pages")
        )
        if not forms_restored:
            restore_retain_links(native_source, spec["mono"])
    restore_mono_layers(spec["mono"], layer_source)
    restore_destination_names(spec["source"], spec["mono"])
    if rotations is None and layer_source is None and not forms_restored:
        from pdf2zh.retain_citation_links import repair_retain_citations

        result["citation_links"] = repair_retain_citations(
            native_source,
            spec["mono"],
            layer_paths,
            bound_streams,
            covers_by_page,
        )
    (root.parent / "render-result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str)
    )
    if spec.get("delivery_mode") != "direct":
        audit = audit_module()
        quality = audit.document_quality(
            render_spec,
            layer_paths,
            {p: list(blocks.values()) for p, blocks in render_blocks.items()},
            formula_positions=formula_locations(root.parent),
        )
        quality["translation_layers"] = {
            str(p): {"path": path, "page_index": idx}
            for p, (path, idx) in layer_paths.items()
        }
        Path(spec["mono"]).parent.joinpath("quality-report.json").write_text(
            json.dumps(quality, ensure_ascii=False, indent=2)
        )
        for page in quality["pages"]:
            folder = (
                Path(spec["mono"]).parent / "page-quality" / f"page-{page['page']:04d}"
            )
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "quality-report.json").write_text(
                json.dumps(page, ensure_ascii=False, indent=2)
            )
        quality["publisher_watermarks_removed"] = watermark_count
        (root.parent / "render-quality.json").write_text(
            json.dumps(quality, ensure_ascii=False, indent=2)
        )
    # Both layout options use the exact mono pages, so no second translation occurs.
    with (
        fitz.open(spec["source"]) as source,
        fitz.open(spec["mono"]) as mono,
        ExitStack() as display_resources,
    ):
        if len(source) != len(mono):
            raise RuntimeError("RetainPDF 输出页数与原文不一致")
        labels_changed = copy_source_page_labels(source, mono)
        outline_changed = copy_source_outline(source, mono)
        if labels_changed or outline_changed:
            mono.saveIncr()
        alternating = spec.get("dual_layout") == "alternating"
        native_pairs = interleave_native_pages(source, mono) if alternating else None
        dual = display_resources.enter_context(
            native_pairs if native_pairs is not None else fitz.open()
        )
        if alternating and native_pairs is None:
            insert_alternating_pdf_pages(source, mono, dual)
        elif not alternating:
            display_source, source_notes, source_forms = display_panel_with_forms(
                source, display_resources
            )
            display_mono, mono_notes, mono_forms = display_panel_with_forms(
                mono, display_resources
            )
            for i in range(len(source)):
                a, b = source[i].rect, mono[i].rect
                page = dual.new_page(
                    width=a.width + b.width, height=max(a.height, b.height)
                )
                if display_source[i].get_contents():
                    page.show_pdf_page(
                        fitz.Rect(0, 0, a.width, a.height), display_source, i
                    )
                if display_mono[i].get_contents():
                    page.show_pdf_page(
                        fitz.Rect(a.width, 0, a.width + b.width, b.height),
                        display_mono,
                        i,
                    )
            copy_side_by_side_page_boundaries(source, mono, dual)
            # show_pdf_page copies page appearance, not link annotations. Add
            # supported links only after every composite page exists so local
            # GOTO destinations can point to their final page indices.
            copy_side_by_side_links(source, mono, dual)
        copy_source_page_labels(source, dual, alternating=alternating)
        copy_source_outline(
            source, dual, layout="alternating" if alternating else "side_by_side"
        )
        if not alternating:
            layered = merge_panel_layers(dual, display_source, display_mono)
            if layered is not dual:
                dual = display_resources.enter_context(layered)
            restored = restore_side_by_side_notes(
                source, mono, dual, (source_notes, mono_notes)
            )
            if restored is not dual:
                dual = display_resources.enter_context(restored)
            restored = restore_side_by_side_forms(
                source, mono, dual, (source_forms, mono_forms)
            )
            if restored is not dual:
                dual = display_resources.enter_context(restored)
        # Equal OCG dictionaries can have distinct visibility and must remain separate.
        dual.save(
            spec["dual"], garbage=2 if has_optional_content(dual) else 4, deflate=True
        )


if __name__ == "__main__":
    main()
