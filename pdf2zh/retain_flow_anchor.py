"""Restore native positions of multiline RetainPDF body paragraphs."""

from __future__ import annotations

import math
import re

from pdf2zh.paragraph_indent import has_first_line_indent, indent_examples

SOURCE_TOP_MARGIN_PT = 1.0
MIN_FULL_COLUMN_WIDTH_RATIO = 0.30
MIN_TOP_INSET_PT = 1.0


def _valid_bbox(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in box
        )
        and box[2] > box[0]
        and box[3] > box[1]
    )


def _source_line_boxes(item):
    raw = item.get("lines")
    if not isinstance(raw, list):
        raw = item.get("source_nodes")
    return [
        tuple(map(float, line["bbox"]))
        for line in raw or ()
        if isinstance(line, dict) and _valid_bbox(line.get("bbox"))
    ]


def is_column_paragraph(item, *, page_width, page_height):
    """Cheap source-only gate used to collect obstacles for eligible pages."""
    bbox = item.get("bbox")
    if (
        item.get("layout_role") != "paragraph"
        or item.get("render_override")
        or page_width is None
        or page_height is None
        or not _valid_bbox(bbox)
    ):
        return False
    try:
        width = float(page_width)
        height = float(page_height)
    except (TypeError, ValueError):
        return False
    if (
        not (math.isfinite(width) and math.isfinite(height))
        or width <= 0
        or height <= 0
    ):
        return False
    x0, y0, x1, y1 = map(float, bbox)
    line_boxes = _source_line_boxes(item)
    return (
        x1 - x0 >= width * MIN_FULL_COLUMN_WIDTH_RATIO
        and 0 <= y0 < y1 <= height
        and len(line_boxes) >= 2
        and line_boxes[-1][1] - line_boxes[0][1] > 1
        and all(b[3] >= a[1] - 0.5 for a, b in zip(line_boxes, line_boxes[1:]))
        and abs(line_boxes[0][1] - y0) <= 0.5
    )


def _overlaps(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _matches_source_line(box, lines):
    return any(max(abs(a - b) for a, b in zip(box, line)) <= 0.5 for line in lines)


def _same_band_hits_other_payloads(payloads, target, band):
    for other in payloads:
        if other is target:
            continue
        other_box = other.get("inner_bbox")
        if _valid_bbox(other_box) and _overlaps(tuple(map(float, other_box)), band):
            return True
    return False


def _clear_source_band(payloads, payload, band, obstacles, line_boxes):
    if _same_band_hits_other_payloads(payloads, payload, band):
        return False
    return not any(
        _valid_bbox(box)
        and _overlaps(box, band)
        and not _matches_source_line(box, line_boxes)
        for box in obstacles
    )


def _source_rows(line_boxes):
    # The parser may expose several spans from one row as separate lines.
    # Each visual row contributes one left edge to the alignment decision.
    rows = []
    for x0, y0, _, y1 in line_boxes:
        if rows and min(y1, rows[-1][2]) - max(y0, rows[-1][1]) > (y1 - y0) / 2:
            old_x, old_y0, old_y1 = rows[-1]
            rows[-1] = (min(old_x, x0), min(old_y0, y0), max(old_y1, y1))
        else:
            rows.append((x0, y0, y1))
    return rows


def column_indent_examples(items, *, page_width, page_height):
    """Collect inset rows followed by two flush rows in the same body column."""
    examples = set()
    for item in items:
        if not is_column_paragraph(
            item, page_width=page_width, page_height=page_height
        ):
            continue
        rows = _source_rows(_source_line_boxes(item))
        left, _, right, _ = item["bbox"]
        examples.update(indent_examples(left, right, rows))
    return examples


def native_first_line_indent(payload, *, page_width, page_height, column_examples=()):
    """Return the missing first-line offset when continuation rows establish a margin."""
    item = payload["item"]
    inner = payload.get("inner_bbox")
    translated = payload.get("translated_text", "")
    if (
        not _valid_bbox(inner)
        or not translated.strip()
        or re.search(r"\n\s*\n", translated)
        or not is_column_paragraph(item, page_width=page_width, page_height=page_height)
    ):
        return 0.0
    rows = _source_rows(_source_line_boxes(item))
    left = item["bbox"][0]
    if inner[0] < left - 0.5 or not has_first_line_indent(
        rows, left, item["bbox"][2], column_examples
    ):
        return 0.0
    return max(0.0, rows[0][0] - inner[0])


def _flush_column_start(line_boxes, left):
    if all(abs(box[0] - left) <= 1 for box in line_boxes):
        # The standard emitter already aligns fully flush runs.
        return False
    rows = _source_rows(line_boxes)
    return (
        len(rows) >= 3
        and abs(rows[0][0] - left) <= 1
        and sum(abs(x - left) <= 1 for x, _, _ in rows) * 3 >= 2 * len(rows)
    )


def _body_column_margins(payloads, page_width, page_height):
    margins = set()
    for payload in payloads:
        item = payload.get("item", {})
        if not is_column_paragraph(
            item, page_width=page_width, page_height=page_height
        ):
            continue
        left, _, right, _ = item["bbox"]
        rows = _source_rows(_source_line_boxes(item))
        flush = [bottom - top for x, top, bottom in rows if abs(x - left) <= 1]
        if len(flush) >= 2:
            margins.add((left, right, sorted(flush)[len(flush) // 2]))
    return margins


def restore_paragraph_source_positions(
    payloads,
    *,
    obstacles,
    page_width,
    page_height,
):
    """Reclaim a clear source band after the planner resolves neighboring blocks.

    Preserve the planner’s vertical placement for flowed blocks. Their horizontal
    source margin can still be reclaimed when the final band is clear.
    """
    if obstacles is None or page_width is None or page_height is None:
        return []
    column_margins = _body_column_margins(payloads, page_width, page_height)
    applied = []
    for payload in payloads:
        item = payload.get("item", {})
        if item.get("layout_role") != "paragraph" or item.get("render_override"):
            continue
        source_bbox = item.get("bbox")
        inner_bbox = payload.get("inner_bbox")
        cover_bbox = payload.get("cover_bbox")
        if not (
            _valid_bbox(source_bbox)
            and _valid_bbox(inner_bbox)
            and _valid_bbox(cover_bbox)
        ):
            continue

        line_boxes = _source_line_boxes(item)
        is_multiline = is_column_paragraph(
            item, page_width=page_width, page_height=page_height
        )
        single_at_margin = False
        if not is_multiline:
            if len(line_boxes) != 1 or not _matches_source_line(
                source_bbox, line_boxes
            ):
                continue
            left, top, right, bottom = line_boxes[0]
            single_at_margin = any(
                abs(left - col_left) <= 1
                and right <= col_right + 1
                and abs(bottom - top - height) <= 1
                for col_left, col_right, height in column_margins
            )
            if not single_at_margin:
                continue
        source_top = float(line_boxes[0][1])
        x0, _y0, x1, _y1 = map(float, source_bbox)
        current = list(map(float, inner_bbox))
        initial = current[:]
        top_padding = current[1] - source_top
        if (
            is_multiline
            and item.get("_flow_top_pt") is None
            and top_padding > MIN_TOP_INSET_PT
            and source_top >= cover_bbox[1] - 0.5
        ):
            band = (
                x0,
                source_top - SOURCE_TOP_MARGIN_PT,
                x1,
                current[1] + SOURCE_TOP_MARGIN_PT,
            )
            if _clear_source_band(payloads, payload, band, obstacles, line_boxes):
                current[3] -= top_padding
                current[1] = source_top

        inset = current[0] - x0
        if (
            inset > 0.5
            and x0 >= cover_bbox[0]
            and current[1] >= cover_bbox[1] - 0.5
            and (single_at_margin or _flush_column_start(line_boxes, x0))
        ):
            band = (x0, current[1], current[0], current[3])
            if _clear_source_band(payloads, payload, band, obstacles, line_boxes):
                current[0] = x0
                current[2] -= inset
        if current == initial:
            continue
        payload["inner_bbox"] = current
        applied.append(str(item.get("item_id", "")))
    return applied
