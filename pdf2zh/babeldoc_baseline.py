"""Keep a scaled translation on its source baseline inside the native body box."""

from __future__ import annotations

from pdf2zh.babeldoc_title import (
    _box_coordinates,
    _horizontal_baseline,
    _intersects,
    _page_box,
    _safe_target,
)


def body_baseline_anchor(paragraph):
    if getattr(paragraph, "layout_label", None) not in {
        "text",
        "plain text",
    } or getattr(paragraph, "vertical", False):
        return None
    bounds = _box_coordinates(getattr(paragraph, "box", None))
    compositions = paragraph.pdf_paragraph_composition
    if not bounds or not compositions:
        return None
    line = getattr(compositions[0], "pdf_line", None)
    baseline = _horizontal_baseline(
        getattr(line, "pdf_character", ()), tolerance_pt=0.25
    )
    return (bounds, baseline) if baseline is not None else None


def restore_body_baseline(paragraph, page, anchor):
    if not 0 < (getattr(paragraph, "scale", None) or 1) < 1:
        return
    bounds, source_y = anchor
    chars = []
    boxes = []
    for composition in paragraph.pdf_paragraph_composition:
        char = getattr(composition, "pdf_character", None)
        box = _box_coordinates(getattr(char, "box", None))
        if box is None or getattr(char, "vertical", False):
            return
        chars.append(char)
        boxes.append(box)
    if not boxes:
        return
    # BabelDOC lays a smaller font out from the top of the source box. Move
    # the whole block so its line spacing and any inline scripts are preserved.
    row = []
    for char, box in zip(chars, boxes):
        if box[3] <= boxes[0][1]:
            break
        row.append(char)
    first_y = _horizontal_baseline(row, tolerance_pt=0.25)
    if first_y is None:
        return
    delta = source_y - first_y
    if not 0.01 < -delta <= (boxes[0][3] - boxes[0][1]) / 2:
        return
    left = min(b[0] for b in boxes)
    right = max(b[2] for b in boxes)
    bottom = min(b[1] for b in boxes)
    top = max(b[3] for b in boxes)
    if (
        left < bounds[0] - 0.01
        or right > bounds[2] + 0.01
        or bottom + delta < bounds[1] - 0.01
        or top > bounds[3] + 0.01
    ):
        return
    crop = _page_box(page)
    swept = (left, bottom + delta, right, top)
    for figure in getattr(page, "pdf_figure", ()):
        box = _box_coordinates(getattr(figure, "box", None))
        if box and crop and all(abs(a - b) <= 1 for a, b in zip(box, crop)):
            continue
        if box and _intersects(box, swept):
            return
    for char in getattr(page, "pdf_character", ()):
        box = _box_coordinates(getattr(char, "box", None))
        if box and _intersects(box, swept):
            return
    if not _safe_target(chars, page, paragraph, 0, delta):
        return
    for char in chars:
        char.box.y += delta
        char.box.y2 += delta
        visual = getattr(getattr(char, "visual_bbox", None), "box", None)
        if visual is not None and visual is not char.box:
            visual.y += delta
            visual.y2 += delta
