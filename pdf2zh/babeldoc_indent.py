"""Restore an indented body line within its original source footprint."""

from __future__ import annotations

from pdf2zh.paragraph_indent import has_first_line_indent, indent_examples
from pdf2zh.babeldoc_title import _box_coordinates, _intersects, _page_box, _safe_target


def _body_line_boxes(paragraph):
    if getattr(paragraph, "vertical", False) or getattr(
        paragraph, "layout_label", ""
    ) not in {"text", "plain text"}:
        return []
    boxes = []
    for composition in paragraph.pdf_paragraph_composition:
        line = getattr(composition, "pdf_line", None)
        box = _box_coordinates(getattr(line, "box", None))
        if box is None or (boxes and box[3] >= boxes[-1][3]):
            return []
        boxes.append(box)
    return boxes


def _top_down_rows(boxes):
    return [(x, -top, -bottom) for x, bottom, _, top in boxes]


def source_column_indents(paragraphs):
    examples = set()
    for paragraph in paragraphs:
        boxes = _body_line_boxes(paragraph)
        if len(boxes) >= 3:
            examples.update(
                indent_examples(
                    min(b[0] for b in boxes),
                    max(b[2] for b in boxes),
                    _top_down_rows(boxes),
                )
            )
    return examples


def source_indented_line(paragraph, column_examples=()):
    if not getattr(paragraph, "first_line_indent", False):
        return None
    boxes = _body_line_boxes(paragraph)
    if boxes and has_first_line_indent(
        _top_down_rows(boxes),
        min(b[0] for b in boxes),
        max(b[2] for b in boxes),
        column_examples,
    ):
        return boxes[0]
    return None


def restore_indented_line(paragraph, page, source):
    """Move only an over-indented, horizontal first row of retypeset glyphs."""
    row = []
    for composition in paragraph.pdf_paragraph_composition:
        char = getattr(composition, "pdf_character", None)
        box = _box_coordinates(getattr(char, "box", None))
        if not box or getattr(char, "vertical", False):
            return
        if row and box[1] < row[0].box.y - (source[3] - source[1]) / 2:
            break
        # A scaled first row can keep its native top while its bottom rises.
        if (
            min(abs(box[1] - source[1]), abs(box[3] - source[3])) > 3
            or min(box[3], source[3]) <= max(box[1], source[1])
            or (row and abs(box[1] - row[0].box.y) > 0.5)
        ):
            return
        row.append(char)
    if not row:
        return
    left = min(c.box.x for c in row)
    shift = source[0] - left
    if not -(source[3] - source[1]) <= shift < -0.1:
        return
    band = (source[0], min(c.box.y for c in row), left, max(c.box.y2 for c in row))
    crop = _page_box(page)
    for figure in getattr(page, "pdf_figure", ()):
        box = _box_coordinates(getattr(figure, "box", None))
        # A page-sized frame has no local edge in the recovered indent.
        if box and crop and all(abs(a - b) <= 1 for a, b in zip(box, crop)):
            continue
        if box and _intersects(box, band):
            return
    for obj in getattr(page, "pdf_character", ()):
        box = _box_coordinates(getattr(obj, "box", None))
        if box and _intersects(box, band):
            return
    if not _safe_target(row, page, paragraph, shift, 0):
        return
    for char in row:
        char.box.x += shift
        char.box.x2 += shift
        visual = getattr(getattr(char, "visual_bbox", None), "box", None)
        if visual is not None and visual is not char.box:
            visual.x += shift
            visual.x2 += shift
