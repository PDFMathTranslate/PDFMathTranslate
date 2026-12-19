"""Use native line starts, baselines and widths for translated body rows."""

from copy import copy

import fitz
from babeldoc.document_il import Box, PdfParagraphComposition

from pdf2zh.babeldoc_indent import _body_line_boxes
from pdf2zh.babeldoc_title import _safe_target
from pdf2zh.body_rows import (
    HAN_GAP_RESERVE_EM,
    MAX_BODY_GAP_EM,
    MAX_BODY_ROWS,
    body_column_examples,
    body_ranges,
    can_break_body_line,
    is_han_gap,
    regular_body_rows,
)
from pdf2zh.numbered_rows import native_pdf_rows


def attach_body_rows(page, source):
    if not source:
        return
    candidates = [
        (paragraph, boxes)
        for paragraph in page.pdf_paragraph
        if 2 <= len(boxes := _body_line_boxes(paragraph)) <= MAX_BODY_ROWS
    ]
    if not candidates:
        return
    with fitz.open(source) as doc:
        native = doc[page.page_number]
        matrix = native.transformation_matrix
        if matrix.a != 1 or matrix.d != -1 or matrix.b or matrix.c:
            return
        examples = (
            body_column_examples(native)
            if any(len(boxes) == 2 for _, boxes in candidates)
            else ()
        )
        for paragraph, boxes in candidates:
            # IL boxes follow ink contours. A descender or a shorter final
            # line can change the apparent pitch even when baselines are even.
            native_boxes = [fitz.Rect(*b) * matrix for b in boxes]
            texts = [
                "".join(c.char_unicode or "" for c in comp.pdf_line.pdf_character)
                for comp in paragraph.pdf_paragraph_composition
            ]
            rows = native_pdf_rows(
                native, texts, native_boxes[0].x0, body_boxes=native_boxes
            )
            if (
                rows
                and regular_body_rows(
                    [(r.left, r.top, r.right, r.bottom) for r in rows], examples
                )
                and all(abs(row.size - rows[0].size) < 0.25 for row in rows)
            ):
                paragraph._pdfmath_body_rows = rows, ~matrix


def _glyph_ink_interval(unit):
    # glyph_bbox() can return a font-wide box. A transformed outline gives
    # this particular mark's ink edges in em units.
    try:
        m = fitz.mupdf
        identity = m.FzMatrix(1, 0, 0, 1, 0, 0)
        gid = unit.font.has_glyph(ord(unit.unicode))
        if gid:
            path = m.fz_outline_glyph(unit.font.this, gid, identity)
            box = m.fz_bound_path(path, m.FzStrokeState(None), identity)
            if box.x0 < box.x1:
                return box.x0, box.x1
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return None


def _punctuation_compressions(units):
    """Measure removable trailing space between adjacent full-width closing marks."""
    capacities = [0.0] * len(units)
    for i, (a, b) in enumerate(zip(units, units[1:]), 1):
        if a.unicode not in ("）", "】", "」", "』", "》", "〉") or b.unicode not in (
            "。",
            "，",
            "、",
            "；",
            "：",
        ):
            continue
        lhs, rhs = _glyph_ink_interval(a), _glyph_ink_interval(b)
        if lhs and rhs:
            clear = a.width - lhs[1] * a.font_size + min(0.0, rhs[0] * b.font_size)
            capacities[i] = max(0.0, min(0.5 * a.font_size, clear - 0.08 * a.font_size))
    return capacities


def _justify_row(spans, text, right_edge, size, compressions):
    breaks = {i for i in range(1, len(text)) if can_break_body_line(text, i)}
    right = max(ch.box.x2 for group in spans for ch in group)
    delta = right_edge - right
    gap = min(max(0.0, delta) / len(breaks), size * MAX_BODY_GAP_EM) if breaks else 0.0
    han_breaks = {i for i in breaks if is_han_gap(text[i - 1], text[i])}
    residual = max(0.0, delta - len(breaks) * gap)
    reserve = (
        min(residual / len(han_breaks), size * HAN_GAP_RESERVE_EM)
        if han_breaks
        else 0.0
    )
    capacity = sum(compressions)
    fraction = min(1.0, max(0.0, -delta) / capacity) if capacity else 0.0
    shift = 0
    for i, group in enumerate(spans):
        shift -= fraction * compressions[i]
        if i in breaks:
            shift += gap
        if i in han_breaks:
            shift += reserve
        for ch in group:
            ch.box.x += shift
            ch.box.x2 += shift
            visual = getattr(getattr(ch, "visual_bbox", None), "box", None)
            if visual is not None and visual is not ch.box:
                visual.x += shift
                visual.x2 += shift


def typeset_body_rows(engine, paragraph, page, units, plan):
    rows, _ = plan
    letters = []
    for unit in units:
        if unit.formular:
            # An embedded diacritic is an indivisible part of a word. General
            # formula geometry remains with the normal math typesetter.
            chars = unit.formular.pdf_character
            if len(chars) != 1 or chars[0].char_unicode not in (
                "¨",
                "´",
                "`",
                "ˆ",
                "˜",
                "ˇ",
            ):
                return False
            letters.append("\ufffc")
        elif unit.unicode and abs(unit.font_size - rows[0].size) < 0.25:
            letters.append(unit.unicode)
        else:
            return False
    text = "".join(letters)
    widths = [unit.width for unit in units]
    compressions = _punctuation_compressions(units)
    if any(compressions):
        ranges = body_ranges(rows, text, widths, compressions=compressions)
        if ranges and _place_rows(
            engine, paragraph, page, units, plan, text, ranges, compress=True
        ):
            return True
    # Mixed-script spacing applied by BabelDOC can exceed the planner's
    # estimate. Retry ordinary breaks before falling back to full reflow.
    ranges = body_ranges(rows, text, widths)
    return bool(ranges) and _place_rows(
        engine, paragraph, page, units, plan, text, ranges, compress=False
    )


def _place_rows(engine, paragraph, page, units, plan, text, ranges, *, compress):
    rows, to_pdf = plan
    local = copy(paragraph)
    local.first_line_indent = False
    glyphs = []
    for row, (start, end) in zip(rows, ranges):
        while start < end and units[start].is_space:
            start += 1
        while end > start and units[end - 1].is_space:
            end -= 1
        y = (fitz.Point(row.left, row.baseline) * to_pdf).y
        x = (fitz.Point(row.left, row.baseline) * to_pdf).x
        right = x + row.right - row.left
        # BabelDOC assigns a paragraph-wide font size. The source PDF can
        # use slightly different text matrices on adjacent justified rows.
        segment = []
        for unit in units[start:end]:
            if unit.unicode and unit.font_size != row.size:
                unit = copy(unit)
                unit.font_size = row.size
            segment.append(unit)
        if not any(u.unicode for u in segment):
            return False
        shrink = (
            _punctuation_compressions(segment) if compress else [0.0] * len(segment)
        )
        box = Box(x, y, right + sum(shrink), y + row.size)
        placed, fits = engine._layout_typesetting_units(segment, box, 1, 1, local)
        if not fits or not placed or len(placed) != end - start:
            return False
        if any(abs(u.y - y) > 0.25 for u in placed if u.unicode):
            return False
        spans = [u.render() for u in placed]
        if row.justify:
            _justify_row(spans, text[start:end], right, row.size, shrink)
        row_glyphs = [ch for group in spans for ch in group]
        if not row_glyphs or max(ch.box.x2 for ch in row_glyphs) > right + 0.1:
            return False
        glyphs.extend(row_glyphs)
    if not _safe_target(glyphs, page, paragraph, 0, 0):
        return False
    paragraph.pdf_paragraph_composition = [
        PdfParagraphComposition(pdf_character=ch) for ch in glyphs
    ]
    paragraph.scale = 1
    return True
