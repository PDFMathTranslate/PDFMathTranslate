"""Typeset numbered translations against the original list's individual rows."""

from __future__ import annotations

from copy import copy

import fitz
from babeldoc.document_il import Box, PdfParagraphComposition

from pdf2zh.babeldoc_title import _safe_target
from pdf2zh.numbered_rows import native_pdf_rows, numbered_ranges


def source_list(paragraph, page, source):
    if not source or getattr(paragraph, "vertical", False):
        return None
    contents = []
    first = None
    for comp in getattr(paragraph, "pdf_paragraph_composition", ()):
        line = getattr(comp, "pdf_line", None)
        chars = getattr(line, "pdf_character", ())
        if not chars:
            return None
        text = "".join(c.char_unicode or "" for c in chars).strip()
        if not text[:1].isdigit():
            return None
        contents.append(text)
        if first is None:
            first = chars[0].box
    if len(contents) < 2 or first is None:
        return None
    with fitz.open(source) as doc:
        p = doc[page.page_number]
        matrix = p.transformation_matrix
        if matrix.a != 1 or matrix.d != -1 or matrix.b or matrix.c:
            return None
        origin = fitz.Point(first.x, first.y) * matrix
        rows = native_pdf_rows(p, contents, origin.x)
        if not rows or abs(rows[0].baseline - origin.y) > 0.25:
            return None
        if numbered_ranges(rows, " ".join(contents)):
            return rows, ~matrix
    return None


def attach_list_headings(page, source):
    starts = [
        plan[0][0]
        for p in page.pdf_paragraph
        if (plan := getattr(p, "_pdfmath_numbered_rows", None))
    ]
    if not starts:
        return
    with fitz.open(source) as doc:
        native = doc[page.page_number]
        matrix = native.transformation_matrix
        for paragraph in page.pdf_paragraph:
            compositions = paragraph.pdf_paragraph_composition
            if len(compositions) != 1 or getattr(paragraph, "vertical", False):
                continue
            chars = getattr(
                getattr(compositions[0], "pdf_line", None), "pdf_character", ()
            )
            if not chars or not chars[0].box:
                continue
            origin = fitz.Point(chars[0].box.x, chars[0].box.y) * matrix
            if not any(
                abs(first.left - origin.x) <= 1
                and 0 < first.top - origin.y <= 2 * first.size
                for first in starts
            ):
                continue
            text = "".join(c.char_unicode or "" for c in chars)
            rows = native_pdf_rows(native, [text], origin.x, heading=True)
            if (
                rows
                and abs(rows[0].baseline - origin.y) <= 0.25
                and any(
                    abs(first.left - rows[0].left) <= 1
                    and 0 <= first.top - rows[0].bottom <= first.size
                    for first in starts
                )
            ):
                paragraph._pdfmath_numbered_rows = rows, ~matrix


def typeset_list(engine, paragraph, page, units, plan):
    rows, to_pdf = plan
    if not units or any(len(getattr(unit, "unicode", "") or "") != 1 for unit in units):
        return False
    target = "".join(unit.unicode for unit in units)
    ranges = [(0, len(units))] if len(rows) == 1 else numbered_ranges(rows, target)
    if not ranges:
        return False
    local = copy(paragraph)
    local.first_line_indent = False
    glyphs = []
    size = units[0].font_size
    if size <= 0 or any(abs(unit.font_size - size) > 0.25 for unit in units):
        return False
    scale = rows[0].size / size
    for row, (start, end) in zip(rows, ranges):
        rect = fitz.Rect(row.left, row.top, row.right, row.bottom) * to_pdf
        box = Box(*rect)
        segment = units[start:end]
        if row.weight == "bold":
            # Abbreviated PostScript names can omit the PDF bold flag. Match
            # the source weight through the installed target font mapper.
            segment = [copy(unit) for unit in segment]
            for unit in segment:
                if unit.font.is_bold:
                    continue
                style = unit.original_font
                if style is None:
                    return False
                font = engine.font_mapper.map_in_type(
                    True,
                    getattr(style, "italic", False),
                    getattr(style, "monospace", False),
                    "serif" in unit.font.font_id.lower(),
                    unit.unicode,
                    "normal",
                )
                if font is None:
                    return False
                unit.font, unit.font_id = font, font.font_id
        units_out, fits = engine._layout_typesetting_units(
            segment, box, scale, 1, local
        )
        if not fits or not units_out or len(units_out) != end - start:
            return False
        if any(abs(u.y - units_out[0].y) > 0.01 for u in units_out):
            return False
        baseline = (fitz.Point(row.left, row.baseline) * to_pdf).y
        for unit in units_out:
            unit.y = baseline
            glyphs.extend(unit.render())
    if not _safe_target(glyphs, page, paragraph, 0, 0):
        return False
    paragraph.pdf_paragraph_composition = [
        PdfParagraphComposition(pdf_character=ch) for ch in glyphs
    ]
    paragraph.scale = scale
    return True
