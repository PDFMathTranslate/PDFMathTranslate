"""Project print boundaries onto a side-by-side PDF sheet."""

import math

import fitz

from pdf2zh.pdf_destinations import native_to_display, pdf_number
from pdf2zh.pdf_geometry import (
    matches_sheet_size,
    side_by_side_offsets,
    side_by_side_size,
)

_PRINT_BOXES = ("TrimBox", "BleedBox", "ArtBox")
_SHEET_TOLERANCE = 0.02


def _print_boxes(pdf, page):
    page_object = fitz.mupdf.pdf_load_object(pdf, page.xref)
    boxes = {}
    for name in _PRINT_BOXES:
        rectangle = page_object.pdf_dict_gets(name)
        if not rectangle.pdf_is_array() or rectangle.pdf_array_len() != 4:
            continue
        coordinates = [rectangle.pdf_array_get(index) for index in range(4)]
        if not all(value.pdf_is_number() for value in coordinates):
            continue
        values = [value.pdf_to_real() for value in coordinates]
        if not all(math.isfinite(value) for value in values):
            continue
        bounds = fitz.Rect(values).normalize()
        if not bounds.is_empty and not bounds.is_infinite:
            boxes[name] = bounds
    return boxes


def copy_side_by_side_page_boundaries(
    source, mono, dual, *, translated_first=False, center_vertically=False
):
    """Retain the enclosing print box of the two visible panel regions.

    A PDF sheet has one rectangle per box. Project each panel's authored box
    into the displayed sheet, using its visible crop for absent entries. The
    composite uses the smallest enclosing rectangle of the visible parts.
    """
    if not len(source) == len(mono) == len(dual):
        raise ValueError("side-by-side print boxes require matching page counts")

    panels = (mono, source) if translated_first else (source, mono)
    pdfs = [fitz.mupdf.pdf_document_from_fz_document(doc) for doc in panels]
    for index, sheet in enumerate(dual):
        pages = [doc[index] for doc in panels]
        boxes = [_print_boxes(pdf, page) for pdf, page in zip(pdfs, pages)]
        if not any(boxes):
            continue
        viewports = [page.rect for page in pages]
        width, height = side_by_side_size(*viewports)
        if not matches_sheet_size(sheet, width, height, tolerance=_SHEET_TOLERANCE):
            raise ValueError(
                "side-by-side print sheet does not match its source panels"
            )

        transforms = [native_to_display(page) for page in pages]
        offsets = side_by_side_offsets(*viewports, height, center=center_vertically)
        to_native = ~native_to_display(sheet)
        for name in _PRINT_BOXES:
            if not any(name in panel_boxes for panel_boxes in boxes):
                continue
            combined = fitz.Rect()
            for view, panel_boxes, transform, (x, y) in zip(
                viewports, boxes, transforms, offsets
            ):
                bounds = panel_boxes.get(name)
                visible = view if bounds is None else (bounds * transform) & view
                if not visible.is_empty:
                    combined |= visible + (x, y, x, y)
            combined &= sheet.rect
            if not combined.is_empty:
                native = combined * to_native
                dual.xref_set_key(
                    sheet.xref, name, "[" + " ".join(map(pdf_number, native)) + "]"
                )
