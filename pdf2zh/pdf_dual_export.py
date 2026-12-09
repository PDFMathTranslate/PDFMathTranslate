"""Restore source navigation and interactive features in bilingual exports."""

from pdf2zh.pdf_navigation import copy_side_by_side_links, copy_source_page_labels
from pdf2zh.pdf_optional_content import merge_panel_layers
from pdf2zh.pdf_outline import copy_source_outline
from pdf2zh.pdf_page_boundaries import copy_side_by_side_page_boundaries
from pdf2zh.pdf_panel_annotations import restore_side_by_side_notes
from pdf2zh.pdf_panel_forms import restore_side_by_side_forms


def finish_side_by_side_export(
    source,
    mono,
    dual,
    *,
    panels,
    notes,
    forms,
    translated_first=False,
    center_vertically=False,
):
    """Return the finished PDF, leaving ownership of the input PDF with the caller."""
    placement = {
        "translated_first": translated_first,
        "center_vertically": center_vertically,
    }
    copy_side_by_side_page_boundaries(source, mono, dual, **placement)
    # Every composite page now exists, including the destinations of GoTo links.
    copy_side_by_side_links(source, mono, dual, **placement)
    copy_source_page_labels(source, dual)
    copy_source_outline(source, dual, layout="side_by_side", **placement)

    current = merge_panel_layers(dual, *panels)
    try:
        for restore, plan in (
            (restore_side_by_side_notes, notes),
            (restore_side_by_side_forms, forms),
        ):
            updated = restore(source, mono, current, plan, **placement)
            if updated is not current:
                if current is not dual:
                    current.close()
                current = updated
    except BaseException:
        if current is not dual:
            current.close()
        raise
    return current


def finish_alternating_navigation(
    source, dual, *, translated_first=False, restore_outline=True
):
    """Preserve the source labels and outline for paired pages."""
    copy_source_page_labels(source, dual, alternating=True)
    if restore_outline:
        copy_source_outline(
            source, dual, layout="alternating", translated_first=translated_first
        )
