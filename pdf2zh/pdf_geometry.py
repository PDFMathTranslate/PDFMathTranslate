"""Preserve the displayed page geometry during PDF composition."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz

from pdf2zh.pdf_optional_content import (
    bind_flattened_annotation_layers,
    copy_optional_content,
    has_optional_content,
)

_LOG = logging.getLogger(__name__)


def side_by_side_size(first, second):
    """Return the sheet size for two displayed page rectangles."""
    return first.width + second.width, max(first.height, second.height)


def side_by_side_offset(panel, sheet_height, *, preceding_width=0, center=False):
    """Place a displayed page after the preceding panel, in sheet coordinates."""
    return preceding_width, max(0.0, (sheet_height - panel.height) / 2) if center else 0


def side_by_side_offsets(
    source, mono, sheet_height, *, translated_first=False, center=False
):
    """Return the panel origins in source, translation order."""
    source_x, mono_x = (mono.width, 0) if translated_first else (0, source.width)
    return (
        side_by_side_offset(
            source, sheet_height, preceding_width=source_x, center=center
        ),
        side_by_side_offset(mono, sheet_height, preceding_width=mono_x, center=center),
    )


def matches_sheet_size(sheet, width, height, *, tolerance):
    rect = sheet.rect
    return (
        not sheet.rotation
        and abs(rect.width - width) <= tolerance
        and abs(rect.height - height) <= tolerance
    )


def normalize_page_to_display(page):
    """Bake one page's rotation into its content, retaining the displayed crop."""
    if not page.rotation:
        return
    media = page.mediabox
    full_crop = fitz.Rect(media.x0, 0, media.x1, media.height)
    visible = page.cropbox & full_crop
    page.set_cropbox(full_crop)
    projected = (visible - (media.x0, 0, media.x0, 0)) * page.rotation_matrix
    page.remove_rotation()
    origin = page.mediabox.x0
    page.set_cropbox(projected + (origin, 0, origin, 0))


def display_document(document, resources):
    """Prepare a compositor-only view of page contents and screen annotations."""
    view, _ = display_panel(document, resources, native_notes=False)
    return view


def display_panel(document, resources, *, native_notes=True):
    """Return a panel view and the notes removed from its flattened artwork."""
    view, notes, _ = display_panel_with_forms(
        document,
        resources,
        native_notes=native_notes,
        native_forms=False,
    )
    return view, notes


def display_panel_with_forms(
    document, resources, *, native_notes=True, native_forms=True
):
    """Prepare the panel artwork and record its detached interactive annotations."""
    notes = None
    forms = None
    if any(page.first_annot or page.first_widget for page in document):
        document, notes, forms = _with_screen_appearances(
            document,
            resources,
            native_notes=native_notes,
            native_forms=native_forms,
        )
    if not hasattr(fitz.Page, "remove_rotation") or not any(
        page.rotation for page in document
    ):
        return document, notes, forms
    display = resources.enter_context(fitz.open())
    layered = has_optional_content(document)
    display.insert_pdf(document, links=False, annots=False, final=int(not layered))
    if layered:
        copy_optional_content(document, display)
    for page in display:
        if not page.rotation:
            continue
        normalize_page_to_display(page)
    return display, notes, forms


def _with_screen_appearances(document, resources, *, native_notes, native_forms):
    import pikepdf

    work = Path(resources.enter_context(TemporaryDirectory(prefix="pdf2zh-panel-")))
    source = work / "original.pdf"
    flattened = work / "appearance.pdf"
    try:
        document.save(source, garbage=0, clean=False)
        with pikepdf.open(source) as pdf:
            notes = None
            forms = None
            # The original remains available to callers for navigation and
            # forms. show_pdf_page needs the screen artwork in the page stream.
            if native_forms:
                from pdf2zh.pdf_panel_forms import detach_panel_forms

                forms = detach_panel_forms(pdf, document, source)
            if native_notes:
                from pdf2zh.pdf_panel_annotations import detach_panel_notes

                notes = detach_panel_notes(pdf, document, source)
            if "/OCProperties" in pdf.Root:
                bind_flattened_annotation_layers(pdf)
            pdf.flatten_annotations("screen")
            pdf.save(flattened, compress_streams=False)
        return resources.enter_context(fitz.open(flattened)), notes, forms
    except (pikepdf.PdfError, RuntimeError, ValueError) as error:
        _LOG.debug("Using original PDF page contents for panel composition: %s", error)
        return document, None, None
