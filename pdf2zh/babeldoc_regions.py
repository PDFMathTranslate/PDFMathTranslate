"""Restore source figures, tables and display equations in BabelDOC output as native PDF content."""

import logging

import fitz
import numpy as np

_LOG = logging.getLogger(__name__)
_SCALE = fitz.Matrix(2, 2)
_MATH_SCALES = (_SCALE, fitz.Matrix(1, 1), fitz.Matrix(3, 3))


def _text(page, clip=None):
    return page.get_text(clip=clip).split()


def _render(page, clip=None, matrix=_SCALE):
    return page.get_pixmap(matrix=matrix, clip=clip, annots=False)


def _rectangles(layout, page, classes):
    regions = []
    for item in layout:
        if item.class_name not in classes or item.box is None:
            continue
        box = item.box
        region = fitz.Rect(
            box.x, page.rect.height - box.y2, box.x2, page.rect.height - box.y
        )
        if item.class_name == "isolate_formula" and not region.is_empty:
            # Detection boxes can end a fraction of a point inside a radical.
            region = (region + (-1, -1, 1, 1)) & page.rect
        if (
            region.is_valid
            and not region.is_empty
            and page.rect.contains(region)
            and region not in regions
        ):
            regions.append(region)
    return [
        region
        for region in regions
        if not any(region.intersects(other) for other in regions if other != region)
    ]


def _page_contents(page):
    # A caller's existing redactions must not be applied as a side effect.
    annotations = list(page.annots())
    if any(annot.type[0] == fitz.PDF_ANNOT_REDACT for annot in annotations):
        return None
    links = page.get_links()
    interactive = [annot.rect for annot in annotations]
    interactive.extend(widget.rect for widget in page.widgets())
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    lines = [
        fitz.Rect(line["bbox"])
        for block in page.get_text("dict", flags=flags)["blocks"]
        for line in block.get("lines", ())
    ]
    return interactive, lines, links


def _links_in_region(links, region):
    signatures = []
    for link in links:
        rect = link["from"]
        if not region.intersects(rect):
            continue
        if not region.contains(rect) or link["kind"] not in (
            fitz.LINK_URI,
            fitz.LINK_GOTO,
            fitz.LINK_NAMED,
        ):
            return None
        point = link.get("to")
        signatures.append(
            (
                tuple(rect),
                link["kind"],
                link.get("uri"),
                link.get("nameddest"),
                link.get("page"),
                tuple(point) if isinstance(point, fitz.Point) else point,
                link.get("zoom"),
            )
        )
    return signatures


def _safe_regions(source, translated, layout, classes):
    if (
        source.rotation
        or translated.rotation
        or source.rect != translated.rect
        or source.cropbox != translated.cropbox
    ):
        return []
    candidates = _rectangles(layout, source, classes)
    if not candidates:
        return []
    a, b = _page_contents(source), _page_contents(translated)
    if a is None or b is None:
        return []
    interactive, lines = a[0] + b[0], a[1] + b[1]
    matrices = _MATH_SCALES if "isolate_formula" in classes else (_SCALE,)
    return [
        region
        for region in candidates
        if not any(region.intersects(rect) for rect in interactive)
        and not any(
            region.intersects(line) and not region.contains(line) for line in lines
        )
        and (links := _links_in_region(a[2], region)) is not None
        and links == _links_in_region(b[2], region)
        and _text(source, region) == _text(translated, region)
        and any(
            _render(source, region, m).digest != _render(translated, region, m).digest
            for m in matrices
        )
    ]


def _redact_text(page, regions, fill):
    for region in regions:
        if not region.is_empty:
            page.add_redact_annot(region, fill=fill, cross_out=False)
    page.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
        text=fitz.PDF_REDACT_TEXT_REMOVE,
    )


def _insert_native_region(target, source, page_index, region):
    with fitz.open() as isolated:
        isolated.insert_pdf(
            source, from_page=page_index, to_page=page_index, links=False, annots=False
        )
        page = isolated[0]
        crop = page.cropbox
        media = page.mediabox
        full_crop = fitz.Rect(media.x0, 0, media.x1, media.height)
        page.set_cropbox(full_crop)
        dx, dy = crop.x0 - full_crop.x0, crop.y0
        x0, y0, x1, y1 = region + (dx, dy, dx, dy)
        width, height = page.rect.width, page.rect.height
        # A clipped Form still embeds the original page stream. Strip unrelated
        # prose from that stream before grafting it into the translated PDF.
        _redact_text(
            page,
            (
                fitz.Rect(0, 0, width, y0),
                fitz.Rect(0, y1, width, height),
                fitz.Rect(0, y0, x0, y1),
                fitz.Rect(x1, y0, width, y1),
            ),
            fill=False,
        )
        if _text(page) != _text(source[page_index], region):
            return False
        page.set_cropbox(crop)
        target.show_pdf_page(region, isolated, 0, clip=region)
    return True


def _pixels_unchanged_outside(before, after, regions, matrix=_SCALE):
    a, b = _render(before, matrix=matrix), _render(after, matrix=matrix)
    if (a.width, a.height, a.n) != (b.width, b.height, b.n):
        return False
    shape = (a.height, a.width, a.n)
    first = np.frombuffer(a.samples_mv, dtype=np.uint8).reshape(shape)
    second = np.frombuffer(b.samples_mv, dtype=np.uint8).reshape(shape)
    changed = np.any(first != second, axis=2)
    for region in regions:
        x0, y0, x1, y1 = (region * matrix).irect
        changed[y0:y1, x0:x1] = False
    return not changed.any()


def _restore_page(source, before, target, regions, *, display_math=False):
    original = source[before.number]
    with_text = [region for region in regions if _text(before, region)]
    if display_math and len(with_text) != len(regions):
        return False
    contains_links = any(
        region.intersects(link["from"])
        for link in target.get_links()
        for region in regions
    )
    matrices = _MATH_SCALES if display_math or contains_links else (_SCALE,)
    if with_text:
        doc = target.parent
        if contains_links:
            # MuPDF removes overlapping links when applying a redaction. Hold
            # the existing annotation array aside, preserving xrefs, QuadPoints,
            # flags and named destinations when restoring the same source table.
            _, annots = doc.xref_get_key(target.xref, "Annots")
            doc.xref_set_key(target.xref, "Annots", "null")
            target = doc.reload_page(target)
        _redact_text(target, with_text, fill=False)
        if contains_links:
            doc.xref_set_key(target.xref, "Annots", annots)
            target = doc.reload_page(target)
    for region in regions:
        # Paint a fill without the stroked boundary of an opaque redaction.
        # For a display equation, preserve the existing background.
        if not display_math:
            target.draw_rect(region, color=None, fill=(1, 1, 1), width=0)
        if (
            not _insert_native_region(target, source, original.number, region)
            or _text(target, region) != _text(original, region)
            or any(
                _render(target, region, m).digest != _render(original, region, m).digest
                for m in matrices
            )
        ):
            return False
    return all(_pixels_unchanged_outside(before, target, regions, m) for m in matrices)


def _restore_regions(source_path, translated, pages, classes):
    staged = None
    try:
        with fitz.open(source_path) as source:
            if len(source) != len(translated) or (
                "isolate_formula" in classes and source.get_ocgs()
            ):
                return None
            plan = [
                (
                    item.page_number,
                    _safe_regions(
                        source[item.page_number],
                        translated[item.page_number],
                        item.page_layout,
                        classes,
                    ),
                )
                for item in pages
                if item.page_layout
            ]
            plan = [(index, regions) for index, regions in plan if regions]
            if not plan:
                return None
            original_bytes = translated.tobytes()
            while plan:
                staged = fitz.open(stream=original_bytes, filetype="pdf")
                verified = []
                for index, regions in plan:
                    try:
                        if _restore_page(
                            source,
                            translated[index],
                            staged[index],
                            regions,
                            display_math="isolate_formula" in classes,
                        ):
                            verified.append((index, regions))
                    except (RuntimeError, ValueError) as error:
                        _LOG.debug(
                            "Skipping native regions on page %s: %s", index + 1, error
                        )
                if len(verified) == len(plan):
                    result, staged = staged, None
                    return result
                # Start again from the untouched writer PDF, so any partial
                # changes to rejected pages are absent from the final copy.
                staged.close()
                staged = None
                plan = verified
            return None
    except (RuntimeError, ValueError) as error:
        _LOG.debug("Keeping BabelDOC's rendering after native-region check: %s", error)
        return None
    finally:
        if staged is not None:
            staged.close()


def restore_native_regions(source_path, translated, pages):
    """Keep verified artwork even if a separate formula cannot be restored."""
    pages = tuple(pages)
    artwork = _restore_regions(source_path, translated, pages, {"figure", "table"})
    try:
        math_pages = [
            page
            for page in pages
            if any(
                item.class_name == "isolate_formula" for item in page.page_layout or ()
            )
        ]
        if math_pages:
            base = artwork if artwork is not None else translated
            if not base.get_ocgs():
                equations = _restore_regions(
                    source_path, base, math_pages, {"isolate_formula"}
                )
                if equations is not None:
                    return equations
        result, artwork = artwork, None
        return result
    finally:
        if artwork is not None:
            artwork.close()
