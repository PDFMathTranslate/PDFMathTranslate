"""Copy source-page bookmarks to mono and bilingual PDF outputs."""

from __future__ import annotations

from pdf2zh.pdf_destinations import LocalDestinations, map_destination
from pdf2zh.pdf_geometry import side_by_side_offset


def _map_page(page_index, layout, target_count, *, translated_first=False):
    if (
        page_index is None
        or isinstance(page_index, bool)
        or not isinstance(page_index, int)
        or page_index < 0
    ):
        return None
    mapped = (
        2 * page_index + int(translated_first)
        if layout == "alternating"
        else page_index
    )
    return mapped if mapped < target_count else None


def _style_key(document, xref, key):
    kind, value = document.xref_get_key(xref, key)
    return value if kind not in {"null", "none"} else None


def _same_outline(records, target, toc):
    xrefs = target.get_outline_xrefs()
    if len(records) != len(toc) or len(records) != len(xrefs):
        return False
    destinations = LocalDestinations(target)
    for expected, actual, xref in zip(records, toc, xrefs):
        level, title, page_index, suffix, style = expected
        if (level, title) != (actual[0], actual[1]):
            return False
        actual_page, actual_suffix = destinations.read(xref)
        if page_index != actual_page or suffix != actual_suffix:
            return False
        details = actual[3] if len(actual) > 3 else {}
        if not isinstance(details, dict):
            details = {}
        color = (
            details.get("color", (0, 0, 0)) if isinstance(details, dict) else (0, 0, 0)
        )
        actual_style = (
            bool(details.get("bold", False)),
            bool(details.get("italic", False)),
            tuple(round(float(value), 5) for value in color),
            bool(details.get("collapse", False)),
        )
        if style != actual_style:
            return False
    return True


def copy_source_outline(
    source,
    target,
    *,
    layout="mono",
    translated_first=False,
    center_vertically=False,
):
    """Copy local source bookmarks, returning whether the target changed.

    Supported layouts are ``mono``, ``alternating`` (source pages on
    1-based odd pages), and ``side_by_side``. Named destinations are resolved
    through the source document. External and unsupported outline actions are
    retained as inactive titled entries instead of being treated as local.
    """
    if source is target:
        return False
    if layout not in {"mono", "alternating", "side_by_side", "dual"}:
        raise ValueError(f"unsupported outline layout: {layout}")

    toc = source.get_toc(False)
    source_xrefs = source.get_outline_xrefs()
    if not toc or not len(target):
        return False
    if len(toc) != len(source_xrefs):
        raise ValueError("source outline tree and TOC item counts differ")

    destinations = LocalDestinations(source)
    records = []
    rows = []
    for index, entry in enumerate(toc):
        page_index, suffix = destinations.read(source_xrefs[index])
        mapped = _map_page(
            page_index, layout, len(target), translated_first=translated_first
        )
        if mapped is None:
            suffix = None
            page_number = 1  # cleared to an inactive row after set_toc builds the tree
        else:
            page_number = mapped + 1
            if layout in {"side_by_side", "dual"} and suffix:
                source_page, target_page = source[page_index], target[mapped]
                source_rect, target_rect = source_page.rect, target_page.rect
                offset = side_by_side_offset(
                    source_rect,
                    target_rect.height,
                    preceding_width=(
                        max(0.0, target_rect.width - source_rect.width)
                        if translated_first
                        else 0
                    ),
                    center=center_vertically,
                )
                suffix = map_destination(suffix, source_page, target_page, offset)

        details = entry[3] if len(entry) > 3 and isinstance(entry[3], dict) else {}
        style = (
            bool(details.get("bold", False)),
            bool(details.get("italic", False)),
            tuple(round(float(value), 5) for value in details.get("color", (0, 0, 0))),
            bool(details.get("collapse", False)),
        )
        records.append((entry[0], entry[1], mapped, suffix, style))
        rows.append([entry[0], entry[1], page_number])

    target_toc = target.get_toc(False)
    if _same_outline(records, target, target_toc):
        return False

    # PyMuPDF builds the hierarchy and the outline sibling/child links. Native
    # destination arrays are patched below because set_toc only accepts a top
    # coordinate and cannot retain /FitR geometry.
    target.set_toc(rows, collapse=0)
    target_xrefs = target.get_outline_xrefs()
    if len(target_xrefs) != len(records):
        raise RuntimeError("target outline creation returned an unexpected item count")

    for index, (source_xref, target_xref, record) in enumerate(
        zip(source_xrefs, target_xrefs, records)
    ):
        for key in ("C", "F", "Count"):
            raw = _style_key(source, source_xref, key)
            if raw is not None:
                target.xref_set_key(target_xref, key, raw)
        # set_toc creates an inline GoTo action. The native /Dest below is the
        # authoritative target, so remove the competing action.
        target.xref_set_key(target_xref, "A", "null")
        page_index, suffix = record[2], record[3]
        if page_index is None or suffix is None:
            target.xref_set_key(target_xref, "Dest", "null")
            continue
        target_page_xref = target[page_index].xref
        target.xref_set_key(target_xref, "Dest", f"[{target_page_xref} 0 R {suffix}]")
    return True
