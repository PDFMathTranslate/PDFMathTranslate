"""Locate and move PDF citation hotspots using glyphs and native GoTo actions."""

import re
import unicodedata
from collections import defaultdict

import fitz

from pdf2zh.pdf_destinations import LocalDestinations, native_to_display, pdf_number
from pdf2zh.pdf_navigation import _native_link_regions, _rect_signature

_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_FILL_OR_STROKE = (1 << 4) | (1 << 5)  # PyMuPDF raw text span flags.
_CITATION = re.compile(r"\[\s*([A-Za-z0-9][A-Za-z0-9_.-]*)\s*\]")
_SURNAME = r"[^\W\d_][\w’'-]*"
_AUTHOR = rf"{_SURNAME}(?:\s+(?:et\s*al\.?|&\s*{_SURNAME}|and\s+{_SURNAME}))?"
_AUTHOR_YEAR = re.compile(
    rf"(?<![\w-])(?P<open>\(\s*)?(?P<author>{_AUTHOR})"
    rf"(?P<separator>\s*,?\s*)(?P<year_open>\(\s*)?"
    r"(?P<year>(?:18|19|20)\d{2}[a-z]?)(?![A-Za-z0-9])\s*\)?"
)


def _text_lines(page):
    flags = fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES
    lines = []
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            if line["dir"] != (1, 0):
                continue
            chars = []
            boxes = []
            for span in line["spans"]:
                if (
                    span.get("alpha") == 0
                    or not span.get("char_flags", _FILL_OR_STROKE) & _FILL_OR_STROKE
                ):
                    continue
                for char in span["chars"]:
                    text = unicodedata.normalize("NFKC", char["c"])
                    chars.extend(text)
                    boxes.extend([char["bbox"]] * len(text))
            text = "".join(chars)
            if text:
                lines.append((text, boxes, fitz.Rect(line["bbox"])))
    return lines


def _box_for_chars(boxes, start, end):
    box = fitz.Rect()
    for bounds in boxes[start:end]:
        if bounds is not None:
            box.include_rect(bounds)
    return box


def _author_year_key(author, year):
    text = unicodedata.normalize("NFKC", author + year)
    return "".join(character for character in text if not character.isspace())


def _author_year_parts(lines, *, wrapped_only=False):
    """Find unique author and year fragments, optionally requiring a line wrap."""
    variants = [(text, boxes, None) for text, boxes, _ in lines]
    ordered = sorted(lines, key=lambda item: (item[2].y0, item[2].x0))
    for index, (text, boxes, bounds) in enumerate(ordered):
        height = max(1.0, bounds.height)
        for next_index in range(index + 1, len(ordered)):
            next_text, next_boxes, next_bounds = ordered[next_index]
            gap = next_bounds.y0 - bounds.y0
            if gap > 2 * height:
                break
            overlap = min(bounds.x1, next_bounds.x1) - max(bounds.x0, next_bounds.x0)
            if gap < 0.4 * height or overlap < 0.5 * min(
                bounds.width, next_bounds.width
            ):
                continue
            variants.append(
                (text + " " + next_text, boxes + [None] + next_boxes, len(text))
            )
            break

    citations = defaultdict(list)
    signatures = defaultdict(set)
    for text, boxes, boundary in variants:
        for match in _AUTHOR_YEAR.finditer(text):
            author_start, author_end = match.span("author")
            year_start, year_end = match.span("year")
            wrapped = boundary is not None and author_start < boundary < year_start
            if (boundary is not None and not wrapped) or (wrapped_only and not wrapped):
                continue
            if wrapped and author_end > boundary:
                continue
            author = match.group("author")
            relation = re.search(r"\bet\s*al\.?|[&]|\band\b", author)
            if not (
                match.group("open")
                or match.group("year_open")
                or match.group("separator").strip()
                or relation
            ):
                continue
            author_box = _box_for_chars(boxes, author_start, author_end)
            year_box = _box_for_chars(boxes, year_start, year_end)
            if not _rect_signature(author_box) or not _rect_signature(year_box):
                continue
            key = _author_year_key(author, match.group("year"))
            signature = (_rect_signature(author_box), _rect_signature(year_box))
            if signature in signatures[key]:
                continue
            signatures[key].add(signature)
            citations[key].append({"author": author_box, "year": year_box})
    return citations


def _citation_boxes(lines):
    citations = defaultdict(list)
    for text, boxes, _ in lines:
        for match in _CITATION.finditer(text):
            box = _box_for_chars(boxes, match.start(), match.end())
            if _rect_signature(box):
                citations[match[1]].append(box)
    return citations


def _area(rect):
    return rect.width * rect.height if not rect.is_empty else 0


def _matches_hotspot(token, hotspot):
    shared = _area(token & hotspot)
    return (
        shared > 0 and shared >= 0.55 * _area(token) and shared >= 0.65 * _area(hotspot)
    )


def unique_hotspot_link(marker, links, bounds):
    """Return the sole overlapping link, stopping once a second one is found."""
    matches = (link for link in links if _matches_hotspot(marker, bounds(link)))
    first = next(matches, None)
    return first if first is not None and next(matches, None) is None else None


def _has_rendered_contrast(page, box):
    # A paint operation can still be invisible on the final page, for example
    # white text on a white background. Don't attach a new hotspot to it.
    return not page.get_pixmap(
        matrix=fitz.Matrix(2, 2), clip=box, annots=False
    ).is_unicolor


def _rectangular_hotspot(rect, quads):
    if quads is None:
        return True
    corners = {tuple(point) for point in (rect.tl, rect.tr, rect.bl, rect.br)}
    return len(quads) == 1 and {tuple(point) for point in quads[0]} == corners


def _move_link(page, xref, old, new, quads):
    """Move rectangular hotspots without rewriting the PDF action or style."""
    if not _rectangular_hotspot(old, quads):
        return False
    # Work in display coordinates (the same space as the extracted glyphs)
    # until writing the native PDF rectangle and, when present, quadrilateral.
    native = ~native_to_display(page)
    doc = page.parent
    rect_values = " ".join(map(pdf_number, new * native))
    doc.xref_set_key(xref, "Rect", f"[{rect_values}]")
    if quads is not None:
        quad = (
            fitz.Point(
                new.x0 if point.x == old.x0 else new.x1,
                new.y0 if point.y == old.y0 else new.y1,
            )
            * native
            for point in quads[0]
        )
        values = " ".join(pdf_number(value) for point in quad for value in point)
        doc.xref_set_key(xref, "QuadPoints", f"[{values}]")
    return True


def _has_no_link_artwork(document, xref):
    if document.xref_get_key(xref, "AP")[0] == "null":
        return True
    # Some producers attach a no-op normal appearance to invisible links.
    kind, value = document.xref_get_key(xref, "AP/N")
    return (
        kind == "xref"
        and all(
            document.xref_get_key(xref, f"AP/{key}")[0] == "null" for key in ("R", "D")
        )
        and (document.xref_stream(int(value.split()[0])) or b"").split()
        in ([], [b"q", b"Q"])
    )


def _text_in_hotspot(lines, hotspot):
    """Read one visible, single-line text run covered by a link hotspot."""
    runs = []
    for text, boxes, _ in lines:
        covered = []
        for index, bounds in enumerate(boxes):
            glyph = fitz.Rect(bounds)
            overlap = _area(glyph & hotspot)
            if overlap > 0 and overlap >= 0.5 * _area(glyph):
                covered.append(index)
        if not covered:
            continue
        start, end = covered[0], covered[-1] + 1
        box = _box_for_chars(boxes, start, end)
        value = " ".join(text[start:end].split())
        if value and _matches_hotspot(box, hotspot):
            runs.append(value)
    return runs[0] if len(runs) == 1 else None


def _text_phrase_boxes(lines, phrase):
    """Return boxes for exact, case-sensitive phrase occurrences in text lines."""
    words = phrase.split()
    if not words:
        return []
    pattern = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)")
    boxes = []
    for text, char_boxes, _ in lines:
        for match in pattern.finditer(text):
            box = _box_for_chars(char_boxes, match.start(), match.end())
            if _rect_signature(box):
                boxes.append(box)
    return boxes


def _native_rect(document, xref):
    kind, value = document.xref_get_key(xref, "Rect")
    if kind != "array":
        return None
    coordinates = tuple(float(number) for number in _NUMBER.findall(value))
    return coordinates if len(coordinates) == 4 else None


def link_regions_with_actions(page, destinations=None):
    """Read each annotation's display geometry and authored action together."""
    if destinations is None:
        destinations = LocalDestinations(page.parent)
    for xref, rect, quads in _native_link_regions(page):
        yield destinations.link(xref), xref, rect, quads


def native_goto_links(page):
    links = []
    for action, xref, annotation_rect, quads in link_regions_with_actions(page):
        if action is None or action[0] != "GoTo":
            continue
        native_rect = _native_rect(page.parent, xref)
        if native_rect is None:
            continue
        links.append(
            {
                "xref": xref,
                "annotation_rect": fitz.Rect(annotation_rect),
                "native_rect": native_rect,
                "quads": quads,
                "action": action,
            }
        )
    return links


def citation_link_index(page, destinations=None):
    """Group annotations by hotspot and action, retaining duplicate bindings."""
    links = defaultdict(list)
    for action, xref, rect, quads in link_regions_with_actions(page, destinations):
        links[_rect_signature(rect), action].append((xref, rect, quads))
    return links


def unique_bracketed_target(key, source_boxes, target_boxes):
    """Resolve a bracketed key only when it occurs once on each page."""
    source = source_boxes.get(key, ())
    target = target_boxes.get(key, ())
    if len(source) == len(target) == 1:
        return target[0]
    return None
