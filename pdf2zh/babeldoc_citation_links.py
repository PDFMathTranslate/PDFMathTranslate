"""Relocate unambiguous inline citation links onto their translated glyphs."""

from collections import Counter, defaultdict
import re
import unicodedata

import fitz

from pdf2zh.pdf_destinations import LocalDestinations, native_to_display, pdf_number
from pdf2zh.pdf_navigation import _native_link_regions, _rect_signature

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


def _precedes_citation(alias, anchor):
    """Accept a text link immediately before the key on the same source line."""
    height = max(alias.height, anchor.height)
    vertical_overlap = min(alias.y1, anchor.y1) - max(alias.y0, anchor.y0)
    gap = anchor.x0 - alias.x1
    return vertical_overlap >= 0.8 * height and -0.1 * height <= gap <= 0.5 * height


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


def _drop_redundant_aliases(page, aliases, moved_anchors):
    drop = set()
    for action, old, new in moved_anchors:
        matches = [
            xref
            for candidate, xref, rect, *_ in aliases
            if candidate == action
            and _precedes_citation(rect, old)
            and not _precedes_citation(rect, new)
        ]
        if len(matches) == 1:
            drop.add(matches[0])
    if not drop:
        return
    # Replace only this page's annotation array. Deleting the object or
    # mutating a shared array could break links elsewhere in the document.
    native_page = fitz.mupdf.pdf_page_from_fz_page(page.this)
    annotations = native_page.obj().pdf_dict_gets("Annots")
    retained = fitz.mupdf.pdf_new_array(native_page.doc(), annotations.pdf_array_len())
    for i in range(annotations.pdf_array_len()):
        annotation = annotations.pdf_array_get(i)
        if annotation.pdf_to_num() not in drop:
            retained.pdf_array_push(annotation)
    native_page.obj().pdf_dict_puts("Annots", retained)


def restore_inline_citation_links(source, translated, page_numbers):
    """Match local GoTo links by original action and geometry before moving them.

    A source hotspot must overlap a single bracketed key or one fragment of a
    wrapped author-year citation; that marker must occur exactly once on the
    translated page.
    A nearby plain-text alias with the same action follows the key only when
    its source text and unique translated position are unambiguous.
    Rotated pages, irregular quads and ambiguous links keep their source geometry.
    """
    if len(source) != len(translated):
        return 0
    source_actions = LocalDestinations(source)
    translated_actions = LocalDestinations(translated)
    moved = 0
    for index in sorted(set(page_numbers)):
        original = source[index]
        rendered = translated[index]
        if original.rotation or rendered.rotation or original.rect != rendered.rect:
            continue
        source_link_regions = []
        links = Counter()
        for xref, rect, _ in _native_link_regions(original):
            action = source_actions.link(xref)
            bounds = _rect_signature(rect)
            if action and action[0] == "GoTo" and bounds:
                source_link_regions.append((action, rect))
                links[(bounds, action)] += 1
        if not links:
            continue

        source_lines = _text_lines(original)
        translated_lines = _text_lines(rendered)
        source_keys = _citation_boxes(source_lines)
        source_author_years = _author_year_parts(source_lines, wrapped_only=True)
        if not source_keys and not source_author_years:
            continue
        source_author_year_actions = {}
        for key, occurrences in source_author_years.items():
            if len(occurrences) != 1:
                continue
            parts = {
                part: [
                    action
                    for action, rect in source_link_regions
                    if _matches_hotspot(box, rect)
                ]
                for part, box in occurrences[0].items()
            }
            author_actions = parts["author"]
            year_actions = parts["year"]
            if len(author_actions) > 1 or len(year_actions) > 1:
                source_author_year_actions[key] = False
            elif author_actions and year_actions:
                source_author_year_actions[key] = (
                    author_actions[0] if author_actions[0] == year_actions[0] else False
                )
            elif author_actions:
                source_author_year_actions[key] = author_actions[0]
            elif year_actions:
                source_author_year_actions[key] = year_actions[0]
            else:
                source_author_year_actions[key] = None
        translated_keys = _citation_boxes(translated_lines)
        translated_author_years = _author_year_parts(translated_lines)
        candidates = [
            (action, xref, rect, quads)
            for xref, rect, quads in _native_link_regions(rendered)
            if links[(_rect_signature(rect), action := translated_actions.link(xref))]
            == 1
        ]
        counts = Counter(
            (_rect_signature(rect), action) for action, _, rect, _ in candidates
        )
        aliases = []
        moved_anchors = []
        for action, xref, rect, quads in candidates:
            if counts[(_rect_signature(rect), action)] != 1:
                continue
            matches = [
                (("bracket", key), box)
                for key, boxes in source_keys.items()
                for box in boxes
                if _matches_hotspot(box, rect)
            ]
            matches.extend(
                (("author_year", key, part), box)
                for key, occurrences in source_author_years.items()
                for occurrence in occurrences
                for part, box in occurrence.items()
                if _matches_hotspot(box, rect)
            )
            if not matches:
                if _rectangular_hotspot(rect, quads) and _has_no_link_artwork(
                    rendered.parent, xref
                ):
                    aliases.append((action, xref, rect, quads))
                continue
            if len(matches) != 1:
                continue
            match_key, source_box = matches[0]
            if match_key[0] == "bracket":
                key = match_key[1]
                if len(source_keys[key]) != 1 or len(translated_keys[key]) != 1:
                    continue
                target_box = translated_keys[key][0]
            else:
                _, key, part = match_key
                counterpart = source_author_year_actions.get(key)
                if (
                    len(source_author_years[key]) != 1
                    or len(translated_author_years[key]) != 1
                    or counterpart is False
                    or (counterpart is not None and action != counterpart)
                ):
                    continue
                target_box = translated_author_years[key][0][part]
            if max(abs(a - b) for a, b in zip(source_box, target_box)) <= 0.5:
                continue
            new = target_box & rendered.rect
            if match_key[0] == "author_year" and (
                new.is_empty or not _has_rendered_contrast(rendered, new)
            ):
                continue
            if not new.is_empty and _move_link(rendered, xref, rect, new, quads):
                moved += 1
                if match_key[0] == "bracket":
                    moved_anchors.append((action, source_box, new))
        relocated_aliases = set()
        for action, xref, old, quads in aliases:
            anchors = [
                target_anchor
                for candidate, source_anchor, target_anchor in moved_anchors
                if candidate == action
                and _precedes_citation(old, source_anchor)
                and not _precedes_citation(old, target_anchor)
            ]
            if len(anchors) != 1:
                continue
            target_anchor = anchors[0]
            phrase = _text_in_hotspot(source_lines, old)
            if not phrase:
                continue
            targets = [
                box
                for box in _text_phrase_boxes(translated_lines, phrase)
                if _precedes_citation(box, target_anchor)
            ]
            if len(targets) != 1:
                continue
            new = targets[0] & rendered.rect
            if (
                not new.is_empty
                and _has_rendered_contrast(rendered, new)
                and _move_link(rendered, xref, old, new, quads)
            ):
                moved += 1
                relocated_aliases.add(xref)

        _drop_redundant_aliases(
            rendered,
            [alias for alias in aliases if alias[1] not in relocated_aliases],
            moved_anchors,
        )
    return moved
