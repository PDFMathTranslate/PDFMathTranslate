"""Keep linked author-year citations together in RetainPDF render text."""

import re
from collections import Counter
from operator import itemgetter
from typing import Any, Mapping, Sequence

import fitz

from pdf2zh.pdf_citation_links import (
    _AUTHOR_YEAR,
    _author_year_key,
    _author_year_parts,
    _text_lines,
    unique_hotspot_link,
)
from pdf2zh.pdf_citation_links import native_goto_links as _native_goto_links


def _author_year_citation(match):
    author = match.group("author")
    relation = re.search(r"\bet\s*al\.?|[&]|\band\b", author)
    return bool(
        match.group("open")
        or match.group("year_open")
        or match.group("separator").strip()
        or relation
    )


def _wrapped(author, year):
    author, year = fitz.Rect(author), fitz.Rect(year)
    vertical_overlap = min(author.y1, year.y1) - max(author.y0, year.y0)
    return vertical_overlap < 0.5 * min(author.height, year.height)


def linked_author_year_pairs(page, *, wrapped_only=False):
    """Find unique author-year markers with separate, same-action GoTo links.

    The return value is keyed by the citation matcher's normalized author-year
    identity. Each value contains ``author`` and ``year`` parts, each carrying
    the visible glyph rectangle, annotation rectangles, native GoTo action,
    annotation xref, and any authored quad points. All rectangles except
    ``native_rect`` are in PyMuPDF display coordinates; ``native_rect`` is the
    original PDF ``/Rect`` tuple.

    Ambiguous repeated citation identities, markers covered by multiple links,
    shared author/year annotations, and different or non-GoTo actions are
    omitted. This keeps callers from moving a hotspot on lexical evidence alone.
    """
    links = _native_goto_links(page)
    if not links:
        return {}
    return match_linked_author_year_pairs(
        _text_lines(page), links, wrapped_only=wrapped_only
    )


def match_linked_author_year_pairs(lines, links, *, wrapped_only=False):
    occurrences = _author_year_parts(lines, wrapped_only=wrapped_only)
    bounds = itemgetter("annotation_rect")
    result = {}

    for key, matches in occurrences.items():
        if len(matches) != 1:
            continue
        occurrence = matches[0]
        author_glyph = fitz.Rect(occurrence["author"])
        year_glyph = fitz.Rect(occurrence["year"])
        author_link = unique_hotspot_link(author_glyph, links, bounds)
        year_link = unique_hotspot_link(year_glyph, links, bounds)
        if author_link is None or year_link is None:
            continue
        if (
            author_link["xref"] == year_link["xref"]
            or author_link["action"] != year_link["action"]
        ):
            continue
        result[key] = {
            "key": key,
            "wrapped": _wrapped(author_glyph, year_glyph),
            "author": {
                "glyph_rect": author_glyph,
                **author_link,
            },
            "year": {
                "glyph_rect": year_glyph,
                **year_link,
            },
        }
    return result


def keep_linked_authors_together(
    page, items: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return render-only item copies with matched linked authors kept intact.

    For each uniquely matched source author-year pair that wraps across source
    lines and has two independent same-action GoTo annotations, replace the
    spaces inside the corresponding translated author phrase with NBSP. Source
    text and all caller-owned mappings remain unchanged. Missing or repeated
    source/target matches are left untouched.
    """
    copied = [dict(item) for item in items]
    pairs = linked_author_year_pairs(page, wrapped_only=True)
    if not pairs:
        return copied

    source_hits = Counter()
    target_hits = Counter()
    for item in copied:
        source_text = item.get("source_text")
        if isinstance(source_text, str):
            for match in _AUTHOR_YEAR.finditer(source_text):
                if _author_year_citation(match):
                    source_hits[
                        _author_year_key(match.group("author"), match.group("year"))
                    ] += 1
        translated_text = item.get("translated_text")
        if isinstance(translated_text, str):
            for match in _AUTHOR_YEAR.finditer(translated_text):
                if _author_year_citation(match):
                    key = _author_year_key(match.group("author"), match.group("year"))
                    if key in pairs:
                        target_hits[key] += 1

    for key in pairs:
        if source_hits[key] != 1 or target_hits[key] != 1:
            continue
        source_index = target_index = None
        target_match = None
        for index, item in enumerate(copied):
            source_text = item.get("source_text")
            if isinstance(source_text, str) and any(
                _author_year_citation(match)
                and _author_year_key(match.group("author"), match.group("year")) == key
                for match in _AUTHOR_YEAR.finditer(source_text)
            ):
                source_index = index
            translated_text = item.get("translated_text")
            if isinstance(translated_text, str):
                matches = [
                    match
                    for match in _AUTHOR_YEAR.finditer(translated_text)
                    if _author_year_citation(match)
                    and _author_year_key(match.group("author"), match.group("year"))
                    == key
                ]
                if matches:
                    target_index, target_match = index, matches[0]
        if source_index is None or target_index != source_index or target_match is None:
            continue

        item = copied[target_index]
        translated_text = item["translated_text"]
        start, end = target_match.span("author")
        author = target_match.group("author")
        unbroken_author = re.sub(r"\s+", "\u00a0", author)
        if unbroken_author != author:
            item["translated_text"] = (
                translated_text[:start] + unbroken_author + translated_text[end:]
            )
    return copied
