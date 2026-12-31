"""Repair text extraction from one fingerprinted publisher symbol font."""

from __future__ import annotations

import hashlib
import re

_FONT_FINGERPRINTS = {
    "AdvPi1": {
        "sha256": "0b595388b15bcd1e3237b34887069d9848e4f5b63b56bee5442dcea61b6ebac4",
        "extension": "cff",
        "font_type": "Type1",
        "encoding": "WinAnsiEncoding",
        "characters": str.maketrans({"a": "α", "b": "β", "m": "μ", "p": "π", "4": ">"}),
    },
}
_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")


def _embedded_font_digest(data):
    return hashlib.sha256(data).hexdigest()


def _font_family(base_font):
    if not isinstance(base_font, str):
        return None
    return _SUBSET_PREFIX.sub("", base_font.lstrip("/"))


def attested_symbol_fonts(document):
    """Return symbol fonts proven by their embedded program and PDF encoding.

    Any same-family resource with another xref or a different encoding makes
    that family's mapping ambiguous, so it remains untouched.
    """
    resources = {family: [] for family in _FONT_FINGERPRINTS}
    for page_index in range(document.page_count):
        for resource in document[page_index].get_fonts(full=True):
            if len(resource) < 6:
                continue
            family = _font_family(resource[3])
            if family in resources:
                resources[family].append(resource)

    proven = {}
    for family, entries in resources.items():
        if not entries:
            continue
        xrefs = {entry[0] for entry in entries}
        if len(xrefs) != 1:
            continue
        if any(
            entry[1] != _FONT_FINGERPRINTS[family]["extension"]
            or entry[2] != _FONT_FINGERPRINTS[family]["font_type"]
            or entry[5] != _FONT_FINGERPRINTS[family]["encoding"]
            for entry in entries
        ):
            continue

        xref = next(iter(xrefs))
        try:
            name, extension, font_type, data = document.extract_font(xref)
            encoding_kind, encoding_value = document.xref_get_key(xref, "Encoding")
            unicode_kind, _unicode_value = document.xref_get_key(xref, "ToUnicode")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            continue
        proof = _FONT_FINGERPRINTS[family]
        if (
            _font_family(name) != family
            or extension != proof["extension"]
            or font_type != proof["font_type"]
            or _embedded_font_digest(data) != proof["sha256"]
            or (encoding_kind, encoding_value) != ("name", "/" + proof["encoding"])
            or unicode_kind != "null"
        ):
            continue
        proven[family] = proof["characters"]
    return proven


def translation_block(block, symbol_fonts):
    """Copy only the text spans needing an attested glyph decoding repair."""
    if not symbol_fonts:
        return block
    lines = []
    changed = False
    for line in block.get("lines", ()):
        spans = []
        for span in line.get("spans", ()):
            copied = span
            table = symbol_fonts.get(_font_family(span.get("font")))
            text = span.get("text")
            if table is not None and isinstance(text, str):
                corrected = text.translate(table)
                if corrected != text:
                    copied = {**span, "text": corrected}
                    changed = True
            spans.append(copied)
        lines.append({**line, "spans": spans})
    return {**block, "lines": lines} if changed else block
