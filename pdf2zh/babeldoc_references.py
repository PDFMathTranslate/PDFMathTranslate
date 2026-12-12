"""Keep translated bibliographic entries in their source hanging-indent rows."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from statistics import median

from babeldoc.document_il import Box, PdfParagraphComposition

from pdf2zh.babeldoc_title import _box_coordinates, _intersects, _page_box


@dataclass
class ReferenceEntry:
    number: str
    initial: str
    label: list
    left: float
    author: str = ""
    second_initial: str = ""
    baselines: list[float] = field(default_factory=list)
    source_rows: list[list] = field(default_factory=list)


def reference_entries(paragraph):
    """Require a run of consecutive hanging labels followed by author initials."""
    if (
        getattr(paragraph, "vertical", False)
        or len(getattr(paragraph, "pdf_paragraph_composition", ())) < 3
    ):
        return None
    entries = []
    numbered = []
    previous_y = None
    for composition in paragraph.pdf_paragraph_composition:
        line = getattr(composition, "pdf_line", None)
        chars = [
            c
            for c in getattr(line, "pdf_character", ())
            if (c.char_unicode or "").strip()
        ]
        if not chars or any(
            not getattr(c, "box", None) or getattr(c, "vertical", False) for c in chars
        ):
            return None
        text = "".join(c.char_unicode for c in chars)
        # The parser sometimes omits spaces between a number and the author.
        match = re.match(r"^([0-9]{1,4})([A-Z])\.", text)
        baseline = median(c.box.y for c in chars)
        if previous_y is not None and baseline >= previous_y - 1:
            return None
        previous_y = baseline
        if (
            match
            and len(chars) > len(match[1])
            and all(len(c.char_unicode) == 1 for c in chars[: len(match[1]) + 1])
        ):
            label = chars[: len(match[1])]
            body = chars[len(label)].box.x
            if body - label[-1].box.x2 > 0.5:
                author = re.sub(r"[^A-Za-z]", "", text[len(label) :])[:16]
                initials = re.match(r"P\.([A-Z])\.", text[len(label) :])
                entry = ReferenceEntry(
                    match[1],
                    match[2],
                    label,
                    body,
                    author,
                    initials[1] if initials else "",
                )
                numbered.append(entry)
                entries.append(entry)
        if not entries:
            entries.append(ReferenceEntry("", "", [], chars[0].box.x))
        entry = entries[-1]
        if (not entry.label or entry.baselines) and abs(
            chars[0].box.x - entry.left
        ) > 1:
            return None
        glyphs = line.pdf_character
        if entry.label and not entry.baselines:
            glyphs = glyphs[glyphs.index(entry.label[-1]) + 1 :]
        entry.source_rows.append(glyphs)
        entry.baselines.append(baseline)
    if (
        len(numbered) < 3
        or any(
            int(b.number) != int(a.number) + 1 for a, b in zip(numbered, numbered[1:])
        )
        or max(e.left for e in entries) - min(e.left for e in entries) > 1
        or not any(len(e.baselines) > 1 for e in entries)
    ):
        return None
    return entries


def _segments(entries, units):
    # Each string position corresponds to one unit. Formulas keep their place.
    text = "".join(u.try_get_unicode() or "\ufffc" for u in units)
    if len(text) != len(units):
        return None
    cuts = []
    prefixes = {}
    for entry in entries:
        if not entry.number:
            cuts.append((0, 0))
            continue
        pattern = rf"(?<![\w.]){entry.number}\s*(?={entry.initial}\s*\.)"
        hits = list(re.finditer(pattern, text))
        if len(hits) == 1:
            cuts.append(hits[0].span())
            continue
        if not hits and entry.second_initial:
            # "P." may be localized as a page label between the reference
            # number and the second author initial. Verify the remaining name.
            localized = list(
                re.finditer(
                    rf"(?<![\w.]){entry.number}页[。.]\s*(?={entry.second_initial}\s*\.)",
                    text,
                )
            )
            if len(localized) == 1:
                match = localized[0]
                suffix = re.sub(r"[^A-Za-z]", "", text[match.end() :])
                exemplar = units[match.end()]
                if (
                    len(entry.author) == 16
                    and suffix.startswith(entry.author[1:])
                    and getattr(exemplar, "font", None)
                    and all(exemplar.font.has_glyph(ord(c)) for c in "P. ")
                ):
                    prefix = []
                    for c in "P. ":
                        unit = copy(exemplar)
                        unit.unicode = c
                        prefix.append(unit)
                    prefixes[len(cuts)] = prefix
                    cuts.append(match.span())
                    continue
        if hits or len(entry.author) < 16:
            return None
        # Some translators omit a reference label or interpret it as a page
        # count. Require a unique source-author prefix at a sentence boundary.
        candidates = []
        for match in re.finditer(rf"(?<![A-Za-z]){entry.initial}\s*\.", text):
            prefix = text[: match.start()].rstrip()
            page_label = re.search(rf"(?<![\w.]){entry.number}页[。.]$", prefix)
            if prefix and not page_label and prefix[-1] not in ".。":
                continue
            if re.sub(r"[^A-Za-z]", "", text[match.start() :])[:16] == entry.author:
                candidates.append(
                    (page_label.start() if page_label else match.start(), match.start())
                )
        if len(candidates) != 1:
            return None
        cuts.append(candidates[0])
    if text[: cuts[0][0]].strip() or any(a[1] >= b[0] for a, b in zip(cuts, cuts[1:])):
        return None
    ends = [*(i for i, _ in cuts[1:]), len(units)]
    return [
        prefixes.get(i, []) + units[start:end]
        for i, ((_, start), end) in enumerate(zip(cuts, ends))
    ]


def _with_baseline(unit):
    # Relocated native formula units do not expose the line they were placed on.
    if unit.unicode:
        return unit
    wrapped = copy(unit)

    def relocate(x, y, scale):
        placed = unit.relocate(x, y, scale)
        placed.y = y
        if placed.char is not None:
            placed.char.xobj_id = unit.char.xobj_id
        return placed

    wrapped.relocate = relocate
    return wrapped


def _source_type(entry, units):
    """Reuse embedded glyphs in unambiguous unchanged passages of a translated reference."""
    from babeldoc.document_il.midend.typesetting import TypesettingUnit

    source = [
        (c, y)
        for row, y in zip(entry.source_rows, entry.baselines)
        for c in row
        if (c.char_unicode or "").strip()
    ]
    target = [(i, u) for i, u in enumerate(units) if not u.is_space]
    if not source or not target:
        return units
    # Distinct sentinels ensure neither a multi-codepoint source glyph nor a
    # formula can match a single translated character.
    left = "".join(
        c.char_unicode if len(c.char_unicode) == 1 else "\x00" for c, _ in source
    )
    right = "".join(
        u.unicode if u.unicode and len(u.unicode) == 1 else "\x01" for _, u in target
    )
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    replacements = list(units)
    for a, b, size in matcher.get_matching_blocks():
        if not size:
            continue
        # The verified label anchors the author prefix even in a short match.
        if not (entry.number and a == b == 0):
            run = left[a : a + size]
            if (
                size < 5
                or left.find(run) != left.rfind(run)
                or right.find(run) != right.rfind(run)
            ):
                continue
        for (c, baseline), (index, u) in zip(
            source[a : a + size], target[b : b + size]
        ):
            if (
                u.unicode
                and c.pdf_character_id is not None
                and c.pdf_style
                and c.box
                and c.xobj_id == u.xobj_id
                and abs(c.box.y - baseline) < 0.25
                and c.char_unicode.isascii()
                and c.char_unicode.isprintable()
            ):
                replacements[index] = TypesettingUnit(char=c)
    return replacements


def _unchanged_entry(entry, units):
    if (
        not entry.source_rows
        or not units
        or any(not u.unicode or u.xobj_id != units[0].xobj_id for u in units)
    ):
        return None
    glyphs = []
    source = []
    for row in entry.source_rows:
        source.append(" ")
        previous = None
        for c in row:
            if not c.char_unicode:
                return None
            if (
                previous
                and c.char_unicode.isalnum()
                and previous.char_unicode.isalnum()
                and c.box.x - previous.box.x2 > 0.18 * previous.pdf_style.font_size
            ):
                source.append(" ")
            source.append(c.char_unicode)
            if c.char_unicode.strip():
                if c.pdf_character_id is None or c.xobj_id != units[0].xobj_id:
                    return None
                glyphs.append(c)
            previous = c
    # Preserve significant word boundaries while allowing layout spaces after
    # initials and punctuation, which are frequently implicit in the PDF.
    words = r"\w+|[^\w\s]"
    if re.findall(words, "".join(source)) == re.findall(
        words, "".join(u.unicode for u in units)
    ):
        return [*entry.label, *glyphs]
    return None


def _layout_entry(engine, paragraph, entry, units):
    original = _unchanged_entry(entry, units)
    if original is not None:
        return original
    units = [_with_baseline(u) for u in _source_type(entry, units)]
    while units and units[-1].is_space:
        units.pop()
    if not units:
        return None

    def fit(scale):
        right = paragraph.box.x2
        for _ in range(4):
            # Layout uses only its horizontal bounds; source baselines below
            # determine the final vertical positions.
            box = Box(
                entry.left, paragraph.box.y - paragraph.box.y2, right, paragraph.box.y2
            )
            placed, complete = engine._layout_typesetting_units(
                units, box, scale, 1.3, paragraph, use_english_line_break=True
            )
            if (
                not complete
                or not placed
                or len({u.y for u in placed}) > len(entry.baselines)
            ):
                return None
            overhang = max(u.box.x2 for u in placed) - paragraph.box.x2
            if overhang <= 0.1:
                return placed
            # Hanging punctuation can extend past the supplied typesetting box.
            right -= overhang + 0.1
        return None

    placed = fit(1.0)
    if placed is None:
        # Try modestly narrower word spaces before reducing the visible type.
        # Copy only ordinary spaces; names, formula units and punctuation keep
        # their own advances. Leave already-fitting entries at normal spacing.
        spaces = [(i, u) for i, u in enumerate(units) if u.unicode == " "]
        for ratio in (0.95, 0.9, 0.85, 0.8):
            for index, space in spaces:
                narrow = copy(space)
                narrow.font_size = space.font_size * ratio
                units[index] = narrow
            placed = fit(1.0)
            if placed is not None or not spaces:
                break
    if placed is None:
        # Find the largest size that respects the source entry's own line budget.
        lo, hi = 0.75, 1.0
        placed = fit(lo)
        if placed is None:
            return None
        for _ in range(6):
            mid = (lo + hi) / 2
            trial = fit(mid)
            if trial is None:
                hi = mid
            else:
                lo, placed = mid, trial

    baselines = dict(zip(dict.fromkeys(u.y for u in placed), entry.baselines))
    chars = list(entry.label)
    for u in placed:
        delta = baselines[u.y] - u.y
        for char in u.render():
            char.box.y += delta
            char.box.y2 += delta
            visual = getattr(getattr(char, "visual_bbox", None), "box", None)
            if visual is not None and visual is not char.box:
                visual.y += delta
                visual.y2 += delta
            chars.append(char)
    return chars


def typeset_references(engine, paragraph, page, units, entries):
    segments = _segments(entries, units)
    if not segments:
        return False
    bounds = _box_coordinates(paragraph.box)
    crop = _page_box(page)
    if not bounds or not crop:
        return False
    # A column crossing another layout object must keep the normal flow.
    for group in (page.pdf_paragraph, page.pdf_figure, page.pdf_character):
        for obj in group:
            if obj is paragraph:
                continue
            other = _box_coordinates(getattr(obj, "box", None))
            if (
                other
                and _intersects(bounds, other)
                and not (group is page.pdf_figure and other == crop)
            ):
                return False
    local = copy(paragraph)
    local.first_line_indent = False
    local._pdfmath_recovered_glyph = False
    result = []
    for entry, segment in zip(entries, segments):
        chars = _layout_entry(engine, local, entry, segment)
        if not chars:
            return False
        if any(
            c.box.x < bounds[0] - 0.5
            or c.box.x2 > bounds[2] + 0.5
            or c.box.y < crop[1]
            or c.box.y2 > crop[3]
            for c in chars
        ):
            return False
        result.extend(chars)
    paragraph.pdf_paragraph_composition = [
        PdfParagraphComposition(pdf_character=c) for c in result
    ]
    paragraph.scale = 1.0
    return True
