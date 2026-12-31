"""Relocate BabelDOC citation annotations and nearby plain-text aliases."""

from collections import Counter

import fitz

from pdf2zh.pdf_citation_links import (
    _author_year_parts,
    _citation_boxes,
    _has_no_link_artwork,
    _has_rendered_contrast,
    _matches_hotspot,
    _move_link,
    _rectangular_hotspot,
    _text_in_hotspot,
    _text_lines,
    _text_phrase_boxes,
    citation_link_index,
    link_regions_with_actions,
    unique_bracketed_target,
)
from pdf2zh.pdf_destinations import LocalDestinations
from pdf2zh.pdf_navigation import _rect_signature


def _precedes_citation(alias, anchor):
    """Accept a text link immediately before the key on the same source line."""
    height = max(alias.height, anchor.height)
    vertical_overlap = min(alias.y1, anchor.y1) - max(alias.y0, anchor.y0)
    gap = anchor.x0 - alias.x1
    return vertical_overlap >= 0.8 * height and -0.1 * height <= gap <= 0.5 * height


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
        for action, _, rect, _ in link_regions_with_actions(original, source_actions):
            bounds = _rect_signature(rect)
            if action and action[0] == "GoTo" and bounds:
                source_link_regions.append((action, rect))
                links[(bounds, action)] += 1
        if not links:
            continue
        candidates = {
            signature: annotations[0]
            for signature, annotations in citation_link_index(
                rendered, translated_actions
            ).items()
            if links[signature] == len(annotations) == 1
        }
        if not candidates:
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
        aliases = []
        moved_anchors = []
        for signature, (xref, rect, quads) in candidates.items():
            _, action = signature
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
                target_box = unique_bracketed_target(key, source_keys, translated_keys)
                if target_box is None:
                    continue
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
