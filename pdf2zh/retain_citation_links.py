"""Reattach covered RetainPDF citations to the translated PDF text."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import fitz
import pikepdf

from pdf2zh.babeldoc_citation_links import (
    _author_year_parts,
    _citation_boxes,
    _has_rendered_contrast,
    _matches_hotspot,
    _move_link,
    _rectangular_hotspot,
    _text_lines,
)
from pdf2zh.pdf_destinations import LocalDestinations
from pdf2zh.pdf_navigation import _native_link_regions, _rect_signature
from pdf2zh.retain_text_cleanup import _first_changed_scale, _glyph_key, _invariant


@dataclass(frozen=True)
class _Move:
    old: fitz.Rect
    new: fitz.Rect
    source_text: fitz.Rect
    action: tuple


def _link_index(page):
    destinations = LocalDestinations(page.parent)
    links = defaultdict(list)
    for xref, rect, quads in _native_link_regions(page):
        links[_rect_signature(rect), destinations.link(xref)].append((xref, quads))
    return links


def _bind_links(links, moves):
    bound = []
    for move in moves:
        matching = links.get((_rect_signature(move.old), move.action), ())
        if len(matching) != 1:
            return None
        ((xref, quads),) = matching
        if not _rectangular_hotspot(move.old, quads):
            return None
        bound.append((xref, quads, move))
    return bound if len({xref for xref, _, _ in bound}) == len(bound) else None


def _match_moves(source, mono, overlay, covers):
    from pdf2zh.retain_citation_text import (
        _native_goto_links,
        linked_author_year_pairs,
    )

    # The overlay was captured before compositing. Its text layer contains no
    # hidden source text, even where the old and new citation boxes overlap.
    if source.rotation or mono.rotation or overlay.rotation:
        return []
    if source.rect != mono.rect or source.rect != overlay.rect:
        return []
    mono_links = _link_index(mono)
    moves = []
    used_mono_xrefs = set()

    linked = linked_author_year_pairs(source)
    if linked:
        translated = _author_year_parts(_text_lines(overlay))
        for key, pair in linked.items():
            parts = ("author", "year")
            if len(translated.get(key, ())) != 1:
                continue
            if not any(
                all(
                    fitz.Rect(cover).contains(pair[part]["glyph_rect"])
                    for part in parts
                )
                for cover in covers
            ):
                continue
            group = []
            for part in parts:
                marker = pair[part]
                new = translated[key][0][part]
                if not overlay.rect.contains(new) or not _has_rendered_contrast(
                    overlay, new
                ):
                    break
                group.append(
                    _Move(
                        marker["annotation_rect"],
                        new,
                        marker["glyph_rect"],
                        marker["action"],
                    )
                )
            if len(group) == len(parts) and (bound := _bind_links(mono_links, group)):
                if not any(xref in used_mono_xrefs for xref, _, _ in bound):
                    moves.extend(group)
                    used_mono_xrefs.update(xref for xref, _, _ in bound)

    source_citations = _citation_boxes(_text_lines(source))
    if source_citations:
        overlay_citations = _citation_boxes(_text_lines(overlay))
        source_goto = _native_goto_links(source)
        for key, src_boxes in source_citations.items():
            if len(src_boxes) != 1 or len(overlay_citations.get(key, ())) != 1:
                continue
            src_box = src_boxes[0]
            new_box = overlay_citations[key][0]
            if not any(fitz.Rect(cover).contains(src_box) for cover in covers):
                continue
            matching = [
                link
                for link in source_goto
                if _matches_hotspot(src_box, link["annotation_rect"])
            ]
            if len(matching) != 1:
                continue
            link = matching[0]
            if not _rectangular_hotspot(link["annotation_rect"], link["quads"]):
                continue
            if not overlay.rect.contains(new_box) or not _has_rendered_contrast(
                overlay, new_box
            ):
                continue
            move = _Move(link["annotation_rect"], new_box, src_box, link["action"])
            bound = _bind_links(mono_links, [move])
            if bound and bound[0][0] not in used_mono_xrefs:
                moves.append(move)
                used_mono_xrefs.add(bound[0][0])

    return moves


def _covered_by_white_drawings(page, rect):
    rect = fitz.Rect(rect)
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        items = drawing.get("items", ())
        color = drawing.get("color")
        stroke_ok = (
            drawing.get("type") == "f"
            or color is None
            or (len(color) == 3 and all(float(v) >= 0.99 for v in color))
        )
        if (
            len(items) != 1
            or items[0][0] != "re"
            or fill is None
            or len(fill) != 3
            or any(float(v) < 0.99 for v in fill)
            or float(drawing.get("fill_opacity", 1)) < 0.99
            or not stroke_ok
        ):
            continue
        box = fitz.Rect(drawing.get("rect"))
        if (
            not box.is_empty
            and box.x0 - 0.02 <= rect.x0
            and box.y0 - 0.02 <= rect.y0
            and box.x1 + 0.02 >= rect.x1
            and box.y1 + 0.02 >= rect.y1
        ):
            return True
    return False


def _ordered_glyphs(page):
    return [
        _glyph_key(trace, char)
        for trace in page.get_texttrace()
        for char in trace["chars"]
    ]


def _same_surviving_glyphs(expected, actual):
    # MuPDF serializes the revised text operators to limited PDF precision.
    # Allow only subpixel numeric drift in surviving glyph origins and boxes.
    return len(expected) == len(actual) and all(
        a[:-2] == b[:-2]
        and all(
            abs(x - y) <= 0.001
            for a_coords, b_coords in zip(a[-2:], b[-2:])
            for x, y in zip(a_coords, b_coords)
        )
        for a, b in zip(expected, actual)
    )


def _redact_isolated_stream(document, index, stream_index, rects):
    with fitz.open() as isolated:
        isolated.insert_pdf(
            document, from_page=index, to_page=index, links=False, annots=False
        )
        page = isolated[0]
        contents = page.get_contents()
        isolated.xref_set_key(page.xref, "Contents", f"{contents[stream_index]} 0 R")
        page = isolated.reload_page(page)
        glyphs = _ordered_glyphs(page)
        expected = [
            glyph
            for glyph in glyphs
            if not any(rect.intersects(fitz.Rect(glyph[-1])) for rect in rects)
        ]
        for rect in rects:
            page.add_redact_annot(rect, fill=False, cross_out=False)
        page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_NONE,
            graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            text=fitz.PDF_REDACT_TEXT_REMOVE,
        )
        if not _same_surviving_glyphs(expected, _ordered_glyphs(page)):
            return None
        return page.read_contents()


def _strip_source_glyphs(document, index, source_page, stream_indexes, moves):
    with fitz.open() as isolated:
        isolated.insert_pdf(
            document, from_page=index, to_page=index, links=False, annots=False
        )
        page = isolated[0]
        contents = page.get_contents()
        if any(si < 0 or si >= len(contents) for si in stream_indexes):
            return None
        if len(stream_indexes) == 1:
            isolated.xref_set_key(
                page.xref, "Contents", f"{contents[stream_indexes[0]]} 0 R"
            )
        else:
            refs = " ".join(f"{contents[si]} 0 R" for si in stream_indexes)
            isolated.xref_set_key(page.xref, "Contents", f"[{refs}]")
        page = isolated.reload_page(page)
        glyphs = _ordered_glyphs(page)
        # Inset the logical word boxes so an adjacent punctuation glyph touching
        # the boundary is not removed as part of the author, year, or marker.
        source_glyphs = _ordered_glyphs(source_page)
        pending_rects = []
        for move in moves:
            rect = move.source_text + (0.03, 0.25, -0.03, -0.25)
            original = [g for g in source_glyphs if rect.intersects(fitz.Rect(g[-1]))]
            if not original:
                return None
            current = [g for g in glyphs if rect.intersects(fitz.Rect(g[-1]))]
            if not current:
                if not _covered_by_white_drawings(document[index], move.source_text):
                    return None
                continue
            if not _same_surviving_glyphs(original, current):
                return None
            pending_rects.append(rect)
        if not pending_rects:
            return {}
        if len(stream_indexes) == 1:
            expected = [
                glyph
                for glyph in glyphs
                if not any(
                    rect.intersects(fitz.Rect(glyph[-1])) for rect in pending_rects
                )
            ]
            for rect in pending_rects:
                page.add_redact_annot(rect, fill=False, cross_out=False)
            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                text=fitz.PDF_REDACT_TEXT_REMOVE,
            )
            if not _same_surviving_glyphs(expected, _ordered_glyphs(page)):
                return None
            return {stream_indexes[0]: page.read_contents()}

        single_glyphs = {}
        for si in stream_indexes:
            with fitz.open() as single_doc:
                single_doc.insert_pdf(
                    document, from_page=index, to_page=index, links=False, annots=False
                )
                spage = single_doc[0]
                single_contents = spage.get_contents()
                single_doc.xref_set_key(
                    spage.xref, "Contents", f"{single_contents[si]} 0 R"
                )
                spage = single_doc.reload_page(spage)
                single_glyphs[si] = _ordered_glyphs(spage)

        rects_by_stream = defaultdict(list)
        for rect in pending_rects:
            combined_hits = [g for g in glyphs if rect.intersects(fitz.Rect(g[-1]))]
            owners = [
                si
                for si in stream_indexes
                if _same_surviving_glyphs(
                    combined_hits,
                    [g for g in single_glyphs[si] if rect.intersects(fitz.Rect(g[-1]))],
                )
            ]
            if len(owners) != 1:
                return None
            rects_by_stream[owners[0]].append(rect)

        replacements = {}
        for si, rects in rects_by_stream.items():
            updated = _redact_isolated_stream(document, index, si, rects)
            if updated is None:
                return None
            replacements[si] = updated
        return replacements


def _replace_source_streams(mono_path, staged, index, replacements):
    with pikepdf.open(mono_path) as pdf:
        page = pdf.pages[index]
        original = page.Contents
        array = isinstance(original, pikepdf.Array)
        streams = list(original) if array else [original]
        for stream_index, contents in replacements.items():
            metadata = {
                key: value
                for key, value in streams[stream_index].items()
                if str(key) not in {"/Length", "/Filter", "/DecodeParms"}
            }
            streams[stream_index] = pdf.make_stream(
                contents, d=pikepdf.Dictionary(metadata)
            )
        page.Contents = pikepdf.Array(streams) if array else streams[0]
        pdf.save(staged)


def repair_retain_citations(source_path, mono_path, overlays, source_streams, covers):
    """Use verified source streams and the exact rendered overlay for each page."""
    mono_path = Path(mono_path)
    if Path(source_path).resolve() == mono_path.resolve():
        raise ValueError("RetainPDF citation repair requires a separate source PDF")
    moved = 0
    skipped = {}
    with fitz.open(source_path) as source, ExitStack() as layers:
        opened = {}
        for index, (path, layer_index) in overlays.items():
            indexes = source_streams.get(index, ())
            if not indexes or not covers.get(index):
                continue
            try:
                if path not in opened:
                    opened[path] = layers.enter_context(fitz.open(path))
                overlay = opened[path][layer_index]
                with fitz.open(mono_path) as mono:
                    moves = _match_moves(
                        source[index], mono[index], overlay, covers[index]
                    )
                    if not moves:
                        continue
                    replacements = _strip_source_glyphs(
                        mono, index, source[index], indexes, moves
                    )
                if replacements is None:
                    skipped[index] = "source_glyphs_changed"
                    continue
                with NamedTemporaryFile(
                    dir=mono_path.parent, suffix=".pdf", delete=False
                ) as temp:
                    staged = Path(temp.name)
                try:
                    if replacements:
                        _replace_source_streams(mono_path, staged, index, replacements)
                        if _invariant(staged) != _invariant(mono_path):
                            skipped[index] = "page_geometry_or_links_changed"
                            continue
                        if _first_changed_scale(mono_path, staged, index) is not None:
                            skipped[index] = "source_glyphs_are_visible"
                            continue
                    else:
                        shutil.copyfile(mono_path, staged)
                    with fitz.open(staged) as candidate:
                        page = candidate[index]
                        bound = _bind_links(_link_index(page), moves)
                        if not bound or not all(
                            _move_link(page, xref, move.old, move.new, quads)
                            for xref, quads, move in bound
                        ):
                            skipped[index] = "unsupported_link_geometry"
                            continue
                        candidate.saveIncr()
                    if _first_changed_scale(mono_path, staged, index) is not None:
                        skipped[index] = "link_appearance_changed"
                        continue
                    os.chmod(staged, mono_path.stat().st_mode & 0o777)
                    os.replace(staged, mono_path)
                    moved += len(moves)
                finally:
                    staged.unlink(missing_ok=True)
            except (
                OSError,
                RuntimeError,
                ValueError,
                IndexError,
                KeyError,
                fitz.mupdf.FzErrorBase,
                pikepdf.PdfError,
            ):
                skipped[index] = "citation_repair_failed"
    return {"moved": moved, "skipped_pages": skipped}
