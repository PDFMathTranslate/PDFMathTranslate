"""Conservatively remove covered source text from Retain Mono PDFs."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping, Sequence
import warnings

import fitz

_RESET = {"Tm", "Td", "TD", "T*", "ET"}
_TEXT_STYLE = {"Tc", "Tw", "Tf", "Tz", "Ts", "TL"}
_COLOR_STYLE = {
    "g",
    "G",
    "rg",
    "RG",
    "k",
    "K",
    "cs",
    "CS",
    "sc",
    "SC",
    "scn",
    "SCN",
}
_TEXT_SHOW = {"Tj", "TJ"}
_EPS = 0.02
_COVER_EDGE_MARGIN_PT = 1.25
_METRIC_BBOX_OVERHANG_PT = 0.1
_METRIC_COVER_EDGE_MARGIN_PT = 0.75


@dataclass(frozen=True)
class _Candidate:
    stream: int | str
    instruction: int
    text: str
    bbox: tuple[float, float, float, float]
    glyphs: tuple[tuple[Any, ...], ...]
    attested: bool = False
    mask_bboxes: tuple[tuple[float, float, float, float], ...] = ()


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _rect(value: Any, fitz: Any) -> Any | None:
    if value is None:
        return None
    try:
        box = fitz.Rect(value)
    except (AssertionError, TypeError, ValueError):
        return None
    return box if not box.is_empty and all(math.isfinite(v) for v in box) else None


def _contains(outer: Any, inner: Any, tolerance_pt: float = _EPS) -> bool:
    return (
        outer.x0 - tolerance_pt <= inner.x0
        and outer.y0 - tolerance_pt <= inner.y0
        and outer.x1 + tolerance_pt >= inner.x1
        and outer.y1 + tolerance_pt >= inner.y1
    )


def _streams(page: Any, pikepdf: Any) -> list[Any]:
    contents = page.get("/Contents")
    if contents is None:
        return []
    values = list(contents) if isinstance(contents, pikepdf.Array) else [contents]
    return values if all(isinstance(value, pikepdf.Stream) for value in values) else []


def _mono_source_stream_indexes(
    source_streams: Sequence[Any], mono_streams: Sequence[Any]
) -> tuple[int, ...] | None:
    """Bind source root streams within either a direct prefix or a tight q/Q wrapper."""
    if not source_streams or len(mono_streams) < len(source_streams):
        return None
    source_data = tuple(stream.read_bytes() for stream in source_streams)
    mono_data = tuple(stream.read_bytes() for stream in mono_streams)
    count = len(source_data)
    if mono_data[:count] == source_data:
        return tuple(range(count))
    if (
        len(mono_data) >= count + 2
        and mono_data[0] == b"q\n"
        and mono_data[1 : count + 1] == source_data
        and mono_data[count + 1] == b"\nQ\n"
    ):
        return tuple(range(1, count + 1))
    return None


def _parse_stream(pdf: Any, stream: Any, pikepdf: Any) -> list[Any]:
    pdf.get_warnings()  # discard warnings raised while opening unrelated objects
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            instructions = list(pikepdf.parse_content_stream(stream))
    except UserWarning as error:
        raise ValueError("pikepdf warned while parsing a content stream") from error
    if pdf.get_warnings():
        raise ValueError("pikepdf reported a warning while parsing a content stream")
    return instructions


def _ascii_show(instruction: Any, pikepdf: Any) -> str | None:
    operands, operator = instruction
    op = str(operator)
    if op == "Tj" and len(operands) == 1 and isinstance(operands[0], pikepdf.String):
        values = operands
    elif op == "TJ" and len(operands) == 1 and isinstance(operands[0], pikepdf.Array):
        values = operands[0]
    else:
        return None
    chunks = []
    for value in values:
        if isinstance(value, pikepdf.String):
            try:
                chunk = bytes(value).decode("ascii")
            except (UnicodeDecodeError, ValueError):
                return None
            if any(ord(char) < 32 or ord(char) == 127 for char in chunk):
                return None
            chunks.append(chunk)
        elif op == "TJ":
            try:
                float(value)  # numeric kerning does not display text
            except (TypeError, ValueError):
                return None
        else:
            return None
    text = "".join(chunks)
    return text if text.isascii() and _norm(text) else None


def _glyph_key(trace: Mapping[str, Any], char: Sequence[Any]) -> tuple[Any, ...]:
    rnd = lambda values: tuple(round(float(v), 4) for v in values)
    style = (
        trace.get("type"),
        trace.get("font"),
        round(float(trace.get("size", 0)), 4),
        rnd(trace.get("color", ())),
        round(float(trace.get("opacity", 1)), 4),
        trace.get("wmode"),
        trace.get("bidi"),
        trace.get("flags"),
    )
    return style + (int(char[0]), int(char[1]), rnd(char[2]), rnd(char[3]))


def _trace_matches(page: Any, text: str) -> list[tuple[int, int, int, Any, int, tuple]]:
    """Map a normalized ASCII text run to one unique get_texttrace char range."""
    target, matches = _norm(text), []
    leading = len(text) - len(text.lstrip(" "))
    trailing = len(text) - len(text.rstrip(" "))
    for trace_index, trace in enumerate(page.get_texttrace()):
        chars = trace.get("chars", ())
        visible = [
            (i, chr(int(char[0])))
            for i, char in enumerate(chars)
            if not chr(int(char[0])).isspace()
        ]
        joined = "".join(char for _, char in visible)
        at = 0
        while True:
            start = joined.find(target, at)
            if start < 0:
                break
            first, last = visible[start][0], visible[start + len(target) - 1][0]
            selected_start, selected_end = first - leading, last + 1 + trailing
            if selected_start < 0 or selected_end > len(chars):
                at = start + 1
                continue
            selected = chars[selected_start:selected_end]
            if any(int(char[0]) != 32 for char in chars[selected_start:first]) or any(
                int(char[0]) != 32 for char in chars[last + 1 : selected_end]
            ):
                at = start + 1
                continue
            boxes = [
                page_rect
                for char in selected
                if (page_rect := _rect(char[3], fitz)) is not None
            ]
            if boxes:
                box = boxes[0]
                for other in boxes[1:]:
                    box |= other
                matches.append(
                    (
                        trace_index,
                        selected_start,
                        selected_end,
                        box,
                        int(trace.get("seqno", -1)),
                        tuple(_glyph_key(trace, char) for char in selected),
                    )
                )
            at = start + 1
    return matches


def _trace_glyph_matches(
    glyphs: Sequence[tuple[Any, ...]],
    traces: Sequence[Mapping[str, Any]],
    *,
    ignore_glyph_ids: bool = False,
) -> list[tuple[int, int, int, Any, int, tuple]]:
    """Find exact styled glyph ranges without rescanning or decoding page text."""

    def key(glyph):
        return glyph[:9] + glyph[10:] if ignore_glyph_ids else glyph

    target = tuple(key(glyph) for glyph in glyphs)
    if not target:
        return []
    matches = []
    for trace_index, trace in enumerate(traces):
        chars = trace.get("chars", ())
        actual = [_glyph_key(trace, char) for char in chars]
        keys = [key(glyph) for glyph in actual]
        for start in range(len(keys) - len(target) + 1):
            end = start + len(target)
            if tuple(keys[start:end]) != target:
                continue
            boxes = [
                box
                for char in chars[start:end]
                if (box := _rect(char[3], fitz)) is not None
            ]
            if not boxes:
                continue
            box = boxes[0]
            for other in boxes[1:]:
                box |= other
            matches.append(
                (
                    trace_index,
                    start,
                    end,
                    box,
                    int(trace.get("seqno", -1)),
                    tuple(actual[start:end]),
                )
            )
    return matches


def _line_texts(item: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Use frozen source spans when the original line attests their text."""
    translated = item.get("translated_text")
    item_box = _rect(item.get("bbox"), fitz)
    if not isinstance(translated, str) or not _norm(translated) or item_box is None:
        return []
    nodes = item.get("source_nodes", ()) or ()
    source_text = item.get("source_text", "")
    legacy_source = _norm(source_text) if isinstance(source_text, str) else ""
    result = []
    for line in item.get("lines", ()) or ():
        if not isinstance(line, Mapping):
            continue
        spans = line.get("spans", ())
        if not spans or any(not isinstance(span, Mapping) for span in spans):
            continue
        texts = [span.get("content", span.get("text", "")) for span in spans]
        if any(not isinstance(text, str) for text in texts):
            continue
        line_box = _rect(line.get("bbox"), fitz)
        if line_box is None or not _contains(item_box, line_box):
            continue
        if nodes:
            raw_line = _norm("".join(texts))
            matched = [
                node
                for node in nodes
                if isinstance(node, Mapping)
                and node.get("disposition") == "translate"
                and isinstance(node.get("original"), str)
                and _norm(node["original"]) == raw_line
                and (box := _rect(node.get("bbox"), fitz)) is not None
                and _contains(box, line_box)
                and _contains(line_box, box)
            ]
            if len(matched) != 1:
                continue
        elif (
            len(spans) != 1
            or not _norm(texts[0])
            or legacy_source.count(_norm(texts[0])) != 1
        ):
            continue
        for span, text in zip(spans, texts):
            if (
                span.get("type", "text") != "text"
                or not any(char.isascii() and char.isalpha() for char in text)
                or not _norm(text)
            ):
                continue
            box = _rect(span.get("bbox", line.get("bbox")), fitz)
            if box is not None and _contains(line_box, box):
                result.append((text, box))
    return result


def _attested_node_lines(
    item: Mapping[str, Any],
) -> list[tuple[str, Any, Any]]:
    """Return source-node text and row boxes only when it attests one line."""
    translated = item.get("translated_text")
    item_box = _rect(item.get("bbox"), fitz)
    nodes = item.get("source_nodes", ()) or ()
    if (
        not isinstance(translated, str)
        or not _norm(translated)
        or item_box is None
        or not nodes
    ):
        return []
    result = []
    for line in item.get("lines", ()) or ():
        if not isinstance(line, Mapping):
            continue
        spans = line.get("spans", ())
        if not spans or any(not isinstance(span, Mapping) for span in spans):
            continue
        texts = [span.get("content", span.get("text", "")) for span in spans]
        if any(not isinstance(text, str) for text in texts):
            continue
        line_box = _rect(line.get("bbox"), fitz)
        if line_box is None or not _contains(item_box, line_box):
            continue
        raw_line = _norm("".join(texts))
        matched = [
            node
            for node in nodes
            if isinstance(node, Mapping)
            and node.get("disposition") == "translate"
            and isinstance(node.get("original"), str)
            and _norm(node["original"]) == raw_line
            and (box := _rect(node.get("bbox"), fitz)) is not None
            and _contains(box, line_box)
            and _contains(line_box, box)
        ]
        if len(matched) == 1:
            node_box = _rect(matched[0].get("bbox"), fitz)
            if node_box is not None:
                result.append((_norm(matched[0]["original"]), node_box, line_box))
    return result


def _regions(page: Any) -> list[Any] | None:
    try:
        if list(page.annots() or ()) or list(page.widgets() or ()):
            return None  # Keep annotated and form pages outside this cleanup.
        return [
            box
            for link in page.get_links()
            if (box := _rect(link.get("from"), fitz)) is not None
        ]
    except (RuntimeError, ValueError):
        return None


def _white_cover_after(
    page: Any,
    seqno: int,
    drawings: Sequence[Any] | None = None,
    margin_pt: float = _COVER_EDGE_MARGIN_PT,
) -> list[tuple[Any, Any]]:
    covers = []
    for drawing in page.get_drawings() if drawings is None else drawings:
        fill = drawing.get("fill")
        items = drawing.get("items", ())
        if (
            len(items) != 1
            or items[0][0] != "re"
            or fill is None
            or len(fill) != 3
            or any(abs(float(v) - 1) > 1e-6 for v in fill)
            or float(drawing.get("fill_opacity", 1)) < 1 - 1e-6
            or int(drawing.get("seqno", -1)) <= seqno
        ):
            continue
        box = _rect(drawing.get("rect"), fitz)
        if box is not None:
            # A fully contained glyph can still contribute to an antialiased
            # pixel at the cover edge; the caller selects the required inset.
            interior = box + (
                margin_pt,
                margin_pt,
                -margin_pt,
                -margin_pt,
            )
            if not interior.is_empty:
                covers.append((box, interior))
    return covers


def _inline_boxes(items: Sequence[Mapping[str, Any]]) -> list[Any]:
    return [
        box
        for item in items
        for marker in item.get("inline_math", ()) or ()
        if isinstance(marker, Mapping)
        if (box := _rect(marker.get("bbox"), fitz)) is not None
    ]


def _marked_text_shows(streams: Sequence[Sequence[Any]]) -> set[tuple[int, int]] | None:
    """Marked-content regions can span multiple root streams on one page."""
    depth = 0
    positions = set()
    for stream_index, instructions in enumerate(streams):
        for index, instruction in enumerate(instructions):
            op = str(getattr(instruction, "operator", ""))
            if op in {"BMC", "BDC"}:
                depth += 1
            elif op == "EMC":
                depth -= 1
                if depth < 0:
                    return None
            elif depth and op in _TEXT_SHOW:
                positions.add((stream_index, index))
    return positions if depth == 0 else None


def _candidates(
    source_pdf: Any,
    page_index: int,
    source_page: Any,
    mono_page: Any,
    mono_pdf_page: Any,
    source_streams: Sequence[Any],
    items: Sequence[Mapping[str, Any]],
    covers: Sequence[Any],
    pikepdf: Any,
    renderer_masks_attested: bool = False,
) -> list[_Candidate]:
    source_ops = [
        _parse_stream(source_pdf, stream, pikepdf) for stream in source_streams
    ]
    if any(
        hasattr(op, "operator") and str(op.operator) == "Tr"
        for stream in source_ops
        for op in stream
    ):
        return []  # Text clipping modes can affect later graphics.
    marked = _marked_text_shows(source_ops)
    if marked is None:
        return []
    blocked = _regions(source_page)
    if blocked is None:
        return []
    math_boxes = _inline_boxes(items)

    lines = [(item, text, box) for item in items for text, box in _line_texts(item)]
    attested_nodes = [
        (item, text, node_box, line_box)
        for item in items
        for text, node_box, line_box in _attested_node_lines(item)
    ]

    from pdf2zh.retain_text_forms import bound_text_forms
    from pdf2zh.retain_text_trace import trace_root_text_shows

    form_streams = bound_text_forms(
        source_pdf.pages[page_index], mono_pdf_page, source_ops
    )
    form_ops = {
        name: _parse_stream(source_pdf, stream, pikepdf)
        for name, stream in form_streams.items()
    }
    form_marked = {
        name: _marked_text_shows([instructions])
        for name, instructions in form_ops.items()
    }
    tagged_shows = trace_root_text_shows(
        source_pdf,
        page_index,
        source_ops,
        source_page,
        _glyph_key,
        form_ops=form_ops,
    )

    show_positions_by_text: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for stream_index, ops in enumerate(source_ops):
        for op_index, instruction in enumerate(ops):
            if (
                hasattr(instruction, "operator")
                and str(instruction.operator) in _TEXT_SHOW
            ):
                text = _ascii_show(instruction, pikepdf)
                if text is not None:
                    normalized = _norm(text)
                    show_positions_by_text[normalized].append((stream_index, op_index))

    results = []
    mono_regions = _regions(mono_page)
    if mono_regions is None:
        return []
    mono_traces = mono_page.get_texttrace()
    mono_drawings = mono_page.get_drawings()
    mono_matches_by_glyphs: dict[tuple, list[tuple[int, int, int, Any, int, tuple]]] = (
        {}
    )
    show_ops = [
        ((stream_index, op_index), instruction)
        for stream_index, ops in enumerate(source_ops)
        for op_index, instruction in enumerate(ops)
    ] + [
        ((name, op_index), instruction)
        for name, ops in form_ops.items()
        for op_index, instruction in enumerate(ops)
    ]
    for (stream_index, op_index), instruction in show_ops:
        if (
            not hasattr(instruction, "operator")
            or str(instruction.operator) not in _TEXT_SHOW
        ):
            continue
        tagged = tagged_shows.get((stream_index, op_index))
        if tagged is not None:
            text = tagged.text
            source_box = _rect(tagged.bbox, fitz)
            source_glyphs = tagged.glyphs
        else:
            # The fallback accepts only a single root opcode and trace
            # occurrence; repeated or non-ASCII text needs tagged binding.
            if isinstance(stream_index, str):
                continue
            text = _ascii_show(instruction, pikepdf)
            if text is None:
                continue
            normalized = _norm(text)
            same_text_ops = show_positions_by_text.get(normalized, ())
            trace_matches = _trace_matches(source_page, normalized)
            if len(same_text_ops) != 1 or len(trace_matches) != 1:
                continue
            source_match = trace_matches[0]
            source_box = _rect(source_match[3], fitz)
            source_glyphs = source_match[5]
        if source_box is None or not source_glyphs:
            continue
        normalized = _norm(text)
        line_matches = [
            line
            for line in lines
            if _norm(line[1]) == normalized and _contains(line[2], source_box)
        ]
        node_matches = [
            node
            for node in attested_nodes
            if tagged is not None
            and normalized in node[1]
            and _contains(node[2], source_box)
            and _contains(node[3], source_box)
        ]
        if isinstance(stream_index, str) and tagged is not None and not node_matches:
            node_matches = [
                node
                for node in attested_nodes
                if _contains(node[2], source_box) and _contains(node[3], source_box)
            ]
        renderer_cover = next(
            (cover for cover in covers if _contains(cover, source_box)), None
        )
        renderer_attested = (
            renderer_masks_attested
            and tagged is not None
            and renderer_cover is not None
            and any(
                isinstance(item.get("translated_text"), str)
                and _norm(item["translated_text"])
                for item in items
            )
        )
        node_attested = len(node_matches) == 1
        metric_overhang = False
        if renderer_attested:
            item = None
            line_box = renderer_cover
            node_attested = False
        elif len(line_matches) == 1:
            item, _, line_box = line_matches[0]
            node_attested = node_attested and node_matches[0][0] is item
            if (
                not node_attested
                and renderer_cover is None
                and covers
                and any(
                    _contains(cover, source_box, _METRIC_BBOX_OVERHANG_PT)
                    for cover in covers
                )
            ):
                metric_overhang = True
        elif not line_matches and node_attested:
            item, _, _, line_box = node_matches[0]
        elif renderer_cover is None and covers:
            # Font text traces can overhang the parser's logical line/item
            # bounds by a fraction of a point. This fallback applies only when
            # the requested source cover itself misses the trace by at most
            # 0.1 pt; a layout mismatch alone is insufficient.
            overhang_lines = [
                line
                for line in lines
                if _norm(line[1]) == normalized
                and _contains(line[2], source_box, _METRIC_BBOX_OVERHANG_PT)
            ]
            if len(overhang_lines) != 1 or not any(
                _contains(cover, source_box, _METRIC_BBOX_OVERHANG_PT)
                for cover in covers
            ):
                continue
            item, _, line_box = overhang_lines[0]
            node_attested = False
            metric_overhang = True
        else:
            continue
        if line_box is None:
            continue
        if isinstance(stream_index, str):
            marked_form = form_marked.get(stream_index)
            if marked_form is None or (0, op_index) in marked_form:
                continue
        elif (stream_index, op_index) in marked:
            continue
        item_box = _rect(item.get("bbox"), fitz) if item is not None else None
        attested = node_attested or renderer_attested
        if not attested and item_box is None:
            continue
        tolerance = _METRIC_BBOX_OVERHANG_PT if metric_overhang else _EPS
        cover_margin = (
            0.0
            if attested
            else (
                _METRIC_COVER_EDGE_MARGIN_PT
                if metric_overhang
                else _COVER_EDGE_MARGIN_PT
            )
        )
        # The translation may repaint the same text after the white cover.
        ignore_glyph_ids = isinstance(stream_index, str)
        glyph_key = (ignore_glyph_ids, tuple(source_glyphs))
        if glyph_key not in mono_matches_by_glyphs:
            mono_matches_by_glyphs[glyph_key] = _trace_glyph_matches(
                source_glyphs,
                mono_traces,
                ignore_glyph_ids=ignore_glyph_ids,
            )
        mono_matches = []
        for match in mono_matches_by_glyphs[glyph_key]:
            covering_masks = tuple(
                tuple(mask)
                for mask, interior in _white_cover_after(
                    mono_page,
                    match[4],
                    drawings=mono_drawings,
                    margin_pt=cover_margin,
                )
                if _contains(interior, match[3])
            )
            if covering_masks:
                mono_matches.append((match, covering_masks))
        if len(mono_matches) != 1:
            continue
        mm, mask_bboxes = mono_matches[0]
        mono_box = mm[3]
        if not _contains(line_box, source_box, tolerance) or not _contains(
            line_box, mono_box, tolerance
        ):
            continue
        if not renderer_attested and (
            item_box is None
            or not _contains(item_box, source_box, tolerance)
            or not _contains(item_box, mono_box, tolerance)
        ):
            continue
        if not covers or not any(
            _contains(cover, source_box, tolerance) for cover in covers
        ):
            continue
        if not attested:
            if any(source_box.intersects(box) for box in blocked + mono_regions):
                continue
            if any(source_box.intersects(box) for box in math_boxes):
                continue
        results.append(
            _Candidate(
                stream_index,
                op_index,
                text,
                tuple(source_box),
                mm[5],
                attested=attested,
                mask_bboxes=mask_bboxes,
            )
        )
    # A text show advances the drawing position. Only drop a covered suffix
    # before a position reset, so any surviving shows keep their original origin.
    eligible = {
        (candidate.stream, candidate.instruction): candidate for candidate in results
    }
    removable = []
    for stream_index, ops in enumerate(source_ops):
        position_resets = False
        for index in range(len(ops) - 1, -1, -1):
            operator = str(getattr(ops[index], "operator", ""))
            if operator in _RESET:
                position_resets = True
            elif operator in _TEXT_STYLE or operator in _COLOR_STYLE:
                continue
            elif (
                position_resets
                and (candidate := eligible.get((stream_index, index))) is not None
            ):
                removable.append(candidate)
            else:
                position_resets = False
    for form_name, ops in form_ops.items():
        position_resets = False
        for index in range(len(ops) - 1, -1, -1):
            operator = str(getattr(ops[index], "operator", ""))
            if operator in _RESET:
                position_resets = True
            elif operator in _TEXT_STYLE or operator in _COLOR_STYLE:
                continue
            elif (
                position_resets
                and (candidate := eligible.get((form_name, index))) is not None
            ):
                removable.append(candidate)
            else:
                position_resets = False
    return sorted(
        removable,
        key=lambda candidate: (
            isinstance(candidate.stream, str),
            str(candidate.stream),
            candidate.instruction,
        ),
    )


def _trace_glyphs(page: Any) -> Counter[tuple[Any, ...]]:
    return Counter(
        _glyph_key(trace, char)
        for trace in page.get_texttrace()
        for char in trace.get("chars", ())
    )


def _invariant(path: Path) -> tuple[Any, ...]:
    """Stable page boxes, links, and outline titles/targets (no xrefs)."""
    from pdf2zh.pdf_navigation import _link_signature

    with fitz.open(path) as doc:
        pages = []
        for page in doc:
            boxes = tuple(
                tuple(round(float(v), 3) for v in box)
                for box in (
                    page.mediabox,
                    page.cropbox,
                    page.trimbox,
                    page.bleedbox,
                    page.artbox,
                )
            )
            links = tuple(
                sorted(
                    (
                        signature
                        for link in page.get_links()
                        if (signature := _link_signature(link)) is not None
                    ),
                    key=repr,
                )
            )
            pages.append((boxes, int(page.rotation), links))
        toc = tuple(tuple(entry[:3]) for entry in doc.get_toc(simple=True))
        return len(doc), tuple(pages), toc


def _first_changed_scale(
    before_path: Path, after_path: Path, page_index: int
) -> int | None:
    with fitz.open(before_path) as before, fitz.open(after_path) as after:
        for scale in (1, 2, 3):
            matrix = fitz.Matrix(scale, scale)
            a = before[page_index].get_pixmap(matrix=matrix, alpha=False)
            b = after[page_index].get_pixmap(matrix=matrix, alpha=False)
            if (a.width, a.height, a.n) != (
                b.width,
                b.height,
                b.n,
            ) or a.samples != b.samples:
                return scale
    return None


def _edit_page(
    input_path: Path,
    output_path: Path,
    page_index: int,
    candidates: Sequence[_Candidate],
    stream_indexes: Sequence[int],
) -> None:
    import pikepdf
    from pdf2zh.retain_text_forms import replace_text_forms

    remove_root = defaultdict(set)
    remove_forms = defaultdict(set)
    for candidate in candidates:
        target = remove_forms if isinstance(candidate.stream, str) else remove_root
        target[candidate.stream].add(candidate.instruction)
    with pikepdf.open(input_path) as pdf:
        page = pdf.pages[page_index]
        streams = _streams(page, pikepdf)
        if any(index < 0 or index >= len(streams) for index in stream_indexes):
            raise ValueError("source root stream prefix changed")
        for stream_index, instruction_indexes in remove_root.items():
            mono_stream_index = stream_indexes[stream_index]
            ops = _parse_stream(pdf, streams[mono_stream_index], pikepdf)
            if max(instruction_indexes) >= len(ops):
                raise ValueError("text operation index changed")
            kept = [op for i, op in enumerate(ops) if i not in instruction_indexes]
            metadata = {
                key: value
                for key, value in streams[mono_stream_index].items()
                if str(key) not in {"/Length", "/Filter", "/DecodeParms"}
            }
            streams[mono_stream_index] = pdf.make_stream(
                pikepdf.unparse_content_stream(kept), d=pikepdf.Dictionary(metadata)
            )
        form_replacements = {}
        for form_name, instruction_indexes in remove_forms.items():
            resources = page.get("/Resources", pikepdf.Dictionary())
            form = resources.get("/XObject", pikepdf.Dictionary()).get(form_name)
            if not isinstance(form, pikepdf.Stream):
                raise ValueError("source Form resource changed")
            ops = _parse_stream(pdf, form, pikepdf)
            if max(instruction_indexes) >= len(ops):
                raise ValueError("Form text operation index changed")
            kept = [op for i, op in enumerate(ops) if i not in instruction_indexes]
            metadata = {
                key: value
                for key, value in form.items()
                if str(key) not in {"/Length", "/Filter", "/DecodeParms"}
            }
            form_replacements[form_name] = pdf.make_stream(
                pikepdf.unparse_content_stream(kept), d=pikepdf.Dictionary(metadata)
            )
        if form_replacements:
            replace_text_forms(page, form_replacements)
        contents = page.get("/Contents")
        page["/Contents"] = (
            pikepdf.Array(streams)
            if isinstance(contents, pikepdf.Array)
            else streams[0]
        )
        pdf.save(output_path, compress_streams=True)


def cleanup_covered_source_text(
    source_pdf_path: str | os.PathLike[str],
    rendered_mono_path: str | os.PathLike[str],
    translated_items_by_page: Mapping[int, Sequence[Mapping[str, Any]]],
    cover_bboxes_by_page: Mapping[int, Sequence[Sequence[float]]],
    *,
    renderer_masks_attested: bool = False,
    bound_streams: dict[int, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Remove safe covered text-show operations; page keys are zero-based.

    Items use Retain's ``source_text``, ``lines`` and ``inline_math`` records;
    covers are the actual renderer cover rectangles in PyMuPDF page coordinates.
    ``renderer_masks_attested`` opts into exact tagged-show matching when the
    caller has bound submitted cover rectangles to successfully rendered items.
    If provided, ``bound_streams`` records the indexes of the output streams
    matched to the original page, even when no complete text show is removed.
    The source is read-only. Each staged page must retain all surviving glyph
    bounds and match the full-page rasters at 2x and 3x. At 1x, only small pixel
    changes along an attested mask edge are allowed.
    """
    import pikepdf

    source_path, mono_path = Path(source_pdf_path), Path(rendered_mono_path)
    report = {"removed": [], "changed_pages": [], "skipped_pages": {}}
    if source_path.resolve() == mono_path.resolve():
        return {**report, "error": "source_must_remain_read_only"}
    if not source_path.is_file() or not mono_path.is_file():
        return {**report, "error": "source_or_mono_missing"}

    work: Path | None = None
    try:
        fd, work_name = tempfile.mkstemp(
            prefix=f".{mono_path.name}.cleanup-", suffix=".pdf", dir=mono_path.parent
        )
        os.close(fd)
        work = Path(work_name)
        shutil.copy2(mono_path, work)
    except OSError as error:
        if work is not None:
            work.unlink(missing_ok=True)
        return {**report, "error": f"staging_failed:{type(error).__name__}"}
    try:
        with fitz.open(source_path) as source:
            for raw_index, items in translated_items_by_page.items():
                try:
                    index = int(raw_index)
                except (TypeError, ValueError):
                    report["skipped_pages"][str(raw_index)] = "invalid_page_index"
                    continue
                if index < 0 or index >= len(source):
                    report["skipped_pages"][str(index)] = "out_of_range"
                    continue
                try:
                    with (
                        fitz.open(work) as mono,
                        pikepdf.open(source_path) as src_pdf,
                        pikepdf.open(work) as mono_pdf,
                    ):
                        if len(mono) != len(source):
                            report["skipped_pages"][str(index)] = "page_count_mismatch"
                            continue
                        sp, mp = source[index], mono[index]
                        source_streams = _streams(src_pdf.pages[index], pikepdf)
                        mono_streams = _streams(mono_pdf.pages[index], pikepdf)
                        stream_indexes = _mono_source_stream_indexes(
                            source_streams, mono_streams
                        )
                        if stream_indexes is None:
                            report["skipped_pages"][
                                str(index)
                            ] = "source_stream_prefix_mismatch"
                            continue
                        if bound_streams is not None:
                            bound_streams[index] = stream_indexes
                        covers = [
                            _rect(box, fitz)
                            for box in cover_bboxes_by_page.get(index, ())
                        ]
                        covers = [box for box in covers if box is not None]
                        candidates = _candidates(
                            src_pdf,
                            index,
                            sp,
                            mp,
                            mono_pdf.pages[index],
                            source_streams,
                            items,
                            covers,
                            pikepdf,
                            renderer_masks_attested,
                        )
                        if not candidates:
                            report["skipped_pages"].setdefault(
                                str(index), "no_safe_candidates"
                            )
                            continue
                        expected = _trace_glyphs(mp)
                        removed = Counter(
                            glyph
                            for candidate in candidates
                            for glyph in candidate.glyphs
                        )
                        if any(expected[key] < count for key, count in removed.items()):
                            report["skipped_pages"][str(index)] = "trace_range_mismatch"
                            continue
                        expected.subtract(removed)
                        expected += Counter()  # discard zero entries
                    # Close the staging readers before replacing the file.
                    original_invariant = _invariant(work)
                    candidate_fd, candidate_name = tempfile.mkstemp(
                        prefix=f".{mono_path.name}.page-{index}-",
                        suffix=".pdf",
                        dir=mono_path.parent,
                    )
                    os.close(candidate_fd)
                    candidate_path = Path(candidate_name)
                    try:
                        _edit_page(
                            work, candidate_path, index, candidates, stream_indexes
                        )
                        if _invariant(candidate_path) != original_invariant:
                            report["skipped_pages"][
                                str(index)
                            ] = "boxes_links_or_outline_changed"
                            continue
                        with fitz.open(candidate_path) as after:
                            if _trace_glyphs(after[index]) != expected:
                                report["skipped_pages"][
                                    str(index)
                                ] = "protected_glyphs_or_bboxes_changed"
                                continue
                        if (
                            scale := _first_changed_scale(work, candidate_path, index)
                        ) is not None:
                            mask_edge_only = False
                            if scale == 1 and any(
                                candidate.attested for candidate in candidates
                            ):
                                from pdf2zh.retain_text_raster import (
                                    only_mask_edge_antialias,
                                )

                                mask_edge_only = only_mask_edge_antialias(
                                    work,
                                    candidate_path,
                                    index,
                                    sorted(
                                        {
                                            mask
                                            for candidate in candidates
                                            if candidate.attested
                                            for mask in candidate.mask_bboxes
                                        }
                                    ),
                                )
                            if not mask_edge_only:
                                report["skipped_pages"][
                                    str(index)
                                ] = f"page_pixels_changed_at_{scale}x"
                                continue
                        os.chmod(candidate_path, mono_path.stat().st_mode & 0o777)
                        os.replace(candidate_path, work)
                        report["changed_pages"].append(index)
                        report["removed"].extend(
                            {
                                "page_idx": index,
                                "text": item.text,
                                "bbox": [round(v, 4) for v in item.bbox],
                                "stream": item.stream,
                                "instruction": item.instruction,
                            }
                            for item in candidates
                        )
                    finally:
                        candidate_path.unlink(missing_ok=True)
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    OverflowError,
                    pikepdf.PdfError,
                ):
                    report["skipped_pages"][str(index)] = "page_cleanup_failed"
        if report["changed_pages"]:
            try:
                os.replace(work, mono_path)
            except OSError as error:
                report["removed"] = []
                report["changed_pages"] = []
                report["error"] = f"publish_failed:{type(error).__name__}"
        return report
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        pikepdf.PdfError,
    ) as error:
        report["removed"] = []
        report["changed_pages"] = []
        return {**report, "error": f"cleanup_failed:{type(error).__name__}"}
    finally:
        work.unlink(missing_ok=True)


__all__ = ["cleanup_covered_source_text"]
