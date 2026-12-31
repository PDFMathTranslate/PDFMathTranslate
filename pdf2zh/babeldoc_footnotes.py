"""Restore source rules at stationary footnotes and framed front-page titles."""

import logging
import re

import fitz

_LOG = logging.getLogger(__name__)
_MARKER = re.compile(r"(?:\d{1,3}|[*†‡§])\Z")


def _markers(page):
    markers = []
    bottom = fitz.Rect(0, page.rect.height / 2, page.rect.width, page.rect.height)
    for block in page.get_text("dict", flags=0, clip=bottom)["blocks"]:
        for line in block.get("lines", ()):
            spans = line["spans"]
            if len(spans) < 2 or line["dir"] != (1, 0):
                continue
            marker, body = spans[:2]
            if (
                _MARKER.fullmatch(marker["text"].strip())
                and marker["size"] < 0.9 * body["size"]
                and marker["origin"][1] < body["origin"][1]
            ):
                markers.append((marker["text"].strip(), fitz.Point(marker["origin"])))
    return markers


def _centered_lines(page):
    header = fitz.Rect(0, 0, page.rect.width, page.rect.height * 0.45)
    result = []
    for block in page.get_text("dict", flags=0, clip=header)["blocks"]:
        for line in block.get("lines", ()):
            spans = line["spans"]
            if not spans or line["dir"] != (1, 0):
                continue
            box = fitz.Rect(line["bbox"])
            x = (box.x0 + box.x1) / 2
            if (
                min(s["size"] for s in spans) >= 12
                and abs(x - page.rect.width / 2) <= 4
            ):
                result.append((box, spans[0]["origin"][1]))
    return result


def _title_frame_rules(original, translated, drawings):
    """Find matching top/bottom rules enclosing a stationary centered title."""
    if original.number != 0:
        return set()
    targets = _centered_lines(translated)
    bars = []
    for path in drawings:
        if len(path["items"]) != 1 or path.get("layer"):
            continue
        rect = path["rect"]
        if rect.width < original.rect.width * 0.45 or rect.height > 6:
            continue
        stroked = (
            path["type"] == "s"
            and path["items"][0][0] == "l"
            and rect.height == 0
            and path["color"] == (0, 0, 0)
            and path["stroke_opacity"] == 1
        )
        filled = (
            path["type"] == "f"
            and path["items"][0][0] == "re"
            and path["fill"] == (0, 0, 0)
            and path["fill_opacity"] == 1
        )
        if stroked or filled:
            bars.append(rect)
    eligible = set()
    for box, baseline in _centered_lines(original):
        if not any(abs(baseline - y) <= 3 for _, y in targets):
            continue
        rails = [r for r in bars if r.x0 <= box.x0 and r.x1 >= box.x1]
        for top in rails:
            if not 0 <= box.y0 - top.y1 <= 32:
                continue
            for bottom in rails:
                if (
                    0 <= bottom.y0 - box.y1 <= 32
                    and max(abs(top.x0 - bottom.x0), abs(top.x1 - bottom.x1)) <= 1
                ):
                    eligible.update((tuple(top), tuple(bottom)))
    return eligible


def _candidate_rules(original, translated):
    if (
        original.rotation
        or translated.rotation
        or original.rect != translated.rect
        or original.cropbox != translated.cropbox
    ):
        return
    markers = _markers(original)
    translated_markers = _markers(translated) if markers else []
    fixed = [
        point
        for mark, point in markers
        if any(
            other == mark and abs(point - position) <= 4
            for other, position in translated_markers
        )
    ]
    if not fixed and original.number != 0:
        return
    drawings = original.get_drawings()
    title_rules = _title_frame_rules(original, translated, drawings)
    for path in drawings:
        if (
            path["type"] != "s"
            or len(path["items"]) != 1
            or path["items"][0][0] != "l"
            or path["color"] != (0, 0, 0)
            or path["stroke_opacity"] != 1
            or path.get("layer")
            or any(path["lineCap"])
            or path["dashes"] != "[] 0"
            or not 0 < path["width"] <= 2
        ):
            continue
        _, start, end = path["items"][0]
        left = min(start.x, end.x)
        at_footnote = any(
            0 <= p.x - left <= 24 and 1 <= p.y - start.y <= 12 for p in fixed
        )
        if (
            start.y != end.y
            or abs(end.x - start.x) < 40
            or not (at_footnote or tuple(path["rect"]) in title_rules)
        ):
            continue
        pad = path["width"] / 2 + 1
        clip = path["rect"] + (-pad, -pad, pad, pad)
        yield start, end, path["width"], clip


def restore_footnote_separators(source_path, translated, pages):
    staged = None
    accepted = False
    try:
        with fitz.open(source_path) as source:
            if (
                len(source) != len(translated)
                or source.get_ocgs()
                or translated.get_ocgs()
            ):
                return None
            for item in pages:
                i = item.page_number
                for start, end, width, clip in _candidate_rules(
                    source[i], translated[i]
                ):

                    def ink(page, scale):
                        return page.get_pixmap(
                            matrix=fitz.Matrix(scale, scale), clip=clip, annots=False
                        ).digest

                    expected = [ink(source[i], k) for k in (1, 2, 3)]
                    if all(
                        ink(translated[i], k) == digest
                        for k, digest in enumerate(expected, 1)
                    ):
                        continue
                    if staged is None:
                        staged = fitz.open(stream=translated.tobytes(), filetype="pdf")
                    page = staged[i]
                    _, contents = staged.xref_get_key(page.xref, "Contents")
                    page.draw_line(start, end, width=width, color=(0,))
                    if all(
                        ink(page, k) == digest for k, digest in enumerate(expected, 1)
                    ):
                        accepted = True
                    else:
                        staged.xref_set_key(page.xref, "Contents", contents)
            if accepted:
                result, staged = staged, None
                return result
    except (ValueError, RuntimeError) as error:
        _LOG.debug("Keeping existing footnote rendering: %s", error)
    finally:
        if staged is not None:
            staged.close()
    return None
