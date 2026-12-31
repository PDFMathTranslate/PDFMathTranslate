"""Identify explicitly numbered, single-row source items and their translated ranges."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

_MARK = re.compile(r"(?<![\w.])([0-9]{1,3})[.．)、](?![0-9])(?=[ \t]|[^\x00-\x7f])")


@dataclass(frozen=True)
class NumberedRow:
    text: str
    left: float
    top: float
    right: float
    bottom: float
    baseline: float
    size: float
    weight: str = "regular"
    justify: bool = False


def numbered_ranges(rows, translated):
    if len(rows) < 2:
        return None
    numbers = []
    previous = None
    for row in rows:
        marker = _MARK.match(row.text)
        if (
            marker is None
            or not row.text[marker.end() :].strip()
            or not all(
                map(
                    math.isfinite,
                    (row.left, row.top, row.right, row.bottom, row.baseline, row.size),
                )
            )
            or not (
                row.right > row.left
                and row.top < row.baseline <= row.bottom
                and row.size > 0
            )
            or abs(row.left - rows[0].left) > 1
            or abs(row.size - rows[0].size) > 0.25
            or (previous and row.top < previous.bottom - 0.25)
        ):
            return None
        numbers.append(int(marker[1]))
        previous = row
    if numbers != list(range(numbers[0], numbers[0] + len(rows))):
        return None
    marks = list(_MARK.finditer(translated))
    if [int(m[1]) for m in marks] != numbers or translated[: marks[0].start()].strip():
        return None
    result = []
    for m, end in zip(marks, [*(n.start() for n in marks[1:]), len(translated)]):
        while end > m.end() and translated[end - 1].isspace():
            end -= 1
        if not translated[m.end() : end].strip():
            return None
        result.append((m.start(), end))
    return result


def native_pdf_rows(page, line_texts, first_x, *, heading=False, body_boxes=None):
    """Match source rows to native origins and check their actual ink areas."""
    import fitz

    def compact(text):
        return "".join(text.split())

    wanted = [compact(text) for text in line_texts]
    if body_boxes is not None and len(body_boxes) != len(wanted):
        return None
    if heading and len(wanted) != 1:
        return None
    if (
        body_boxes is None
        and not heading
        and (len(wanted) < 2 or not all(_MARK.match(t.strip()) for t in line_texts))
    ):
        return None
    lines = [
        l for b in page.get_text("dict", flags=0)["blocks"] for l in b.get("lines", ())
    ]
    rows, matched = [], set()
    for n, text in enumerate(wanted):
        box = body_boxes[n] if body_boxes is not None else None
        hits = [
            (i, l)
            for i, l in enumerate(lines)
            if abs(l["bbox"][0] - (box[0] if box else first_x)) <= 1
            and (box is None or abs(l["bbox"][1] - box[1]) <= (box[3] - box[1]) / 2)
            and compact("".join(s["text"] for s in l["spans"])) == text
        ]
        if len(hits) != 1:
            return None
        i, line = hits[0]
        spans = line["spans"]
        if (
            not spans
            or tuple(line["dir"]) != (1, 0)
            or line["wmode"]
            or any(
                abs(s["size"] - spans[0]["size"]) > 0.25
                or abs(s["origin"][1] - spans[0]["origin"][1]) > 0.25
                or (s["font"], s["color"], s["flags"])
                != (spans[0]["font"], spans[0]["color"], spans[0]["flags"])
                for s in spans
            )
        ):
            return None
        if body_boxes is not None and (
            (spans[0]["color"] & 0xFFFFFF) != 0 or spans[0]["flags"] & (1 | 2 | 8)
        ):
            return None
        font_name = spans[0]["font"].casefold()
        bold = spans[0]["flags"] & 16 or "bold" in font_name or font_name.endswith(".b")
        rows.append(
            NumberedRow(
                "".join(s["text"] for s in spans).strip(),
                *line["bbox"],
                spans[0]["origin"][1],
                spans[0]["size"],
                "bold" if bold else "regular",
                body_boxes is not None,
            )
        )
        matched.add(i)
    rects = [fitz.Rect(r.left, r.top, r.right, r.bottom) for r in rows]
    obstacles = [
        fitz.Rect(line["bbox"]) for i, line in enumerate(lines) if i not in matched
    ]
    obstacles.extend(fitz.Rect(im["bbox"]) for im in page.get_image_info())
    first_text = min(
        (
            t["seqno"]
            for t in page.get_texttrace()
            if any(r.intersects(fitz.Rect(t["bbox"])) for r in rects)
        ),
        default=-1,
    )
    panels = []
    for drawing in page.get_drawings():
        area = drawing["rect"]
        fill = drawing.get("fill")
        # Publishers sometimes build an opaque panel from several identical
        # fills. Only discard geometries painted before the native text whose
        # entire paint matches the already established enclosing background.
        if (
            drawing["seqno"] < first_text
            and fill is not None
            and drawing.get("fill_opacity") == 1
            and (
                drawing["type"] == "f"
                or (drawing.get("color") == fill and drawing.get("stroke_opacity") == 1)
            )
        ):
            if (
                len(drawing["items"]) == 1
                and drawing["items"][0][0] == "re"
                and all(area.contains(r) for r in rects)
            ):
                panels.append((area + (-0.01, -0.01, 0.01, 0.01), fill))
                continue
            if any(color == fill and panel.contains(area) for panel, color in panels):
                continue
        width = (drawing.get("width") or 0) / 2
        obstacles.append(area + (-width, -width, width, width))
    if any(r.intersects(obstacle) for r in rects for obstacle in obstacles):
        return None
    return rows
