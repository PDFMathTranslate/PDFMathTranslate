"""Align complete translated prose blocks using baselines from the compiled overlay."""

from __future__ import annotations

import re
import unicodedata

import fitz

from pdf2zh.retain_flow_anchor import (
    _matches_source_line,
    _overlaps,
    _source_line_boxes,
    _valid_bbox,
)

_PLACEMENT = re.compile(
    r"^(\s*place\(top \+ left, dx: [-.\deE+]+pt, dy: )([-.\deE+]+)(pt, (\w+_body)\)\s*)$"
)


def _text(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def _lines(page, *, flags=0):
    result = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if spans and tuple(line["dir"]) == (1, 0) and not line["wmode"]:
                result.append(
                    (
                        line["bbox"],
                        spans[0]["origin"][1],
                        _text("".join(s["text"] for s in spans)),
                    )
                )
    return result


def source_anchors(page, items, *, numbered_plans=None):
    numbered_plans = numbered_plans or {}
    lines = _lines(page)
    anchors = {}
    for item in items:
        if (
            (
                item.get("layout_role") != "paragraph"
                and item.get("item_id") not in numbered_plans
            )
            or item.get("inline_math")
            or item.get("render_override")
            or not _valid_bbox(item.get("bbox"))
        ):
            continue
        boxes = _source_line_boxes(item)
        target = _text(item.get("translated_text", ""))
        if not boxes or not target:
            continue
        if plan := numbered_plans.get(item["item_id"]):
            # The plan already matched all physical source lines by text and
            # box. A normalized paragraph may have joined its first broken word.
            anchors[item["item_id"]] = (
                item["bbox"],
                plan[0][0].baseline,
                boxes,
                target,
            )
            continue
        source = _text(item.get("source_text", ""))
        found = [
            y
            for box, y, text in lines
            if source.startswith(text) and _matches_source_line(box, boxes[:1])
        ]
        if len(found) == 1:
            anchors[item["item_id"]] = (item["bbox"], found[0], boxes, target)
    return anchors


def _unique_run(lines, bounds, target):
    """Require complete, unique extracted text at the original column position."""
    matches = []
    for start, (box, _, text) in enumerate(lines):
        if (
            not target.startswith(text)
            or abs(box[1] - bounds[1]) > box[3] - box[1]
            or box[0] < bounds[0] - 1
            or box[2] > bounds[2] + 1
        ):
            continue
        remaining = target
        for end in range(start, len(lines)):
            box, _, part = lines[end]
            if (
                not remaining.startswith(part)
                or box[0] < bounds[0] - 1
                or box[2] > bounds[2] + 1
            ):
                break
            remaining = remaining[len(part) :]
            if not remaining:
                matches.append((start, end + 1))
                break
    return matches[0] if len(matches) == 1 else None


def _shift(lines, anchor, obstacles, reserved, page_rect):
    bounds, baseline, own_boxes, target = anchor
    run = _unique_run(lines, bounds, target)
    if run is None:
        return None
    start, end = run
    delta = baseline - lines[start][1]
    first = lines[start][0]
    if not 0.01 < abs(delta) <= (first[3] - first[1]) / 2:
        return None
    boxes = [line[0] for line in lines[start:end]]
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
    # Different fonts can extend above the source line at the same baseline.
    # Both the newly occupied band and any pre-existing overhang must be clear.
    if top + delta < page_rect.y0 or bottom + delta > page_rect.y1:
        return None
    swept = (left, min(top, top + delta), right, max(bottom, bottom + delta))
    if any(
        _overlaps(swept, box) and not _matches_source_line(box, own_boxes)
        for box in obstacles
    ):
        return None
    if any(_overlaps(swept, box) for box in reserved):
        return None
    if any(
        _overlaps(swept, line[0])
        for i, line in enumerate(lines)
        if not start <= i < end
    ):
        return None
    reserved.append(swept)
    return delta


def install_baseline_pass(
    compiler,
    variables,
    anchors,
    obstacles,
    render_blocks,
    *,
    numbered_lists=None,
    escape_string=None,
):
    compile_once = compiler._run_typst_compile

    def compile_aligned(**kwargs):
        compile_once(**kwargs)
        if kwargs["phase"] not in {"overlay_page", "overlay_book"} or not variables:
            return
        if not hasattr(fitz, "TEXT_ACCURATE_BBOXES") or not hasattr(
            fitz.Page, "cluster_drawings"
        ):
            return
        typ_path = kwargs["typ_path"]
        source = typ_path.read_text(encoding="utf-8")
        sections = source.split("\n#pagebreak()\n")
        changes = []
        lists = []
        with fitz.open(kwargs["pdf_path"]) as overlay:
            if len(overlay) != len(sections):
                return
            for index, section in enumerate(sections):
                rows = section.splitlines(keepends=True)
                placements = [
                    (n, m)
                    for n, row in enumerate(rows)
                    if (m := _PLACEMENT.fullmatch(row)) and m[4] in variables
                ]
                if not placements:
                    continue
                page_view = overlay[index]
                lines = _lines(page_view, flags=fitz.TEXT_ACCURATE_BBOXES)
                artwork = [image["bbox"] for image in page_view.get_image_info()]
                artwork.extend(
                    (r.x0, r.y0, r.x1, r.y1) for r in page_view.cluster_drawings()
                )
                reserved = artwork
                for n, placement in placements:
                    page, item_id = variables[placement[4]]
                    plan = (numbered_lists or {}).get(page, {}).get(item_id)
                    if plan:
                        from pdf2zh.retain_numbered_rows import typst_rows

                        anchor = anchors[page][item_id]
                        run = _unique_run(lines, anchor[0], anchor[3])
                        if run:
                            other_ink = [
                                line[0]
                                for j, line in enumerate(lines)
                                if not run[0] <= j < run[1]
                            ]
                            rects = [
                                (r.left, r.top, r.right, r.bottom) for r, _ in plan
                            ]
                            if not any(
                                _overlaps(b, other)
                                for b in rects
                                for other in (*reserved, *other_ink)
                            ):
                                rows[n] = typst_rows(plan, rows[n], escape_string)
                                lists.append((index, page, item_id, plan))
                                reserved.extend(rects)
                                continue
                    delta = _shift(
                        lines,
                        anchors[page][item_id],
                        obstacles.get(page, ()),
                        reserved,
                        page_view.rect,
                    )
                    if delta is None:
                        continue
                    rows[n] = (
                        f"{placement[1]}{float(placement[2]) + delta:.6f}{placement[3]}"
                    )
                    changes.append((page, item_id, delta))
                sections[index] = "".join(rows)
        if lists or changes:
            typ_path.write_text("\n#pagebreak()\n".join(sections), encoding="utf-8")
            compile_once(**kwargs)
            for page, item_id, delta in changes:
                box = render_blocks[page][item_id]["content_bbox"]
                box[1] += delta
                box[3] += delta

            if lists:
                with fitz.open(kwargs["pdf_path"]) as final:
                    for index, page, item_id, plan in lists:
                        actual = _lines(final[index])
                        if all(
                            any(
                                t == _text(text)
                                and abs(y - r.baseline) < 0.05
                                and abs(b[0] - r.left) < 0.05
                                for b, y, t in actual
                            )
                            for r, text in plan
                        ):
                            meta = render_blocks[page][item_id]
                            meta.update(
                                content_bbox=list(anchors[page][item_id][0]),
                                requested_font_pt=plan[0][0].size,
                                minimum_font_pt=plan[0][0].size,
                            )

    compiler._run_typst_compile = compile_aligned
