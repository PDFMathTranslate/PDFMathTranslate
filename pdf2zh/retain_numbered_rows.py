"""Draw compact numbered lists inside their original row rectangles."""

from __future__ import annotations

import unicodedata

from pdf2zh.body_rows import (
    HAN_GAP_RESERVE_EM,
    MAX_BODY_GAP_EM,
    body_column_examples,
    body_ranges,
    can_break_body_line,
    is_han_gap,
    justification_limit,
    regular_body_rows,
)
from pdf2zh.numbered_rows import native_pdf_rows, numbered_ranges


def source_numbered_rows(page, items):
    plans = {}
    for item in items:
        if (
            item.get("layout_role") != "paragraph"
            or item.get("inline_math")
            or item.get("render_override")
            or not item.get("source_text", "").lstrip()[:1].isdigit()
        ):
            continue
        texts = [
            "".join(s.get("content", "") for s in l.get("spans", ()))
            for l in item.get("lines", ())
        ]
        if "".join("".join(t.split()) for t in texts) != "".join(
            item["source_text"].split()
        ):
            continue
        rows = native_pdf_rows(page, texts, item["bbox"][0])
        if rows:
            target = item.get("translated_text", "")
            ranges = numbered_ranges(rows, target)
            if ranges:
                plans[item["item_id"]] = [
                    (r, target[a:b]) for r, (a, b) in zip(rows, ranges)
                ]
    starts = [plan[0][0] for plan in plans.values()]
    for item in items:
        if (
            not starts
            or item.get("layout_role") != "heading"
            or item.get("render_override")
            or item.get("inline_math")
            or len(item.get("lines", ())) != 1
        ):
            continue
        left, _, _, bottom = item["bbox"]
        if not any(
            abs(first.left - left) <= 1 and 0 <= first.top - bottom <= first.size
            for first in starts
        ):
            continue
        target = item.get("translated_text", "").strip()
        if target and "\n" not in target:
            rows = native_pdf_rows(page, [item["source_text"]], left, heading=True)
            if rows:
                plans[item["item_id"]] = [(rows[0], target)]
    return plans


# In sparse mixed-script lines Typst's native justification can assign most
# of the space to just a few Han boundaries. Place individually measured
# shaped runs only when ordinary justification exhausts its spacing budget.
_SPARSE_ROW = """let pdfm_sparse(parts, style, target, ordinary, reserve, inset, fallback) = {
  let edge = box(width: 0pt, height: 0pt)
  let runs = parts.map(p => box(edge + style(p.first()) + edge))
  let slack = target - runs.map(r => measure(r).width).sum()
  if slack < 0pt { return fallback }
  let gaps = runs.len() - 1
  let han = parts.filter(p => p.last()).len()
  let gap = calc.min(ordinary, calc.max(0pt, slack / gaps))
  let extra = calc.min(reserve, calc.max(0pt, (slack - gap * gaps) / han))
  let x = -inset
  for (part, run) in parts.zip(runs) {
    if part.last() { x += extra }
    place(top + left, dx: x, run)
    x += measure(run).width + gap
  }
}"""


def _sparse_parts(text, escape):
    stops = [i for i in range(1, len(text)) if can_break_body_line(text, i)]
    if not any(is_han_gap(text[i - 1], text[i]) for i in stops):
        return None
    starts = [0, *stops]
    parts = []
    for a, b in zip(starts, [*stops, len(text)]):
        han = a > 0 and is_han_gap(text[a - 1], text[a])
        parts.append(f'("{escape(text[a:b])}", {str(han).lower()})')
    return "(" + ", ".join(parts) + ")"


def typst_rows(plan, original, escape):
    # Measure with the actual configured font. A long translation retains its
    # normal fitted block if even one item would extend beyond its source row.
    declarations, checks, placements = [], [], []
    needs_sparse = False
    for index, (row, text) in enumerate(plan):
        name = f"pdfm_item_{index}"
        text_style = (
            f'text(size: {row.size:.6f}pt, weight: "{row.weight}", lang: "zh", '
            f"top-edge: {row.baseline-row.top:.6f}pt, bottom-edge: {row.baseline-row.bottom:.6f}pt, "
        )
        content = f'{text_style}"{escape(text)}")'
        width = f"{row.right-row.left:.6f}pt"
        left = f"{row.left:.6f}pt"
        if row.justify:
            # Typst trims glyph side bearings at line edges. Measure the two
            # bearings with empty frames, then position the unmodified text.
            # A frame left inside the justified line would absorb spacing.
            text_var = f"{name}_text"
            declarations.append(f"let {text_var} = {content}")
            content = text_var
            edge = "box(width: 0pt, height: 0pt)"
            style = f"{name}_style"
            # Typst adds spacing at CJK/Latin boundaries at paragraph scope.
            # Suppress it only when the complete row otherwise exceeds its frame.
            declarations.extend(
                [
                    f"let {name}_tight = measure(box({edge} + {content} + {edge})).width > {width}",
                    f"let {style}(body) = if {name}_tight {{ text(cjk-latin-spacing: none, body) }} else {{ body }}",
                    f"let {name} = {style}(box({content}))",
                ]
            )
        else:
            declarations.append(f"let {name} = box({content})")
        natural = f"measure({name}).width"
        body = name
        if row.justify:
            inset, outset = f"{name}_left", f"{name}_right"
            declarations.extend(
                [
                    f"let {inset} = measure({style}(box({edge} + {content}))).width - {natural}",
                    f"let {outset} = measure({style}(box({content} + {edge}))).width - {natural}",
                ]
            )
            left += f" + {inset}"
            width += f" - {inset} - {outset}"
            allowance = justification_limit(text, row.size)
            measure = f"calc.min({width}, {natural} + {allowance:.6f}pt)"
            body = (
                f"{style}(block(width: {measure}, "
                f"par(justify: true, text(overhang: false, {content}) + linebreak(justify: true))))"
            )
            if parts := _sparse_parts(text, escape):
                needs_sparse = True
                full_width = f"{row.right-row.left:.6f}pt"
                native = f"{name}_native"
                declarations.append(f"let {native} = {body}")
                sparse = (
                    f"pdfm_sparse({parts}, t => {text_style}t), {full_width}, "
                    f"{row.size * MAX_BODY_GAP_EM:.6f}pt, {row.size * HAN_GAP_RESERVE_EM:.6f}pt, "
                    f"{inset}, {native})"
                )
                # The measured runs include full bearings, so their first glyph
                # starts at the source left edge without the native inset.
                body = (
                    f"if {natural} + {allowance:.6f}pt < {width} {{ "
                    f"block({sparse}) }} else {{ {native} }}"
                )
        checks.append(f"{natural} <= {width}")
        placements.append(f"place(top + left, dx: {left}, dy: {row.top:.6f}pt, {body})")
    if needs_sparse:
        declarations.insert(0, _SPARSE_ROW)
    return (
        "\n".join(declarations)
        + "\nif "
        + " and ".join(checks)
        + " {\n"
        + "\n".join(placements)
        + "\n} else {\n"
        + original.rstrip()
        + "\n}\n"
    )


def source_body_rows(page, items, font=None):
    plans = {}
    examples = (
        body_column_examples(page)
        if any(len(i.get("lines", ())) == 2 for i in items)
        else ()
    )
    for item in items:
        if (
            item.get("layout_role") != "paragraph"
            or item.get("inline_math")
            or item.get("render_override")
        ):
            continue
        lines = item.get("lines", ())
        boxes = [line.get("bbox") for line in lines]
        target = item.get("translated_text", "").strip()
        if not target or "\n" in target or not regular_body_rows(boxes, examples):
            continue
        texts = [
            "".join(s.get("content", "") for s in l.get("spans", ())) for l in lines
        ]
        rows = native_pdf_rows(page, texts, boxes[0][0], body_boxes=boxes)
        if not rows or any(
            abs(row.size - rows[0].size) > 0.25 or row.weight != rows[0].weight
            for row in rows
        ):
            continue
        ranges = None
        if font is not None and all(font.has_glyph(ord(c)) for c in set(target)):
            advances = font.char_lengths(target, fontsize=rows[0].size)
            ranges = body_ranges(rows, target, advances)
        if ranges is None:
            # Typst's shaping and punctuation trimming can still fit a block
            # that raw glyph advances reject. Its width check is authoritative.
            advances = [
                rows[0].size
                * (1 if unicodedata.east_asian_width(c) in ("W", "F") else 0.55)
                for c in target
            ]
            ranges = body_ranges(rows, target, advances)
        if ranges:
            plans[item["item_id"]] = [
                (r, target[a:b].strip()) for r, (a, b) in zip(rows, ranges)
            ]
    return plans
