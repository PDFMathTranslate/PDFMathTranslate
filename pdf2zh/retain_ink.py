"""Carry a uniformly colored source passage into its translated Typst block."""

import re
import unicodedata

import fitz


def _letters(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def _opaque_rgb(trace):
    color = trace.get("color")
    if (
        trace["type"] != 0
        or trace.get("opacity") != 1
        or trace.get("colorspace") != 3
        or not isinstance(color, (list, tuple))
        or len(color) != 3
    ):
        return None
    if not all(0 <= value <= 1 for value in color):
        return None
    # Translation blocks may paint an opaque white cover. Light source ink
    # from a dark panel needs a matching background before it can be reused.
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color
    ]
    luminance = sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), linear))
    if 1.05 / (luminance + 0.05) < 3:
        return None
    return "".join(f"{round(value * 255):02x}" for value in color)


def source_text_fills(page, items):
    traces = [
        (fitz.Rect(t["bbox"]), t, _opaque_rgb(t))
        for t in page.get_texttrace()
        if t["type"] != 3
    ]
    colored = [rect for rect, _, rgb in traces if rgb not in (None, "000000")]
    fills = {}
    for item in items:
        if not item.get("translated_text") or not item.get("bbox"):
            continue
        box = fitz.Rect(item["bbox"])
        if not any(box.intersects(rect) for rect in colored):
            continue
        colors, chars = set(), []
        for rect, trace, rgb in traces:
            if not box.intersects(rect):
                continue
            for code, _, _, bounds in trace["chars"]:
                x0, y0, x1, y1 = bounds
                if fitz.Point((x0 + x1) / 2, (y0 + y1) / 2) in box:
                    char = chr(code)
                    if not char.isspace():
                        colors.add(rgb)
                        chars.append(char)
        if (
            len(colors) == 1
            and None not in colors
            and "000000" not in colors
            and _letters("".join(chars)) == _letters(item["source_text"])
        ):
            fills[item["item_id"]] = colors.pop()
    return fills


def apply_text_fill(block, rgb):
    # Apply the style in the placement scope so adjacent Typst blocks retain
    # their own foreground and the original measurement code is untouched.
    pattern = r"(#context \{\n)([ \t]+)(?=place\(top \+ left,)"
    return re.sub(
        pattern,
        lambda m: f'{m[1]}{m[2]}set text(fill: rgb("{rgb}"))\n{m[2]}',
        block,
        count=1,
    )
