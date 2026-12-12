"""Preserve native inline formula glyphs as vector assets, without OCR guessing."""

import re
from statistics import median
import fitz

MATH_FONT = re.compile(
    r"^(?:[A-Z]{6}\+)?(?:CM(?:MI|SY|EX)|MS[ABM]|.*Math|STIX.*(?:Symbol|Size)|Symbol)",
    re.I,
)


def protect_block_math(block, page_index, block_index=0):
    lines = block["lines"]
    spans = [(i, j, s) for i, l in enumerate(lines) for j, s in enumerate(l["spans"])]
    sizes = [s["size"] for _, _, s in spans if not MATH_FONT.search(s.get("font", ""))]
    normal = median(sizes) if sizes else 10
    math = {
        (i, j)
        for i, j, s in spans
        if MATH_FONT.search(s.get("font", ""))
        or (
            re.match(r"^(?:[A-Z]{6}\+)?CMR", s.get("font", ""), re.I)
            and re.fullmatch(r"[\d\s.,()+−=/*-]+", s["text"]) is not None
        )
        or (
            s["size"] < normal * 0.82
            and re.fullmatch(r"\s*\d+\s*", s["text"]) is not None
        )
    }
    # A plain-font subscript such as "model" belongs to the preceding d glyph.
    for i, j, s in spans:
        if j and (i, j - 1) in math and s["size"] < normal * 0.82:
            math.add((i, j))
    groups = []
    for i, j, s in spans:
        if (i, j) not in math:
            continue
        rect = fitz.Rect(s["bbox"])
        nearby = []
        for g in groups:
            a = fitz.Rect(g["bbox"])
            xgap = max(0, a.x0 - rect.x1, rect.x0 - a.x1)
            ygap = max(0, a.y0 - rect.y1, rect.y0 - a.y1)
            if xgap < 5 and ygap < 2:
                nearby.append(g)
        if nearby:
            g = nearby[0]
            g["bbox"] = list(fitz.Rect(g["bbox"]) | rect)
            g["members"].append((i, j))
            g["text"] += s["text"]
            for extra in nearby[1:]:
                g["bbox"] = list(fitz.Rect(g["bbox"]) | fitz.Rect(extra["bbox"]))
                g["members"] += extra["members"]
                g["text"] += extra["text"]
                groups.remove(extra)
        else:
            groups.append({"bbox": list(rect), "members": [(i, j)], "text": s["text"]})
    member_map = {}
    for number, g in enumerate(groups, 100 + block_index * 1000):
        g["token"] = f"{{v{number}}}"
        g["page_idx"] = page_index
        g["height_em"] = min(2.2, max(0.5, fitz.Rect(g["bbox"]).height / normal))
        members = [(i, j, s) for i, j, s in spans if (i, j) in g["members"]]
        small_digits = all(
            s["size"] < normal * 0.82
            and re.fullmatch(r"\s*\d+\s*", s["text"]) is not None
            for i, j, s in members
        )
        shifts = []
        for i, j, s in members:
            baseline = [
                a["origin"][1]
                for a in lines[i]["spans"]
                if a.get("origin")
                and a["size"] >= normal * 0.82
                and not MATH_FONT.search(a.get("font", ""))
            ]
            if baseline and s.get("origin"):
                shifts.append(s["origin"][1] - median(baseline))
        # Superscripts and subscripts both use small fonts. Only the original
        # baseline tells whether a chemical digit goes above or below prose.
        g["subscript"] = bool(
            small_digits
            and len(shifts) == len(members)
            and all(shift > normal * 0.08 for shift in shifts)
        )
        g["superscript"] = small_digits and not g["subscript"]
        for key in g["members"]:
            member_map[key] = g
    emitted = set()
    rebuilt = []
    for i, line in enumerate(lines):
        chunks = []
        for j, s in enumerate(line["spans"]):
            g = member_map.get((i, j))
            if g is None:
                chunks.append(s["text"])
            elif g["token"] not in emitted:
                chunks.append(" " + g["token"] + " ")
                emitted.add(g["token"])
        rebuilt.append("".join(chunks))
    # Keep item-local tokens unique even when line blocks are merged later.
    return rebuilt, [{k: v for k, v in g.items() if k != "members"} for g in groups]


def export_math_svg(page, rect, path):
    rect = fitz.Rect(rect) & page.rect
    if rect.is_empty:
        raise ValueError("公式区域为空")
    with fitz.open() as fragment:
        fragment.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        crop = fragment[0]
        bounds = crop.rect
        # Remove invisible neighbouring content before SVG export; otherwise
        # each tiny formula embeds the entire paper page and slows Typst down.
        outside = [
            fitz.Rect(0, 0, bounds.width, rect.y0),
            fitz.Rect(0, rect.y1, bounds.width, bounds.height),
            fitz.Rect(0, rect.y0, rect.x0, rect.y1),
            fitz.Rect(rect.x1, rect.y0, bounds.width, rect.y1),
        ]
        for area in outside:
            if not area.is_empty:
                crop.add_redact_annot(area, fill=False)
        crop.apply_redactions(images=1, graphics=1, text=0)
        offset = crop.cropbox_position
        crop.set_cropbox(
            fitz.Rect(
                rect.x0 + offset.x,
                rect.y0 + offset.y,
                rect.x1 + offset.x,
                rect.y1 + offset.y,
            )
        )
        path.write_text(crop.get_svg_image(text_as_path=True))
