"""Evidence-bounded geometry for centered one-line RetainPDF titles."""

from __future__ import annotations

import math
import os
import unicodedata

TITLE_CENTER_TOLERANCE_PT = 3.0
TITLE_PAGE_INSET_PT = 36.0
TITLE_CLEARANCE_PT = 1.5
TITLE_INK_ASCENT_EM = 0.90
TITLE_INK_DESCENT_EM = 0.16
TITLE_BASELINE_OFFSET_EM = 0.875
TITLE_CONTENT_HEIGHT_EM = 1.35


def _valid_bbox(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in box
        )
        and box[2] > box[0]
        and box[3] > box[1]
    )


def _same_source_line(span, item):
    source_text = " ".join(str(item.get("source_text", "")).split())
    span_text = " ".join(str(span.get("text", "")).split())
    if not source_text or span_text != source_text:
        return False
    item_bbox = item.get("bbox")
    span_bbox = span.get("bbox")
    if not (_valid_bbox(item_bbox) and _valid_bbox(span_bbox)):
        return True
    return all(abs(float(a) - float(b)) <= 1.5 for a, b in zip(item_bbox, span_bbox))


def find_source_title_baseline(page, item):
    """Return the actual source span baseline for a title, if it can be matched."""
    if item.get("layout_role") != "title" or not _valid_bbox(item.get("bbox")):
        return None
    try:
        import fitz

        blocks = page.get_text("dict", flags=0, clip=fitz.Rect(item["bbox"])).get(
            "blocks", []
        )
    except (RuntimeError, ValueError, AttributeError, TypeError):
        return None
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if _same_source_line(span, item):
                    origin = span.get("origin")
                    if isinstance(origin, (list, tuple)) and len(origin) == 2:
                        value = float(origin[1])
                        return value if math.isfinite(value) else None
    return None


def _fallback_text_width(text, font_size_pt):
    """Conservative width estimate when the renderer font is unavailable."""
    em = 0.0
    for char in text:
        category = unicodedata.east_asian_width(char)
        if category in {"F", "W"}:
            em += 1.0
        elif char.isspace():
            em += 0.30
        elif unicodedata.category(char).startswith("P"):
            em += 0.55
        else:
            em += 0.58
    return em * font_size_pt


def _text_width(text, font_size_pt, font_path=None):
    font_path = font_path or os.environ.get("RETAIN_PDF_FONT_PATH")
    if font_path:
        try:
            import fitz

            return float(
                fitz.Font(fontfile=font_path).text_length(text, fontsize=font_size_pt)
            )
        except (OSError, RuntimeError, ValueError):
            pass
    return _fallback_text_width(text, font_size_pt)


def _overlaps(left, top, right, bottom, box):
    return box[0] < right and box[2] > left and box[1] < bottom and box[3] > top


def centered_title_content_bbox(
    payload,
    *,
    obstacles,
    page_width,
    page_height,
    source_baseline_pt,
    font_path=None,
):
    """Compute a safe single-line title box while preserving source size and baseline.

    The visual title is measured with the same bundled CJK font used by the
    renderer. Its left edge is placed from that width, so a left-aligned final
    paragraph remains centered even though the content box includes a small
    right-side fitting allowance.
    """
    item = payload.get("item", {})
    source_bbox = item.get("bbox")
    inner_bbox = payload.get("inner_bbox")
    if (
        item.get("layout_role") != "title"
        or not _valid_bbox(source_bbox)
        or not _valid_bbox(inner_bbox)
        or item.get("render_override")
        or page_width is None
        or page_height is None
    ):
        return None

    lines = item.get("lines")
    if lines is None:
        lines = item.get("source_nodes")
    if not isinstance(lines, list) or len(lines) != 1:
        return None
    text = str(
        payload.get("translated_text") or item.get("translated_text") or ""
    ).strip()
    if not text or "\n" in text or "\r" in text or item.get("inline_math"):
        return None

    try:
        width, height = float(page_width), float(page_height)
        source_size = float(item.get("source_font_size_pt") or 0)
        baseline = float(source_baseline_pt)
    except (TypeError, ValueError):
        return None
    if (
        not all(
            math.isfinite(value) for value in (width, height, source_size, baseline)
        )
        or width <= 0
        or height <= 0
        or source_size < 9
        or baseline <= 0
        or baseline >= height
    ):
        return None

    x0, y0, x1, y1 = map(float, source_bbox)
    center = (x0 + x1) / 2.0
    if (
        abs(center - width / 2.0) > TITLE_CENTER_TOLERANCE_PT
        or x0 < 0
        or x1 > width
        or y0 < 36
        or y1 > height - 36
    ):
        return None

    text_width = _text_width(text, source_size, font_path)
    if not math.isfinite(text_width) or text_width <= 0:
        return None
    text_left = center - text_width / 2.0
    text_right = center + text_width / 2.0
    clear_left, clear_top, clear_right, clear_bottom = (
        text_left - TITLE_CLEARANCE_PT,
        baseline - TITLE_INK_ASCENT_EM * source_size - TITLE_CLEARANCE_PT,
        text_right + TITLE_CLEARANCE_PT,
        baseline + TITLE_INK_DESCENT_EM * source_size + TITLE_CLEARANCE_PT,
    )
    if (
        clear_left < TITLE_PAGE_INSET_PT
        or clear_right > width - TITLE_PAGE_INSET_PT
        or clear_top < 0
        or clear_bottom > height
    ):
        return None

    for obstacle in obstacles or ():
        if not _valid_bbox(obstacle):
            continue
        box = tuple(map(float, obstacle))
        # The original title ink is erased by its unchanged cover rectangle.
        if (
            box[0] >= x0 - 1.5
            and box[1] >= y0 - 1.5
            and box[2] <= x1 + 1.5
            and box[3] <= y1 + 1.5
        ):
            continue
        if _overlaps(clear_left, clear_top, clear_right, clear_bottom, box):
            return None

    # In the adapted Typst paragraph, a one-line CJK baseline sits about
    # 0.875em below the placed block top. Anchor that measured baseline back
    # to the source span instead of letting the translated block start at the
    # source bbox's upper edge.
    content_top = baseline - TITLE_BASELINE_OFFSET_EM * source_size
    content_bottom = content_top + TITLE_CONTENT_HEIGHT_EM * source_size
    # Typst's final line is left-aligned. Keep the measured text itself centered
    # and allow a small extra width only after its right edge to avoid a wrap.
    content_right = text_right + 2.0
    if content_bottom > height - TITLE_PAGE_INSET_PT:
        return None
    return [text_left, content_top, content_right, content_bottom]


def expand_centered_title_content_boxes(
    payloads,
    *,
    obstacles,
    page_width,
    page_height,
    source_baselines,
    font_path=None,
):
    """Apply safe title geometry to payload copies; keep source covers unchanged."""
    applied = []
    baselines = source_baselines or {}
    for payload in payloads:
        item = payload.get("item", {})
        item_id = str(item.get("item_id", ""))
        baseline = baselines.get(item_id)
        if baseline is None:
            continue
        content_bbox = centered_title_content_bbox(
            payload,
            obstacles=obstacles,
            page_width=page_width,
            page_height=page_height,
            source_baseline_pt=baseline,
            font_path=font_path,
        )
        if content_bbox is None:
            continue
        # The render-only copy carries its box override into emit.py without
        # changing the frozen source item/spec used for provenance and caching.
        payload["item"] = {
            **item,
            "render_override": {"content_bbox": content_bbox},
        }
        payload["inner_bbox"] = content_bbox
        applied.append(item_id)
    return applied
