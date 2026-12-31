"""Local text extraction/translation bridge to the pinned RetainPDF renderer.

This is deliberately a render-only integration, not RetainPDF's cloud OCR or
JSON-output translation pipeline. The normal project translator stays in use.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
from collections import Counter
from string import Template
import subprocess
import time
from urllib.parse import urlsplit
from threading import RLock, Event
from pdf2zh.orcid_byline import linked_author_pair
from pdf2zh.retain_math import protect_block_math
from pdf2zh.retain_quality import (
    atomic_json,
    digest,
    translate_checked,
    validate_cached_translation,
    refresh_translation_warnings,
    VERSION as QUALITY_VERSION,
    CACHE_NAMESPACE as QUALITY_CACHE_NAMESPACE,
    TRUSTED_TERMS,
    _STANDALONE_LINK,
    prepare_translation_source,
    translate_direct,
)
from pdf2zh.retain_direct import write_direct_export

PARSER_VERSION = "local-layout-audit-14"
# This value deliberately stays stable across audit-only revisions so current
# validators can recheck and safely reuse paragraph translations.
RETAIN_TRANSLATION_CACHE_BRIDGE = "retain-quality-audit-10"
DIRECT_TRANSLATION_CACHE_NAMESPACE = "retain-direct-translation-v1"
# Layout changes invalidate parser manifests without invalidating checked
# translations: the latter are keyed by exact source text/math and inference.
LAYOUT_CACHE_VERSION = "local-layout-audit-29-peer-indents"
from pdf2zh.retain_audit import (
    source_node,
    build_ledger,
    link_continuations,
    _page_has_large_background_image,
    _renderer_mask_bbox,
    area as _rect_area,
)

_LAYOUT_LOCK = RLock()
_DOCUMENT_LOCK = RLock()

import fitz
from pdf2zh.retain_paths import managed_ollama_host, read_model_process_id, work_root
from pdf2zh.retain_geometry import (
    choose_rotation_work_pages,
    make_rotation_work_copy,
    rotation_work_document_copy,
)


def runtime_paths():
    # An isolated checkout can reuse installed renderer assets while the
    # subprocess still executes this checkout's retain_worker.py and audit.
    work = work_root()
    return (
        work / "retain-pdf-en",
        work / "retain-runtime/.venv/bin/python",
        work / "retain-runtime/bin/typst",
    )


class _ProgressReporter:
    """Bridge detailed Retain events to the long-standing ``progress(float)`` API."""

    def __init__(self, callback=None):
        self.callback = callback
        self.value = 0.0
        self.pages = 0
        self.cache_hits = 0
        self.pages_completed = 0
        self.failed_blocks = 0
        self.last_stage = None

    def __bool__(self):
        return self.callback is not None

    def __call__(self, value):
        self.value = float(value)
        if self.callback is not None:
            self.callback(self.value)

    def detail(self, **kwargs):
        detail = getattr(self.callback, "detail", None)
        if callable(detail):
            detail(**kwargs)

    def event(
        self,
        stage,
        *,
        completed=0,
        total=0,
        page=None,
        pages=None,
        message="",
        legacy_value=None,
        cache_hits=None,
        pages_completed=None,
        failed_blocks=None,
        paragraph_id=None,
        **extra,
    ):
        if cache_hits is not None:
            self.cache_hits = int(cache_hits)
        if pages_completed is not None:
            self.pages_completed = int(pages_completed)
        if failed_blocks is not None:
            self.failed_blocks = int(failed_blocks)
        self.last_stage = str(stage)
        payload = {
            "stage": str(stage),
            "completed": int(completed),
            "total": int(total),
            "page": page,
            "pages": self.pages if pages is None else int(pages),
            "message": str(message),
            "cache_hits": self.cache_hits,
            "paragraph_id": paragraph_id,
            "pages_completed": self.pages_completed,
            "failed_blocks": self.failed_blocks,
        }
        payload.update(extra)
        self.detail(**payload)
        # A detail event always remains observable by callers that only know
        # the original single-float progress callback.
        self(self.value if legacy_value is None else legacy_value)


def _progress_reporter(callback):
    return (
        callback
        if isinstance(callback, _ProgressReporter)
        else _ProgressReporter(callback)
    )


def _selected_page_count(source, pages):
    if pages is not None:
        return len(set(pages))
    try:
        with fitz.open(source) as document:
            return len(document)
    except (OSError, ValueError, RuntimeError):
        return 0


def _cancel(event):
    if event is not None and event.is_set():
        raise concurrent.futures.CancelledError("RetainPDF 翻译已取消")


def _clean_pdf_controls(text):
    """Replace non-whitespace C0/DEL controls extracted from malformed PDF text maps."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text or ""))


def _ollama_model_name(
    envs, translator=None, translator_class=None, lang_in="en", lang_out="zh"
):
    """Resolve the model from explicit settings first, then translator defaults."""
    name = (envs or {}).get("OLLAMA_MODEL") or getattr(translator, "model", None)
    if name or translator_class is None:
        return name
    try:
        return getattr(
            translator_class(lang_in, lang_out, "", envs=envs or {}), "model", None
        )
    except Exception:
        return None


def _regions(page):
    """Reuse the installed layout model to leave figures/tables/formulas intact."""
    import numpy as np
    from pdf2zh.doclayout import ModelInstance, OnnxModel

    if ModelInstance.value is None:
        ModelInstance.value = OnnxModel.load_available()
    pix = page.get_pixmap(colorspace=fitz.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    with _LAYOUT_LOCK:
        result = ModelInstance.value.predict(rgb[:, :, ::-1], imgsz=1024)[0]
    sx, sy = page.rect.width / pix.width, page.rect.height / pix.height
    return [
        (
            str(result.names[int(b.cls)]),
            fitz.Rect(
                float(b.xyxy[0]) * sx,
                float(b.xyxy[1]) * sy,
                float(b.xyxy[2]) * sx,
                float(b.xyxy[3]) * sy,
            ),
        )
        for b in result.boxes
        if float(b.conf) >= 0.35
    ]


def preserve_rectangular_mask_overlaps(
    items, regions, page_number, *, image_page=False
):
    """Fail closed when a paragraph's rectangular render box would erase art.

    Some publisher PDFs wrap one prose block around an author photo or an
    illustration. The source lines themselves avoid the image, but their
    enclosing rectangle does not. RetainPDF's paragraph renderer only accepts
    rectangles, so translating that block would paint over the protected
    region. Keep the original prose visible and make the fallback explicit.
    """
    kept, preserved = [], []
    for item in items:
        box = fitz.Rect(item["bbox"])
        mask_box = _renderer_mask_bbox(box, image_page=image_page)
        hit = next(
            (
                (name, fitz.Rect(region), mask_box & fitz.Rect(region))
                for name, region in regions
                if name in {"figure", "table", "isolate_formula"}
                and _rect_area(mask_box & fitz.Rect(region)) > 0.5
            ),
            None,
        )
        if hit is None:
            kept.append(item)
            continue
        name, region, overlap = hit
        reason = "unsafe_rectangular_mask_overlap"
        preserved.append(
            {
                "page": page_number,
                "reason": reason,
                "text": item.get("source_text", ""),
                "bbox": list(box),
                "mask_bbox": list(mask_box),
                "protected_region_type": name,
                "protected_region_bbox": list(region),
                "overlap_bbox": list(overlap),
                "source_nodes": [
                    {**node, "disposition": "preserve", "reason": reason}
                    for node in item.get("source_nodes", [])
                ],
            }
        )
    return kept, preserved


def _has_unsafe_mask_overlap(box, regions, *, image_page=False):
    """Whether the renderer's padded rectangle would cover protected art."""
    mask_box = _renderer_mask_bbox(fitz.Rect(box), image_page=image_page)
    return any(
        name in {"figure", "table", "isolate_formula"}
        and _rect_area(mask_box & fitz.Rect(region)) > 0.5
        for name, region in regions
    )


def split_lines_at_protected_mask_boundaries(lines, regions, *, image_page=False):
    """Split a text run when its rectangular translation mask would cover art.

    Each source line can sit clear of a figure while the union of several lines
    crosses it. Splitting before that union becomes unsafe lets clear portions
    remain translatable; any individually unsafe line still reaches the later
    fail-closed preservation check.
    """
    protected = [
        (name, fitz.Rect(region))
        for name, region in regions
        if name in {"figure", "table", "isolate_formula"}
    ]
    if not lines or not protected:
        return [lines] if lines else []

    runs, current, current_box = [], [], None
    for line in lines:
        line_box = fitz.Rect(line["bbox"])
        candidate_box = line_box if current_box is None else current_box | line_box
        if current and _has_unsafe_mask_overlap(
            candidate_box, protected, image_page=image_page
        ):
            runs.append(current)
            current, current_box = [line], line_box
        else:
            current.append(line)
            current_box = candidate_box
    if current:
        runs.append(current)
    return runs


_KNOWN_SECTION_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "results",
    "result",
    "discussion",
    "conclusion",
    "conclusions",
    "methods",
    "method",
    "materials",
    "materials and methods",
    "methods and materials",
    "experimental section",
    "experimental procedures",
    "study design",
    "key learning points",
    "author contributions",
    "acknowledgements",
    "acknowledgments",
    "competing interests",
    "conflicts of interest",
    "data availability",
    "additional information",
    "references",
    "supplementary information",
    "wee1, pkmyt1, cdks and plk1 inhibitors",
}


def _dominant_span_size(spans):
    """Choose the font size carrying the most text, not the largest glyph."""
    weights = Counter()
    for span in spans:
        text = str(span.get("text", "")).strip()
        size = float(span.get("size", 0) or 0)
        if not text or size <= 0:
            continue
        weights[round(size, 2)] += len(text)
    return max(weights.items(), key=lambda pair: pair[1])[0] if weights else 0.0


_DECORATIVE_MARKERS = frozenset("■▪●◆▶►")


def _typographic_spans(spans):
    spans = [s for s in spans if str(s.get("text", "")).strip()]
    prose = [s for s in spans if not set(str(s["text"]).strip()) <= _DECORATIVE_MARKERS]
    spans = prose or spans
    # An oversized bullet can make the extractor flag adjacent heading prose
    # as superscript. Fall back to the prose, never to the decorative glyph.
    return [s for s in spans if not (int(s.get("flags", 0)) & 1)] or spans


def tighten_heading_markers(lines, page):
    """Use attested painted bounds for oversized decorative marker glyphs."""
    from copy import deepcopy

    lines = deepcopy(lines)
    ink = None
    for line in lines:
        for span in line.get("spans", []):
            text = str(span.get("text", "")).strip()
            if not text or not set(text) <= _DECORATIVE_MARKERS:
                continue
            if ink is None:
                ink = [
                    fitz.Rect(box)
                    for kind, box in page.get_bboxlog()
                    if kind == "fill-text"
                ]
            original = fitz.Rect(span["bbox"])
            matches = [
                box
                for box in ink
                if original.contains(box) and box.width <= original.width * 1.2
            ]
            if len(matches) == 1:
                span["bbox"] = list(matches[0])
        box = fitz.Rect(line["spans"][0]["bbox"])
        for span in line["spans"][1:]:
            box |= fitz.Rect(span["bbox"])
        line["bbox"] = list(box)
    return lines


def _line_typography(line):
    """Return a robust dominant size/font/weight for a PDF text line."""
    spans = [s for s in line.get("spans", []) if str(s.get("text", "")).strip()]
    # Superscripts and footnote markers are often much smaller than the body
    # and must not pull the line's typographic size down.
    regular = _typographic_spans(spans)
    if not regular:
        return 0.0, "", False
    size = _dominant_span_size(regular)
    fonts = Counter()
    for span in regular:
        name = str(span.get("font", "") or "")
        fonts[name] += max(1, len(str(span.get("text", "")).strip()))
    font = fonts.most_common(1)[0][0] if fonts else ""
    bold = any(
        (int(s.get("flags", 0)) & 16)
        or bool(
            re.search(
                r"(?:^|[._-])(?:bold|semibold|demi|b)(?:$|[._+\-])",
                str(s.get("font", "")).lower(),
            )
        )
        for s in regular
    )
    return size, font, bold


def _block_typography_size(lines):
    """Dominant source point size of a block, weighted by the text it carries.

    Weighting by characters keeps a lone superscript or an emphasised fragment
    from dragging a whole paragraph down, and matches how the renderer decides
    what the translated block should be set in.
    """
    return _dominant_span_size(
        _typographic_spans([span for line in lines for span in line.get("spans", [])])
    )


def source_footnote_role(size, page_size, bbox, page_rect):
    """Small relative to surrounding prose, not merely low on the page."""
    return 0 < size < page_size * 0.94 and bbox[1] > page_rect.height * 0.68


def _heading_candidate(line, block_lines, line_text, *, caption=False):
    """Classify an isolated line as a section heading using source typography.

    The tests are intentionally conservative: line length and punctuation
    prevent emphasized prose, captions, and list sentences from becoming
    headings. Numbered section labels and common paper headings are strong
    signals; other short phrases need a measurable style change.
    """
    if caption:
        return None
    text = re.sub(r"\s+", " ", line_text).strip()
    if not re.search(r"[A-Za-z]", text) or len(text) > 120 or len(text.split()) > 12:
        return None
    folded_text = text.casefold()
    if folded_text in {
        "review article open",
        "review article",
        "research article",
        "original article",
        "tutorial review",
        "open",
        "open access",
    }:
        return None
    if re.match(
        r"^(?:supplementary information|supplementary materials?)\s+"
        r"(?:the online version|available at|see the online version)\b",
        text,
        re.I,
    ):
        return None
    # Running figure/table labels, author names, embedded equations, and a
    # wrapped prose sentence can share the same font cues as a heading.
    if re.match(r"^(?:fig(?:ure)?\.?|table)\s*\d+\b", text, re.I):
        return None
    if re.search(r"\b[A-Z]\.(?:\s|$)", text):
        return None
    if re.search(r"[.!?;:]\s*$", text):
        return None
    numbered_match = re.match(
        r"^(\d{1,2}(?:\.\d{1,2}){0,3})[.)]?\s+(?=[A-ZÀ-ÖØ-Þ])", text
    )
    numbered_format = bool(numbered_match)
    if not numbered_format and re.search(r"[.!?]\s+\S", text):
        return None
    folded = re.sub(r"^\d+(?:\.\d+){0,4}[.)]?\s+", "", text).casefold().strip()
    known = folded in _KNOWN_SECTION_HEADINGS
    if not (numbered_format or known) and re.search(r"\d|[=<>]|\{v\d+\}", text):
        return None
    line_size, line_font, line_bold = _line_typography(line)
    body_styles = [_line_typography(candidate) for candidate in block_lines]
    body_sizes = [size for size, _, _ in body_styles if size > 0]
    if not body_sizes:
        return None
    body_size = sorted(body_sizes)[len(body_sizes) // 2]
    body_font = Counter(font for _, font, _ in body_styles if font).most_common(1)
    body_font = body_font[0][0] if body_font else ""
    body_bold = sum(bool(bold) for _, _, bold in body_styles) > len(body_styles) / 2
    size_ratio = line_size / body_size if body_size else 1.0
    style_changed = bool(line_font and body_font and line_font != body_font)
    # A bare numbered sentence/list item should remain body text. Numbering is
    # a heading signal only when the line also carries heading typography.
    named_heading = known and (line_bold or size_ratio >= 1.04 or style_changed)
    numbered = numbered_format and (
        named_heading
        or line_bold
        or size_ratio >= 1.10
        or line_size >= 11.0
        or style_changed
    )
    if numbered_format and not numbered and not named_heading:
        return None
    words = text.split()
    title_case = bool(words) and (words[0][0].isupper() or text.isupper() or numbered)
    short_phrase = (len(words) <= 8 or text.isupper()) and title_case
    styled_phrase = short_phrase and (
        (line_bold and not body_bold)
        or size_ratio >= 1.075
        or (style_changed and size_ratio >= 1.035)
    )
    if not (numbered or named_heading or styled_phrase):
        return None
    # An index plus the font hierarchy distinguishes major sections from
    # subordinate labels such as Materials and Pool preparation.
    primary = folded in {
        "abstract",
        "introduction",
        "background",
        "results",
        "result",
        "discussion",
        "conclusion",
        "conclusions",
        "methods",
        "method",
        "experimental section",
        "author contributions",
        "data availability",
        "acknowledgements",
        "acknowledgments",
        "competing interests",
        "conflicts of interest",
        "funding",
        "additional information",
    } or any(
        folded.startswith(name + " ")
        for name in (
            "conclusion",
            "conclusions",
            "introduction",
            "background",
            "results",
            "discussion",
        )
    )
    if numbered:
        level = min(2, (numbered_match.group(1).count(".") + 1))
    else:
        level = (
            1
            if primary or size_ratio >= 1.22 or (line_bold and size_ratio >= 1.12)
            else 2
        )
    return {
        "heading_level": level,
        "source_font_size_pt": round(line_size, 2),
        "style_distinct": bool(line_bold and not body_bold)
        or size_ratio >= 1.035
        or style_changed
        or numbered
        or named_heading,
        "font": line_font,
    }


def _split_heading_groups(lines, block_lines, *, caption=False):
    """Split mixed-style PDF blocks into body runs and standalone headings."""
    groups, current, role, level, source_size, heading_style = (
        [],
        [],
        "paragraph",
        None,
        None,
        False,
    )
    heading_font, heading_size = "", 0.0

    def flush():
        nonlocal current, role, level, source_size, heading_style, heading_font, heading_size
        if current:
            if role == "heading":
                source_size = _block_typography_size(current)
            groups.append((current, role, level, source_size))
        current, role, level, source_size, heading_style = (
            [],
            "paragraph",
            None,
            None,
            False,
        )
        heading_font, heading_size = "", 0.0

    for line in lines:
        text = "".join(span["text"] for span in line["spans"])
        heading = _heading_candidate(line, block_lines, text, caption=caption)
        if not heading:
            # Long titles can wrap across multiple visual lines; keep the
            # lower-case continuation with the heading only when its source
            # font/size still matches a heading already identified above.
            line_size, line_font, _ = _line_typography(line)
            if (
                role == "heading"
                and heading_font
                and line_font == heading_font
                and abs(line_size - heading_size) <= max(0.15, heading_size * 0.02)
                and len(text.split()) <= 12
                and not re.search(r"[.!?;:]\s*$", text.strip())
            ):
                current.append(line)
                source_size = max(source_size or 0, line_size)
                continue
            if role == "heading":
                flush()
            current.append(line)
            role = "paragraph"
            continue
        next_level = heading["heading_level"]
        if role == "heading" and level == next_level:
            current.append(line)
            source_size = max(source_size or 0, heading["source_font_size_pt"])
            heading_style = heading_style or heading["style_distinct"]
            continue
        flush()
        current = [line]
        role, level, source_size, heading_style = (
            "heading",
            next_level,
            heading["source_font_size_pt"],
            heading["style_distinct"],
        )
        heading_size, heading_font, _ = _line_typography(line)
    flush()
    return groups


def _mark_display_layout(items, skipped, display_pages):
    def mark(region):
        region["layout_frame"] = "display"
        for node in region.get("source_nodes", ()):
            node["layout_frame"] = "display"

    for index in display_pages:
        for item in items.get(index, ()):
            mark(item)
    for region in skipped:
        if region["page"] - 1 in display_pages:
            mark(region)


def extract_local_items(doc, selected, cancel_event=None, progress=None):
    """Keep layout detection and text extraction in the same page coordinates."""
    selected = tuple(selected)
    display_pages = choose_rotation_work_pages(doc) & set(selected)
    normalized = rotation_work_document_copy(doc, display_pages=display_pages)
    if normalized is None:
        return _extract_local_items_unrotated(doc, selected, cancel_event, progress)
    with normalized:
        items, skipped = _extract_local_items_unrotated(
            normalized, selected, cancel_event, progress
        )
    _mark_display_layout(items, skipped, display_pages)
    return items, skipped


def _post_reference_plate_blocks(raw, regions, body_size):
    """Find numbered legends and their plate heading without releasing bibliography entries."""
    blocks = [
        (i, block, fitz.Rect(block["bbox"]))
        for i, block in enumerate(raw["blocks"])
        if block.get("type") == 0 and block.get("lines")
    ]
    captions = []
    for role, area in regions:
        if role not in {"figure_caption", "table_caption"}:
            continue
        if any(
            _rect_area(box & area) > 0.6 * _rect_area(box)
            and _CAPTION_PREFIX_RE.match(
                "".join(span["text"] for span in block["lines"][0]["spans"])
            )
            for _, block, box in blocks
        ):
            captions.append(area)
    if not captions:
        return {}
    found = {
        i: "caption"
        for i, _, box in blocks
        if any(_rect_area(box & area) > 0.6 * _rect_area(box) for area in captions)
    }
    # Some papers introduce a plate with a standalone heading before its
    # artwork. Require both the source typographic hierarchy and a layout
    # label so labels drawn inside the figure stay in their original form.
    art = [area for role, area in regions if role in {"figure", "table"}]
    if art and blocks:
        i, block, box = blocks[0]
        size, _, bold = _line_typography(block["lines"][0])
        if (
            len(block["lines"]) == 1
            and bold
            and body_size > 0
            and size >= 1.1 * body_size
            and box.y1 <= min(area.y0 for area in art)
            and any(
                role in {"title", "figure_caption", "table_caption"}
                and _rect_area(box & area) > 0.6 * _rect_area(box)
                for role, area in regions
            )
        ):
            found[i] = "heading"
    return found


def _extract_local_items_unrotated(doc, selected, cancel_event=None, progress=None):
    from pdf2zh.retain_publisher_symbols import attested_symbol_fonts, translation_block

    progress = _progress_reporter(progress)
    pages, skipped = {}, []
    references_started = False
    symbol_fonts = attested_symbol_fonts(doc)
    body_font_size = _block_typography_size(
        [
            line
            for page in doc
            for block in page.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
            )["blocks"]
            if block.get("type") == 0
            for line in block.get("lines", [])
        ]
    )
    for position, index in enumerate(selected, 1):
        _cancel(cancel_event)
        page = doc[index]
        raw = page.get_text(
            "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        )
        page_links = page.get_links()
        regions = _regions(page)
        plate_blocks = None
        image_page = _page_has_large_background_image(page)
        items = []
        source_chars = 0
        for block_idx, block in enumerate(raw["blocks"]):
            if block.get("type") != 0:
                continue
            original_text = " ".join(
                s["text"] for l in block["lines"] for s in l["spans"]
            )
            nodes = [
                source_node(index, block_idx, n, line)
                for n, line in enumerate(block["lines"])
            ]
            metadata = metadata_reason(
                original_text, fitz.Rect(block["bbox"]), page.rect, links=page_links
            )
            if metadata:
                skipped.append(
                    {
                        "page": index + 1,
                        "reason": metadata,
                        "text": original_text,
                        "bbox": block["bbox"],
                        "source_nodes": [
                            {**n, "disposition": "preserve", "reason": metadata}
                            for n in nodes
                        ],
                    }
                )
                source_chars += len(original_text)
                continue
            normalized = re.sub(r"\s+", " ", original_text).strip()
            starts_references = bool(
                re.match(
                    r"^(?:References|Notes\s+and\s+references)\b", normalized, re.I
                )
            )
            citation_count = len(
                re.findall(
                    r"(?<!\w)(?:\(\d{1,3}\)|\d{1,3}\.)\s+"
                    r"[A-Z][A-Za-z’\'-]+"
                    r"(?:\s+(?:[A-Z]{1,4}|[A-Z][A-Za-z’\'-]+)){0,3},",
                    normalized,
                )
            )
            if starts_references or citation_count >= 3:
                references_started = True
            section_ending = bool(
                re.match(
                    r"^(?:Acknowledg(?:e)?ments?|Author contributions|Competing interests|"
                    r"Additional information|Data availability|Conflicts of interest|Correspondence|Peer review information|"
                    r"Reprints and permissions|Publisher[’\']s note|Open Access)\b",
                    normalized,
                    re.I,
                )
            )
            if references_started and not section_ending and plate_blocks is None:
                plate_blocks = _post_reference_plate_blocks(
                    raw, regions, body_font_size
                )
            if (
                references_started
                and not section_ending
                and block_idx not in plate_blocks
            ):
                skipped.append(
                    {
                        "page": index + 1,
                        "reason": "bibliography",
                        "text": original_text,
                        "bbox": block["bbox"],
                        "source_nodes": [
                            {**n, "disposition": "preserve", "reason": "bibliography"}
                            for n in nodes
                        ],
                    }
                )
                source_chars += len(original_text)
                continue
            if section_ending:
                references_started = False
            line_texts, math = protect_block_math(
                translation_block(block, symbol_fonts), index, block_idx
            )
            # Some publisher PDFs map visual separators to C0 control codes
            # (notably U+0007). They are not printable prose and can turn into
            # stray glyphs in the translated layer, so keep source-node evidence
            # intact but sanitize the text sent through translation/rendering.
            line_texts = [_clean_pdf_controls(text) for text in line_texts]
            # Globally unique markers retain page anchors across a document.
            for m in math:
                old = m["token"]
                m["token"] = "{v" + str((index + 1) * 10000000 + int(old[2:-1])) + "}"
                line_texts = [text.replace(old, m["token"]) for text in line_texts]
            # Split at protected visual regions and source section headings,
            # never cover a figure with a paragraph or flatten hierarchy.
            groups, group = [], []
            for line_index, source_line in enumerate(block["lines"]):
                line = {
                    **source_line,
                    "_protected_text": line_texts[line_index],
                    "_node": nodes[line_index],
                }
                text = "".join(s["text"] for s in line["spans"])
                source_chars += len(text.strip())
                rect = fitz.Rect(line["bbox"])
                # A PDF text block can combine prose with the author label
                # under a nearby portrait. Classify short name-only lines on
                # their own so they do not enlarge the prose mask across art.
                line_metadata = metadata_reason(text, rect, page.rect)
                if line_metadata in {"author_names", "publisher_header"}:
                    if group:
                        groups.append((group, "paragraph", None, None))
                        group = []
                    skipped.append(
                        {
                            "page": index + 1,
                            "reason": line_metadata,
                            "text": text,
                            "bbox": list(rect),
                            "source_nodes": [
                                {
                                    **nodes[line_index],
                                    "role": line_metadata,
                                    "disposition": "preserve",
                                    "reason": line_metadata,
                                }
                            ],
                        }
                    )
                    continue
                reason = next(
                    (
                        name
                        for name, area in regions
                        if name
                        in {
                            "figure",
                            "table",
                            "isolate_formula",
                            "formula_caption",
                            "abandon",
                        }
                        and _rect_area(rect & area) > _rect_area(rect) * 0.6
                    ),
                    "",
                )
                if (
                    reason == "abandon"
                    and rect.y0 > page.rect.height * 0.7
                    and min((s["size"] for s in line["spans"]), default=10) <= 8.5
                    and len(re.findall(r"[A-Za-z]{3,}", text)) >= 4
                    and not metadata_reason(text, rect, page.rect)
                ):
                    reason = ""  # scientific footnote, rather than a page number
                if tuple(line.get("dir", (1, 0))) != (1, 0):
                    reason = "rotated_text"
                if reason:
                    if group:
                        groups.append((group, "paragraph", None, None))
                        group = []
                    skipped.append(
                        {
                            "page": index + 1,
                            "reason": reason,
                            "text": text,
                            "bbox": list(rect),
                            "source_nodes": [
                                {
                                    **nodes[line_index],
                                    "disposition": "preserve",
                                    "reason": reason,
                                }
                            ],
                        }
                    )
                else:
                    group.append(line)
            if group:
                groups.append((group, "paragraph", None, None))
            # Recover headings embedded in a PDF's mixed-style text block.
            # Captions keep their dedicated path and are never reclassified.
            refined_groups = []
            for candidate_lines, _, _, _ in groups:
                first_rect = fitz.Rect(candidate_lines[0]["bbox"])
                last_rect = fitz.Rect(candidate_lines[-1]["bbox"])
                block_rect = first_rect | last_rect
                candidate_regions = [
                    (name, area)
                    for name, area in regions
                    if _rect_area(block_rect & area) > _rect_area(block_rect) * 0.6
                    and name not in {"figure", "table", "isolate_formula", "abandon"}
                ]
                candidate_region = (
                    min(candidate_regions, key=lambda match: _rect_area(match[1]))
                    if candidate_regions
                    else None
                )
                caption = bool(candidate_region and "caption" in candidate_region[0])
                safe_runs = split_lines_at_protected_mask_boundaries(
                    candidate_lines, regions, image_page=image_page
                )
                for safe_lines in safe_runs:
                    refined_groups.extend(
                        _split_heading_groups(
                            safe_lines, block["lines"], caption=caption
                        )
                    )
            for group_index, (
                lines,
                group_role,
                heading_level,
                source_font_size,
            ) in enumerate(refined_groups):
                if group_role == "heading":
                    lines = tighten_heading_markers(lines, page)
                text = "\n".join(line["_protected_text"] for line in lines)
                text = join_source_lines(text)
                text = re.sub(r"\s+", " ", text).strip()
                if not re.search(r"[A-Za-z]{2}", text):
                    skipped.append(
                        {
                            "page": index + 1,
                            "reason": "non_prose_literal",
                            "text": text,
                            "bbox": list(fitz.Rect(lines[0]["bbox"])),
                            "source_nodes": [
                                {
                                    **l["_node"],
                                    "disposition": "preserve",
                                    "reason": "non_prose_literal",
                                }
                                for l in lines
                            ],
                        }
                    )
                    continue
                rect = fitz.Rect(lines[0]["bbox"])
                for line in lines[1:]:
                    rect |= fitz.Rect(line["bbox"])
                matches = [
                    (n, name, area)
                    for n, (name, area) in enumerate(regions)
                    if _rect_area(rect & area) > _rect_area(rect) * 0.6
                    and name not in {"figure", "table", "isolate_formula", "abandon"}
                ]
                region = (
                    min(matches, key=lambda match: _rect_area(match[2]))
                    if matches
                    else None
                )
                label = region[1] if region else "plain text"
                role = (
                    "title"
                    if label == "title"
                    else "caption" if "caption" in label else "paragraph"
                )
                if plate_blocks and plate_blocks.get(block_idx) == "heading":
                    role, heading_level = "heading", 1
                elif group_role == "heading":
                    role = "heading"
                # Dominant source point size of this block, weighted by the amount
                # of text each span carries. The renderer fills the translation at
                # the same optical size as the original, so the Chinese page keeps
                # the typography of the English one instead of drifting smaller.
                source_font_size_pt = _block_typography_size(lines)
                if (
                    source_footnote_role(
                        source_font_size_pt, body_font_size, rect, page.rect
                    )
                    and label not in {"title", "figure_caption", "table_caption"}
                    and role != "heading"
                ):
                    role = "footnote"
                items.append(
                    {
                        "source_nodes": [{**l["_node"], "role": role} for l in lines],
                        "item_id": f"p{index+1}-b{block_idx}-g{group_index}",
                        "page_idx": index,
                        "block_idx": block_idx,
                        "bbox": list(rect),
                        "source_text": text,
                        "layout_role": role,
                        "source_font_size_pt": (
                            source_font_size
                            if role == "heading" and source_font_size
                            else source_font_size_pt
                        ),
                        **(
                            {"heading_level": heading_level}
                            if role == "heading"
                            else {}
                        ),
                        "local_region": region[0] if region else None,
                        "inline_math": [g for g in math if g["token"] in text],
                        "lines": [
                            {
                                "bbox": list(line["bbox"]),
                                "spans": [
                                    {
                                        "type": "text",
                                        "content": span["text"],
                                        "bbox": list(span["bbox"]),
                                    }
                                    for span in line["spans"]
                                ],
                            }
                            for line in lines
                        ],
                    }
                )
        if source_chars < 10:
            raise ValueError(
                f"第 {index+1} 页没有可用文字层；RetainPDF 本地版需要可复制文字的 PDF，扫描件需先 OCR。"
            )
        from pdf2zh.retain_audit import preserved_horizontal_rules

        caption_barriers = preserved_horizontal_rules(page)
        items = classify_caption_continuations(
            merge_continuous_items(
                classify_caption_continuations(items, barriers=caption_barriers),
                protected_regions=regions,
                image_page=image_page,
            ),
            barriers=caption_barriers,
        )
        items, unsafe = preserve_rectangular_mask_overlaps(
            items, regions, index + 1, image_page=image_page
        )
        skipped.extend(unsafe)
        peer_indents = first_body_indent_examples(items, page.rect.width)
        pages[index] = [
            part
            for item in items
            for part in split_indented_body_item(item, page.rect.width, peer_indents)
        ]
        skipped.extend(
            {
                "page": index + 1,
                "reason": name,
                "text": "",
                "bbox": list(rect),
                "source_nodes": [],
            }
            for name, rect in regions
            if name in {"figure", "table", "isolate_formula"}
        )
        if progress:
            total = len(selected)
            progress.event(
                "parse",
                completed=position,
                total=total,
                page=index + 1,
                pages=total,
                message=f"已解析第 {index + 1} 页",
                legacy_value=0.1 * position / total,
            )
    if not any(pages.values()):
        raise ValueError("所选页面没有可翻译的英文正文")
    return pages, skipped


_CAPTION_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:Fig\w*|Tab(?:le)?s?|Scheme|Chart|Box)\.?\s*"
    r"(?:[A-Z]?\d+(?:[\.\-–][A-Z]?\d+)*(?:[a-zA-Z](?:[-–][a-zA-Z])?)?|[IVXLCDM]+[a-zA-Z]?)"
    r"|"
    r"(?:图|表|附图|附表)\s*"
    r"(?:[A-Z]?\d+(?:[\.\-–][A-Z]?\d+)*(?:[a-zA-Z](?:[-–][a-zA-Z])?)?|[一二三四五六七八九十]+[a-zA-Z]?)"
    r")"
    r"(?:"
    r"\s*[:：|]"
    r"|\.(?:\s+|$)"
    r"|\s*。\s*"
    r"|\s*—\s*(?=[^\s\d]|$)"
    r"|\s+[-–]\s*(?=[^\s\d]|$)"
    r"|\s*(?:$|\n)"
    r"|\s{2,}"
    r")",
    re.I,
)


_FIG_PREFIX_RE = re.compile(r"^\s*(?:Fig\w*|图|附图)\.?", re.I)


def classify_caption_continuations(items, *, barriers=()):
    """Identify publisher figure legends even on an image-free next page."""
    captions = [
        i
        for i in items
        if i.get("layout_role") == "caption"
        or (
            i.get("layout_role") not in {"heading", "title", "footnote"}
            and _CAPTION_PREFIX_RE.match(i.get("source_text", ""))
        )
    ]
    for item in captions:
        item["layout_role"] = "caption"
        for node in item.get("source_nodes", []):
            node["role"] = "caption"

    fig_captions = {
        id(c) for c in captions if _FIG_PREFIX_RE.match(c.get("source_text", ""))
    }
    vertical_anchors = list(captions)

    def compatible(anchor, item):
        a, b = fitz.Rect(anchor["bbox"]), fitz.Rect(item["bbox"])
        a_size = float(anchor.get("source_font_size_pt") or 0)
        b_size = float(item.get("source_font_size_pt") or 0)
        if a_size and b_size and abs(a_size - b_size) > max(0.3, a_size * 0.08):
            return False
        # Publisher rules separate legends from the following body text.
        # Neither geometric proximity nor identical fonts override that boundary.
        return not any(
            a.y1 <= fitz.Rect(rule).y0 <= b.y0
            and min(a.x1, b.x1, fitz.Rect(rule).x1)
            > max(a.x0, b.x0, fitz.Rect(rule).x0)
            for rule in barriers
        )

    def in_same_column(anchor, item, box):
        previous = fitz.Rect(anchor["bbox"])
        region = anchor.get("local_region")
        shared_region = region is not None and region == item.get("local_region")
        # An aligned body column can start just below a full-width caption.
        # A distinct, substantially narrower box starts a new column.
        return abs(box.x0 - previous.x0) <= 25.0 and (
            shared_region or box.width >= previous.width * (2 / 3)
        )

    # Fixed-point iterative propagation for multi-column and vertical continuations
    while True:
        newly_paired = []
        for item in items:
            if item in captions:
                continue
            if item.get("layout_role") in {"heading", "title", "footnote"}:
                continue
            box = fitz.Rect(item["bbox"])
            # 1. Side-by-side cross-column continuation (strictly L-to-R, balanced top and bottom)
            side_by_side = any(
                id(c) in fig_captions
                and compatible(c, item)
                and abs(box.y0 - fitz.Rect(c["bbox"]).y0) <= 4.0
                and (
                    abs(box.y1 - fitz.Rect(c["bbox"]).y1) <= 4.0
                    or (
                        float(c.get("source_font_size_pt") or 0) > 0
                        and float(item.get("source_font_size_pt") or 0) > 0
                        and 0.75
                        <= box.width / max(1, fitz.Rect(c["bbox"]).width)
                        <= 1.33
                    )
                )
                and box.x0 >= fitz.Rect(c["bbox"]).x1
                and box.x0 - fitz.Rect(c["bbox"]).x1 <= 40
                for c in captions
            )
            # 2. Vertical continuation in the same column/x-span
            vertical_cont = any(
                0.0 <= (box.y0 - fitz.Rect(c["bbox"]).y1) <= 15.0
                and compatible(c, item)
                and in_same_column(c, item, box)
                for c in vertical_anchors
            )
            if side_by_side or vertical_cont:
                item["layout_role"] = "caption"
                for node in item.get("source_nodes", []):
                    node["role"] = "caption"
                if vertical_cont and not side_by_side:
                    vertical_anchors.append(item)
                    if any(
                        id(c) in fig_captions
                        for c in captions
                        if 0.0 <= (box.y0 - fitz.Rect(c["bbox"]).y1) <= 15.0
                        and in_same_column(c, item, box)
                        and compatible(c, item)
                    ):
                        fig_captions.add(id(item))
                newly_paired.append(item)
        if not newly_paired:
            break
        captions.extend(newly_paired)
    return items


def join_source_lines(text):
    """Remove discretionary wraps while retaining attested scientific compounds."""
    kept = {
        "english-to-german",
        "english-to-french",
        "off-target",
        "long-term",
        "large-scale",
        "small-scale",
        "dose-dependent",
        "dose-limiting",
        "dl-3-n-butylphthalide",
        "state-of-the-art",
        "multi-head",
        "single-model",
    }
    kept.update(str(k).casefold() for k in TRUSTED_TERMS)

    def join(match):
        left, right = match.group(1), match.group(2)
        compound = left + "-" + right
        keep = (
            compound.casefold() in kept
            or "-" in right
            or any(c.isdigit() for c in left)
            or len(left) == 1
            or (left.isalpha() and left.isupper() and right.isdigit())
        )
        return compound if keep else left + right

    return re.sub(
        r"([A-Za-z0-9][A-Za-z0-9-]*)[-\u00ad]\s*\n\s*([A-Za-z0-9][A-Za-z0-9-]*)",
        join,
        text,
    )


def first_body_indent_examples(items, page_width):
    """Record paragraph starts for equal-width columns with matching type and pitch."""
    from pdf2zh.paragraph_indent import indent_examples

    examples = set()
    for item in items:
        if item.get("layout_role") != "paragraph" or len(item["lines"]) < 3:
            continue
        left, _, right, _ = item["bbox"]
        if right - left < 0.30 * page_width:
            continue
        boxes = [line["bbox"] for line in item["lines"][:3]]
        rows = [(x, top, bottom) for x, top, _, bottom in boxes]
        if (
            rows[1][1] > rows[0][1]
            and abs(rows[2][1] - 2 * rows[1][1] + rows[0][1]) <= 1
            and all(abs(b[2] - right) <= 1 for b in boxes[:2])
            and next(indent_examples(left, right, rows), None)
        ):
            examples.add(
                (
                    right - left,
                    rows[0][0] - left,
                    rows[0][2] - rows[0][1],
                    rows[1][1] - rows[0][1],
                )
            )
    return examples


def split_indented_body_item(item, page_width, peer_indents=()):
    """Recover paragraph breaks corroborated by repeated native first-line indents."""
    from pdf2zh.paragraph_indent import indent_examples

    lines, nodes = item["lines"], item["source_nodes"]
    left, _, right, _ = item["bbox"]
    if (
        item["layout_role"] != "paragraph"
        or item.get("inline_math")
        or len(lines) < 6
        or len(nodes) != len(lines)
        or right - left < page_width * 0.30
    ):
        return [item]
    boxes = [line["bbox"] for line in lines]
    if any(b[1] <= a[1] for a, b in zip(boxes, boxes[1:])):
        return [item]
    rows = [(x0, y0, y1) for x0, y0, _, y1 in boxes]
    starts = []
    for index in range(1, len(rows) - 2):
        if (
            next(indent_examples(left, right, rows[index : index + 3]), None)
            and re.search(r'[.!?][)”"]?$', nodes[index - 1]["original"].rstrip())
            and re.match(r"[A-Z][a-z]", nodes[index]["original"].lstrip())
        ):
            starts.append(index)
    if len(starts) == 1:
        i = starts[0]
        x, top, bottom = rows[i]
        evidence = (right - left, x - left, bottom - top, rows[i + 1][1] - top)
        if not any(
            all(abs(a - b) <= 1 for a, b in zip(evidence, peer))
            for peer in peer_indents
        ):
            return [item]
    if (
        not starts
        or max(rows[i][0] for i in starts) - min(rows[i][0] for i in starts) > 1
    ):
        return [item]

    parts = []
    for start, end in zip([0, *starts], [*starts, len(lines)]):
        group = nodes[start:end]
        text = join_source_lines("\n".join(n["original"] for n in group))
        rect = fitz.Rect(boxes[start])
        for box in boxes[start + 1 : end]:
            rect |= fitz.Rect(box)
        parts.append(
            {
                **item,
                "item_id": (
                    item["item_id"] if start == 0 else f"{item['item_id']}-l{start}"
                ),
                "bbox": list(rect),
                "lines": lines[start:end],
                "source_nodes": group,
                "source_text": " ".join(text.split()),
            }
        )
    # PDF extraction may have sanitized controls or restored a native glyph.
    # Only split if every source character in the translation input is accounted for.
    if " ".join(part["source_text"] for part in parts) != item["source_text"]:
        return [item]
    return parts


def merge_continuous_items(items, *, protected_regions=(), image_page=False):
    """Some accepted manuscripts store every visual line as a PDF block."""
    merged = []
    for item in items:
        current = dict(item)
        if merged:
            previous = merged[-1]
            a, b = fitz.Rect(previous["bbox"]), fitz.Rect(current["bbox"])
            last = fitz.Rect(previous["lines"][-1]["bbox"])
            first = fitz.Rect(current["lines"][0]["bbox"])
            gap = first.y0 - last.y1
            same_region = previous.get("local_region") is not None and previous.get(
                "local_region"
            ) == current.get("local_region")
            # Do not merge across columns, headings, large paragraph gaps, or
            # overlapping lines belonging to different blocks.
            if (
                same_region
                and previous["layout_role"] == current["layout_role"]
                and -0.5 <= gap <= max(last.height, first.height) * 1.3
                and not re.match(r"^\d{1,2}[.)]\s", current["source_text"])
                and not _has_unsafe_mask_overlap(
                    a | b, protected_regions, image_page=image_page
                )
                and abs(a.x0 - b.x0) <= 25
                and (a & fitz.Rect(b.x0, a.y0, b.x1, a.y1)).width
                > min(a.width, b.width) * 0.5
            ):
                left, right = previous["source_text"], current["source_text"]
                previous["source_text"] = (
                    join_source_lines(left + "\n" + right)
                    if left.endswith("-") and re.match(r"^[A-Za-z0-9]", right)
                    else left + " " + right
                )
                previous["bbox"] = list(a | b)
                previous["lines"] = previous["lines"] + current["lines"]
                previous["inline_math"] = previous.get("inline_math", []) + current.get(
                    "inline_math", []
                )
                previous["source_nodes"] = previous.get(
                    "source_nodes", []
                ) + current.get("source_nodes", [])
                continue
        merged.append(current)
    return merged


def metadata_reason(text, rect, page_rect, *, links=()):
    rect = fitz.Rect(rect)
    normalized = re.sub(r"\s+", " ", text).strip()
    if linked_author_pair(normalized, rect, page_rect, links):
        return "author_names"
    if normalized.casefold() == "check for updates":
        for link in links:
            if link.get("kind") != fitz.LINK_URI:
                continue
            link_rect = fitz.Rect(link.get("from", (0, 0, 0, 0)))
            rect_area = max(0.0, rect.width) * max(0.0, rect.height)
            overlap = rect & link_rect
            overlap_area = max(0.0, overlap.width) * max(0.0, overlap.height)
            if not rect_area or overlap_area < rect_area * 0.9:
                continue
            try:
                uri = urlsplit(str(link.get("uri") or ""))
                hostname = uri.hostname
            except ValueError:
                continue
            if (
                uri.scheme in {"http", "https"}
                and hostname == "crossmark.crossref.org"
                and uri.path.rstrip("/") == "/dialog"
            ):
                return "publisher_link_label"
    identifier = re.sub(r"^DOI\s*:\s*", "", normalized, flags=re.I)
    article_kicker = re.fullmatch(
        r"(?:review\s+article|research\s+article|original\s+article|"
        r"tutorial\s+review|brief\s+communication|perspective|open|open\s+access|"
        r"review\s+article\s+open)(?:\s+open(?:\s+access)?)?",
        normalized,
        re.I,
    )
    if article_kicker and fitz.Rect(rect).y0 < page_rect.height * 0.2:
        return "publisher_header"
    if (
        re.match(r"^Cite\s+This\s*:", normalized, re.I)
        and rect.y0 < page_rect.height * 0.35
    ):
        return "publisher_citation"
    if (
        normalized.casefold() in {"access", "open access"}
        and rect.y0 < page_rect.height * 0.35
    ):
        return "publisher_header"
    if _STANDALONE_LINK.fullmatch(identifier):
        return "publisher_identifier"
    if re.search(r"ARTICLE\s+IN\s+PRESS|ACCEPTED\s+MANUSCRIPT", normalized, re.I):
        return "publisher_header"
    if re.match(
        r"^(?:Received|Revised|Accepted|Published online|Received date|Accepted date)"
        r"(?:\s*:|\s+\d{1,2}(?:st|nd|rd|th)?\s+[A-Z][a-z]+\s+\d{4}\s*$)",
        normalized,
        re.I,
    ):
        return "publisher_dates"
    if re.fullmatch(r"Article\s+https?://doi\.org/\S+", normalized, re.I):
        return "publisher_running_header"
    if re.fullmatch(
        r"Nature Communications\s*\|\s*\(\d{4}\)\s*\d+:\d+\s+\d+", normalized, re.I
    ):
        return "publisher_running_footer"
    if re.fullmatch(r"©\s*The Author\(s\)\s+\d{4}", normalized, re.I):
        return "publisher_copyright"
    if "@" in normalized or re.search(
        r"ORCID|Authors? for Correspondence", normalized, re.I
    ):
        return "contact_metadata"
    # Preserve a complete author list, not prose containing capitalized
    # instrument names followed by model numbers or citation indices.
    name_part = r"[A-Z][a-z]+(?:-[A-Z][a-z]+)?"
    name_with_affiliation = (
        r"\b"
        + name_part
        + r"(?:\s+[A-Z]\.)?\s+"
        + name_part
        + r"(?:\s+"
        + name_part
        + r")?\s*\d(?:[\d,;#*∗†‡\s]*)"
    )
    names = list(re.finditer(name_with_affiliation, normalized))
    remainder = re.sub(name_with_affiliation, "", normalized)
    remainder = re.sub(r"\band\b", "", remainder, flags=re.I)
    if (
        rect.y0 < page_rect.height * 0.75
        and len(normalized) <= 500
        and len(names) >= 2
        and not re.search(r"[A-Za-z]", remainder)
    ):
        return "author_names"
    # Some publishers print plain romanized author lists without affiliation
    # numbers. Require a comma/and-delimited list of at least three complete
    # person names so ordinary title-case prose is not treated as metadata.
    plain_author_text = re.sub(r"\s*[&]\s*", " and ", normalized)
    plain_author_parts = re.split(r"\s*,\s*|\s+and\s+", plain_author_text, flags=re.I)
    plain_author_parts = [
        re.sub(r"^[*∗#†‡\s]+|[*∗#†‡\s]+$", "", part)
        for part in plain_author_parts
        if part.strip()
    ]
    plain_author_parts = [part for part in plain_author_parts if part]
    plain_name_component = (
        r"(?:[A-Z]\.|[A-ZÀ-Þ][A-Za-zÀ-ÿ’\'-]+"
        r"|van|von|de|der|den|da|di|del|della|du|la|le|ter|ten)"
    )
    if (
        rect.y0 < page_rect.height * 0.55
        and len(normalized) <= 500
        and len(plain_author_parts) >= 3
        and all(
            re.fullmatch(
                plain_name_component + r"(?:\s+" + plain_name_component + r"){1,3}",
                part,
            )
            for part in plain_author_parts
        )
    ):
        return "author_names"
    initials_names = re.findall(
        r"\b(?:[A-Z]\.\s*){1,3}[A-ZÀ-Þ][A-Za-zÀ-ÿ’\'-]{2,}\b", normalized
    )
    affiliation_numbers = re.findall(
        r"(?<![A-Za-z])\d{1,2}(?:[,;]\d{1,2})*(?:[*#†‡])?", normalized
    )
    if (
        rect.y0 < page_rect.height * 0.55
        and len(normalized) <= 700
        and len(initials_names) >= 8
        and (len(affiliation_numbers) >= 4 or len(initials_names) >= 12)
    ):
        return "author_names"
    particles = {
        "van",
        "von",
        "de",
        "der",
        "den",
        "da",
        "di",
        "del",
        "della",
        "du",
        "la",
        "le",
        "ter",
        "ten",
    }
    person_component = (
        r"(?:[A-Z]\.|[A-ZÀ-Þ][A-Za-zÀ-ÿ’\'-]+|" + "|".join(sorted(particles)) + r")"
    )
    person_signal = bool(re.search(r"(?:^|\s)[A-Z]\.(?:\s|$)", normalized)) or bool(
        particles & {t.lower() for t in normalized.split()}
    )
    if (
        rect.y0 > page_rect.height * 0.65
        and rect.y0 < page_rect.height * 0.95
        and len(normalized) <= 120
        and person_signal
        and re.fullmatch(
            person_component + r"(?:\s+" + person_component + r"){1,4}", normalized
        )
    ):
        return "author_names"
    return ""


def cache_root():
    return (
        Path(os.environ["PDF2ZH_RETAIN_CACHE_ROOT"])
        if os.environ.get("PDF2ZH_RETAIN_CACHE_ROOT")
        else work_root() / "runtime/retain-cache"
    )


def prepare_local_document(
    source, pages=None, cancel_event=None, *, ignore_cache=False, progress=None
):
    with _DOCUMENT_LOCK:
        return _prepare_local_document(
            source, pages, cancel_event, ignore_cache=ignore_cache, progress=progress
        )


def file_digest(source):
    with Path(source).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest_obj = hashlib.sha256()
        for chunk in iter(lambda: stream.read(65536), b""):
            digest_obj.update(chunk)
        return digest_obj.hexdigest()


def translation_inference(
    translator_class,
    translator,
    envs,
    prompt,
    lang_in,
    lang_out,
    *,
    model_identity=None,
):
    """Bind human-approved reuse to immutable model and translator code identities."""
    if model_identity is None:
        model_identity = getattr(translator, "model", None)
        if translator_class.__name__ == "OllamaTranslator":
            import requests, uuid

            try:
                response = requests.get(
                    envs["OLLAMA_HOST"].rstrip("/") + "/api/tags", timeout=3
                )
                response.raise_for_status()
                name = (
                    model_identity
                    if ":" in model_identity
                    else model_identity + ":latest"
                )
                model_identity = next(
                    m["digest"] for m in response.json()["models"] if m["name"] == name
                )
            except (
                requests.RequestException,
                KeyError,
                StopIteration,
                ValueError,
                TypeError,
            ):
                model_identity = "unverified-" + uuid.uuid4().hex
    return {
        "translator": translator_class.__name__,
        "model": getattr(translator, "model", None),
        "model_identity": model_identity,
        "term_library": getattr(
            getattr(translator, "term_library", None), "fingerprint", None
        ),
        "options": getattr(translator, "options", {}),
        "prompt": prompt,
        "direction": [lang_in, lang_out],
        "translator_code": file_digest(Path(__file__).with_name("translator.py")),
        "hy_mt2_code": file_digest(Path(__file__).with_name("hy_mt2.py")),
    }


def _prepare_local_document(
    source,
    pages=None,
    cancel_event=None,
    *,
    ignore_cache=False,
    isolated=None,
    progress=None,
):
    source = Path(source).resolve()
    source_hash = file_digest(source)
    with fitz.open(source) as doc:
        selected = sorted(set(pages if pages is not None else range(len(doc))))
        if not selected or min(selected) < 0 or max(selected) >= len(doc):
            raise ValueError("所选页码超出 PDF 范围")
        key = digest(
            {
                "source": source_hash,
                "pages": selected,
                "parser": PARSER_VERSION,
                "layout_cache": LAYOUT_CACHE_VERSION,
                "pymupdf": fitz.VersionBind,
            }
        )
        path = cache_root() / "layouts" / f"{key}.json"
        _cancel(cancel_event)
        if path.exists() and not ignore_cache:
            try:
                data = json.loads(path.read_text())
                if data.get("key") == key and data.get("integrity") == digest(
                    [data.get("items"), data.get("skipped")]
                ):
                    return (
                        source_hash,
                        selected,
                        {int(k): v for k, v in data["items"].items()},
                        data["skipped"],
                        True,
                    )
            except (ValueError, KeyError, OSError):
                pass
        if isolated is None:
            isolated = os.environ.get("PDF2ZH_ISOLATED_PARSER", "0") == "1"
        if isolated:
            import tempfile, sys

            with tempfile.TemporaryDirectory(prefix="retain-parse-") as temp:
                folder = Path(temp)
                request = folder / "request.json"
                response = folder / "response.json"
                atomic_json(
                    request,
                    {
                        "source": str(source),
                        "pages": selected,
                        "ignore_cache": ignore_cache,
                    },
                )
                env = dict(os.environ, ORT_DISABLE_TELEMETRY="1")
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "pdf2zh.retain_parser_worker",
                        str(request),
                        str(response),
                    ],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                try:
                    while proc.poll() is None:
                        _cancel(cancel_event)
                        time.sleep(0.1)
                    if proc.returncode:
                        raise RuntimeError(
                            "独立解析失败："
                            + proc.stderr.read().decode(errors="replace")[-1000:]
                        )
                    result = json.loads(response.read_text())["result"]
                    return (
                        result[0],
                        result[1],
                        {int(k): v for k, v in result[2].items()},
                        result[3],
                        result[4],
                    )
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=5)
                    if proc.stderr:
                        proc.stderr.close()
        if any(page.rotation for page in doc):
            import tempfile

            display_pages = choose_rotation_work_pages(doc) & set(selected)
            with tempfile.TemporaryDirectory(prefix="retain-layout-") as temporary:
                parse_source = Path(temporary) / "unrotated-source.pdf"
                make_rotation_work_copy(
                    source, parse_source, display_pages=display_pages
                )
                with fitz.open(parse_source) as parse_doc:
                    items, skipped = _extract_local_items_unrotated(
                        parse_doc, selected, cancel_event, progress
                    )
                    link_continuations(
                        items,
                        {
                            index: (
                                parse_doc[index].rect.width,
                                parse_doc[index].rect.height,
                            )
                            for index in selected
                        },
                    )
                _mark_display_layout(items, skipped, display_pages)
        else:
            items, skipped = extract_local_items(
                doc, selected, cancel_event, progress=progress
            )
            link_continuations(
                items,
                {
                    index: (doc[index].rect.width, doc[index].rect.height)
                    for index in selected
                },
            )
    _cancel(cancel_event)
    if not ignore_cache:
        atomic_json(
            path,
            {
                "key": key,
                "items": items,
                "skipped": skipped,
                "integrity": digest([items, skipped]),
            },
        )
    return source_hash, selected, items, skipped, False


def _translate_item(item, translator, cancel, lang_out=None, *, term_library=None):
    _cancel(cancel)
    if lang_out is not None:
        translated, quality = translate_checked(
            item["source_text"],
            translator,
            lang_out=lang_out,
            cancel=cancel,
            term_library=term_library,
        )
        return {**item, "translated_text": translated, "quality": quality}
    # Keep each request well inside the local 4K context window.
    text = item["source_text"]
    pieces = []
    while len(text) > 2200:
        cut = max(text.rfind(". ", 800, 2200), text.rfind("; ", 800, 2200))
        if cut < 0:
            cut = text.rfind(" ", 800, 2200)
        cut = cut + 1 if cut >= 0 else 2200
        pieces.append(text[:cut])
        text = text[cut:].lstrip()
    pieces.append(text)
    translated = []
    for piece in pieces:
        _cancel(cancel)
        result = translator.translate(piece)
        if not result or not result.strip():
            raise ValueError(f"空译文：{item['item_id']}")
        translated.append(result.strip())
    return {**item, "translated_text": " ".join(translated)}


def _render_key(spec):
    # Incidental timing/cache counters do not change the rendered content.
    pages = {
        key: [
            {
                k: v
                for k, v in item.items()
                if k
                in {
                    "item_id",
                    "bbox",
                    "source_text",
                    "translated_text",
                    "lines",
                    "layout_role",
                    "layout_frame",
                    "local_region",
                    "heading_level",
                    "source_font_size_pt",
                    "inline_math",
                    "render_override",
                    "quality",
                    "source_nodes",
                }
            }
            for item in items
        ]
        for key, items in spec["pages"].items()
    }
    repo, python, typst = runtime_paths()
    files = [
        Path(__file__).with_name(name)
        for name in (
            "retain_backend.py",
            "retain_worker.py",
            "retain_text_cleanup.py",
            "retain_text_trace.py",
            "retain_text_forms.py",
            "retain_text_raster.py",
            "retain_citation_links.py",
            "retain_citation_text.py",
            "pdf_citation_links.py",
            "pdf_dual_export.py",
            "retain_ink.py",
            "retain_geometry.py",
            "retain_title.py",
            "retain_flow_anchor.py",
            "retain_baseline.py",
            "retain_numbered_rows.py",
            "numbered_rows.py",
            "body_rows.py",
            "paragraph_indent.py",
            "pdf_geometry.py",
            "pdf_navigation.py",
            "pdf_outline.py",
            "pdf_destinations.py",
            "pdf_link_geometry.py",
            "pdf_panel_annotations.py",
            "pdf_panel_forms.py",
            "pdf_page_boundaries.py",
            "pdf_optional_content.py",
            "pdf_optional_merge.py",
            "retain_source_layers.py",
            "retain_overlay_marks.py",
            "retain_layer_masks.py",
            "retain_audit.py",
            "retain_math.py",
            "retain_quality.py",
        )
    ]
    files += [
        Path(__file__).with_name("retain_invariants.py"),
        repo / "backend/fonts/SourceHanSerifSC-Regular.otf",
        repo / "backend/scripts/services/rendering/layout/vertical_flow.py",
        repo / "backend/scripts/services/rendering/typst/overlay_flow.py",
    ]
    return digest(
        {
            "source": file_digest(spec["source"]),
            "pages": pages,
            "selected": spec.get("selected_pages"),
            "layout": spec.get("dual_layout", "side_by_side"),
            "preserved": spec.get("preserved_regions", []),
            "delivery_mode": spec.get("delivery_mode", "quality"),
            "code_dependencies": {
                str(p.name): file_digest(p) for p in files if p.exists()
            },
            "renderer": "eacf62beca74e9f195890484352d34c04eca74c2",
            "typst": "0.15.1",
            "quality": spec.get("quality_version"),
        }
    )


def _run_renderer(spec, output, cancel):
    repo, python, typst = runtime_paths()
    for path in (
        repo / "backend/scripts/runtime/pipeline/render_stage.py",
        python,
        typst,
    ):
        if not path.exists():
            raise RuntimeError(f"RetainPDF 本地依赖未安装：{path}")
    output = Path(output)
    key = _render_key(spec)
    folder = cache_root() / "renders" / key
    meta = folder / "manifest.json"
    if spec.get("delivery_mode") == "direct":
        direct_meta = folder / "direct-render-manifest.json"
        if not spec.get("ignore_render_cache"):
            try:
                record = json.loads(direct_meta.read_text())
                if (
                    record.get("mode") == "direct"
                    and record.get("key") == key
                    and all(
                        (folder / f"{kind}.pdf").is_file()
                        and file_digest(folder / f"{kind}.pdf") == record.get(kind)
                        for kind in ("mono", "dual")
                    )
                ):
                    for kind in ("mono", "dual"):
                        shutil.copyfile(folder / f"{kind}.pdf", spec[kind])
                    atomic_json(output / "retain-spec.json", spec)
                    return True
            except (OSError, ValueError, KeyError, TypeError):
                pass
        _run_renderer_uncached(spec, output, cancel)
        rendered = {}
        for kind in ("mono", "dual"):
            path = Path(spec[kind])
            if not path.is_file():
                raise RuntimeError(f"RetainPDF 未生成 {kind} PDF")
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{kind}.pdf"
            shutil.copyfile(path, folder / name)
            rendered[kind] = file_digest(folder / name)
        if not spec.get("ignore_render_cache"):
            atomic_json(direct_meta, {"mode": "direct", "key": key, **rendered})
        return False
    if not spec.get("ignore_render_cache") and meta.exists():
        try:
            record = json.loads(meta.read_text())
            if record["key"] == key and all(
                (folder / name).is_file() and file_digest(folder / name) == sha
                for name, sha in record["files"].items()
            ):
                for kind in ("mono", "dual"):
                    shutil.copyfile(folder / (kind + ".pdf"), spec[kind])
                q = json.loads((folder / "quality-report.json").read_text())
                q["render_cache_hit"] = True
                atomic_json(output / "quality-report.json", q)
                (output / "retain-work").mkdir(exist_ok=True)
                atomic_json(output / "retain-work/render-quality.json", q)
                atomic_json(output / "retain-spec.json", spec)
                for page in q["pages"]:
                    atomic_json(
                        output
                        / "page-quality"
                        / f"page-{page['page']:04d}"
                        / "quality-report.json",
                        page,
                    )
                return
        except (OSError, ValueError, KeyError):
            pass
    _run_renderer_uncached(spec, output, cancel)
    qpath = output / "quality-report.json"
    if not qpath.exists():
        return
    q = json.loads(qpath.read_text())
    if q.get("hard_failure"):
        return
    folder.mkdir(parents=True, exist_ok=True)
    copied = {}
    for page, layer in q.get("translation_layers", {}).items():
        path = Path(layer["path"])
        name = "layer-" + digest(str(path))[:16] + ".pdf"
        if not path.is_file():
            return
        if name not in copied:
            shutil.copyfile(path, folder / name)
            copied[name] = file_digest(folder / name)
        layer["path"] = str(folder / name)
    for kind in ("mono", "dual"):
        name = kind + ".pdf"
        shutil.copyfile(spec[kind], folder / name)
        copied[name] = file_digest(folder / name)
    atomic_json(folder / "quality-report.json", q)
    copied["quality-report.json"] = file_digest(folder / "quality-report.json")
    atomic_json(meta, {"key": key, "files": copied})


def _run_renderer_uncached(spec, output, cancel):
    repo, python, typst = runtime_paths()
    for path in (
        repo / "backend/scripts/runtime/pipeline/render_stage.py",
        python,
        typst,
    ):
        if not path.exists():
            raise RuntimeError(f"RetainPDF 本地依赖未安装：{path}")
    spec_path = output / "retain-spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2))
    env = dict(
        os.environ,
        TYPST_BIN=str(typst),
        TYPST_REPAIR_LLM_ENABLED="0",
        OUTPUT_ROOT=str(output / "retain-work"),
        RETAIN_PDF_FONT_PATH=str(repo / "backend/fonts/SourceHanSerifSC-Regular.otf"),
    )
    log_path = output / "retain-render.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [
                str(python),
                str(Path(__file__).with_name("retain_worker.py")),
                str(spec_path),
                str(repo),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        start = time.monotonic()
        try:
            while proc.poll() is None:
                _cancel(cancel)
                if time.monotonic() - start > 900:
                    raise TimeoutError(
                        "RetainPDF 排版超过 15 分钟，请检查 retain-render.log"
                    )
                time.sleep(0.2)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
            raise
    if proc.returncode:
        detail = log_path.read_text(errors="replace")[-1600:]
        raise RuntimeError(f"RetainPDF 排版失败：{detail}")


def _translate_retain_impl(
    source,
    output,
    translator_class,
    *,
    envs,
    lang_in,
    lang_out,
    pages=None,
    prompt="",
    threads=4,
    ignore_cache=False,
    dual_layout="side_by_side",
    cancel_event=None,
    progress=None,
    prepared_document=None,
    term_library=None,
):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    progress = _progress_reporter(progress)
    progress.cache_hits = 0
    progress.pages_completed = 0
    progress.failed_blocks = 0
    started = time.perf_counter()
    repo, python, typst = runtime_paths()
    if not all(
        p.exists()
        for p in (
            repo / "backend/scripts/runtime/pipeline/render_stage.py",
            python,
            typst,
        )
    ):
        raise RuntimeError("RetainPDF 本地依赖未安装")
    translator = translator_class(
        lang_in,
        lang_out,
        "",
        envs=envs,
        prompt=Template(prompt) if prompt else None,
        ignore_cache=True,
    )
    translator.strict_output = True
    from pdf2zh.term_library import builtin_library, TermLibrary, supports_direction

    term_library = builtin_library() if term_library is None else term_library
    if not supports_direction(lang_in, lang_out):
        term_library = TermLibrary()
    translator.term_library = term_library
    translator.add_cache_impact_parameters("term_library", term_library.fingerprint)
    if translator_class.__name__ == "OllamaTranslator":
        import ollama

        ollama_host = (
            getattr(translator, "envs", {}).get("OLLAMA_HOST")
            or os.environ.get("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        )
        translator.client = ollama.Client(host=ollama_host, timeout=180)
        if getattr(translator, "is_hy_mt2", False):
            # Paragraphs are bounded to 850 source characters. Keep this local
            # backend's budget independent of concurrent whole-paper tuning.
            translator.options.update(
                num_ctx=int(os.environ.get("PDF2ZH_RETAIN_CONTEXT", "4096")),
                num_predict=int(os.environ.get("PDF2ZH_RETAIN_OUTPUT_LIMIT", "2048")),
            )
            if os.environ.get("PDF2ZH_RETAIN_GPU_LAYERS"):
                translator.options["num_gpu"] = int(
                    os.environ["PDF2ZH_RETAIN_GPU_LAYERS"]
                )
            for key, value in translator.options.items():
                translator.add_cache_impact_parameters(key, value)
    translator.add_cache_impact_parameters("retain_strict_output", True)
    translator.add_cache_impact_parameters(
        "retain_local_bridge", RETAIN_TRANSLATION_CACHE_BRIDGE
    )
    translator.add_cache_impact_parameters("local_translation_prompt", prompt)
    page_total = (
        len(prepared_document[1])
        if prepared_document is not None
        else _selected_page_count(source, pages)
    )
    progress.pages = page_total
    progress.event(
        "parse",
        completed=0,
        total=page_total,
        pages=page_total,
        message="开始解析 PDF 文字层",
        legacy_value=0,
    )
    if prepared_document is None:
        source_hash, selected, items, skipped, layout_hit = prepare_local_document(
            source, pages, cancel_event, ignore_cache=ignore_cache, progress=progress
        )
    else:
        source_hash, selected, items, skipped, layout_hit = prepared_document
        if source_hash != file_digest(source):
            raise ValueError("预解析后原 PDF 已变化，请重新翻译")
    page_total = len(selected)
    progress.pages = page_total

    snapshot = output / ".retain-source.pdf"
    shutil.copyfile(source, snapshot)
    if file_digest(snapshot) != source_hash:
        raise ValueError("解析时原 PDF 已变化，请重新翻译")
    parsed = time.perf_counter()
    progress.event(
        "parse",
        completed=page_total,
        total=page_total,
        pages=page_total,
        message=(
            "解析完成（版面缓存命中）"
            if layout_hit
            else (
                "解析完成（使用预解析文档）"
                if prepared_document is not None
                else "解析完成"
            )
        ),
        legacy_value=0.1,
        layout_cache_hit=bool(layout_hit),
    )
    tasks = [item for page in items.values() for item in page]
    if not tasks:
        raise ValueError(
            "所选页面未找到可翻译正文；仅图表页面会按原文保留，扫描件需先 OCR"
        )
    progress.cache_hits = 0
    progress.failed_blocks = 0
    page_task_counts = {}
    for item in tasks:
        source_page = int(item.get("page_idx", -1))
        page_task_counts[source_page] = page_task_counts.get(source_page, 0) + 1
    selected_indices = set(selected)
    completed_pages = set(selected_indices - set(page_task_counts))
    progress.pages_completed = len(completed_pages)
    progress.event(
        "translate",
        completed=0,
        total=len(tasks),
        pages=page_total,
        message=f"开始翻译 {len(tasks)} 个段落",
        legacy_value=0.1,
        pages_completed=len(completed_pages),
    )
    results = {}
    model_identity = getattr(translator, "model", "")
    if translator_class.__name__ == "OllamaTranslator":
        import requests, uuid

        try:
            response = requests.get(
                envs["OLLAMA_HOST"].rstrip("/") + "/api/tags", timeout=3
            )
            response.raise_for_status()
            name = (
                model_identity if ":" in model_identity else model_identity + ":latest"
            )
            model_identity = next(
                m["digest"] for m in response.json()["models"] if m["name"] == name
            )
        except (requests.RequestException, KeyError, StopIteration, ValueError):
            # Unknown model identity must never reuse a previous model's output.
            model_identity = "unverified-" + uuid.uuid4().hex
    direct_mode = True
    fingerprint = digest(
        {
            "source": source_hash,
            "version": (
                DIRECT_TRANSLATION_CACHE_NAMESPACE
                if direct_mode
                else QUALITY_CACHE_NAMESPACE
            ),
            "delivery_mode": "direct" if direct_mode else "quality",
            "parser": PARSER_VERSION,
            "model": model_identity,
            "trusted_terms": TRUSTED_TERMS,
            "term_library": term_library.fingerprint,
            "translator": translator_class.__name__,
            "host": envs.get("OLLAMA_HOST", ""),
            "options": getattr(translator, "options", {}),
            "languages": [lang_in, lang_out],
            "prompt": prompt,
            "default_parameters": getattr(
                getattr(translator, "cache", None), "params", {}
            ),
            "endpoints": {
                k: v for k, v in envs.items() if re.search(r"(HOST|BASE|URL|MODEL)$", k)
            },
        }
    )
    checkpoint = (
        cache_root() / "direct-translations"
        if direct_mode
        else cache_root() / "translations"
    ) / fingerprint
    translator.chunk_checkpoint = (
        cache_root() / "direct-chunks" if direct_mode else cache_root() / "chunks"
    ) / fingerprint
    if direct_mode:
        translator.direct_chunk_checkpoint = translator.chunk_checkpoint
    translator.read_chunk_cache = not ignore_cache
    translator.resource_warning_event = getattr(cancel_event, "soft_backoff", None)
    cache_hits = 0
    page_completed_counts = {}
    page_failed_counts = {}
    failed_blocks = 0
    stop = Event()

    class CombinedCancel:
        def is_set(self):
            return stop.is_set() or bool(cancel_event and cancel_event.is_set())

    item_cancel = CombinedCancel()
    translator.cancellation_event = item_cancel

    def checked(item):
        from pdf2zh.inline_codes import inline_code_counts

        key = digest({"text": item["source_text"], "math": item.get("inline_math", [])})
        path = checkpoint / f"{key}.json"
        _cancel(cancel_event)
        if direct_mode:
            checkpoint_scope = digest(
                {
                    "namespace": DIRECT_TRANSLATION_CACHE_NAMESPACE,
                    "source": source_hash,
                    "inference": translation_inference(
                        translator_class,
                        translator,
                        envs,
                        prompt,
                        lang_in,
                        lang_out,
                        model_identity=model_identity,
                    ),
                    "item": item["source_text"],
                    "math": item.get("inline_math", []),
                }
            )
            if not ignore_cache and path.is_file():
                try:
                    record = json.loads(path.read_text())
                    candidate = record["translated_text"]
                    if (
                        record.get("key") == checkpoint_scope
                        and isinstance(candidate, str)
                        and candidate.strip()
                        and record.get("integrity")
                        == digest([checkpoint_scope, candidate])
                        and inline_code_counts(candidate)
                        == inline_code_counts(item["source_text"])
                    ):
                        return {
                            **item,
                            "translated_text": candidate,
                            "quality": {},
                            "cache_hit": True,
                        }
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            translated_text, direct_info = translate_direct(
                item["source_text"],
                translator,
                lang_out=lang_out,
                cancel=item_cancel,
                term_library=term_library,
                chunk_cache=translator.direct_chunk_checkpoint,
                read_cache=not ignore_cache,
            )
            if not translated_text.strip():
                raise ValueError(f"空译文：{item['item_id']}")
            if not direct_info.get("source_fragments_preserved"):
                atomic_json(
                    path,
                    {
                        "key": checkpoint_scope,
                        "translated_text": translated_text,
                        "direct_info": direct_info,
                        "integrity": digest([checkpoint_scope, translated_text]),
                    },
                )
            return {
                **item,
                "translated_text": translated_text,
                "quality": {},
                "cache_hit": False,
                "direct_info": direct_info,
            }
        scope = {
            "source": source_hash,
            "text": item["source_text"],
            "math": item.get("inline_math", []),
            "parser": PARSER_VERSION,
            "quality": QUALITY_VERSION,
            "inference": translation_inference(
                translator_class,
                translator,
                envs,
                prompt,
                lang_in,
                lang_out,
                model_identity=model_identity,
            ),
        }
        approved = cache_root() / "confirmed-translations" / f"{digest(scope)}.json"
        if not ignore_cache and approved.exists():
            try:
                record = json.loads(approved.read_text())
                candidate = record["candidate"]
                if (
                    record["scope"] == scope
                    and record["integrity"] == digest([scope, candidate])
                    and candidate["status"] == "accepted"
                    and candidate.get("source") == item["source_text"]
                    and candidate.get("source_sha256") == source_hash
                    and validate_cached_translation(
                        item["source_text"],
                        candidate["candidate"],
                        candidate.get("quality"),
                        lang_out=lang_out,
                        term_library=term_library,
                    )
                ):
                    quality = refresh_translation_warnings(
                        item["source_text"],
                        candidate["candidate"],
                        candidate["quality"],
                        lang_out=lang_out,
                    )
                    return {
                        **item,
                        "translated_text": candidate["candidate"],
                        "quality": quality,
                        "cache_hit": True,
                        "human_confirmed": True,
                    }
            except (OSError, ValueError, KeyError):
                pass
        if not ignore_cache and path.exists():
            try:
                record = json.loads(path.read_text())
                if (
                    record.get("key") == key
                    and record.get("translated_text")
                    and record.get("integrity")
                    == digest([record["translated_text"], record.get("quality")])
                    and validate_cached_translation(
                        item["source_text"],
                        record["translated_text"],
                        record.get("quality"),
                        lang_out=lang_out,
                        term_library=term_library,
                    )
                ):
                    quality = refresh_translation_warnings(
                        item["source_text"],
                        record["translated_text"],
                        record["quality"],
                        lang_out=lang_out,
                    )
                    return {**item, **record, "quality": quality, "cache_hit": True}
            except (ValueError, KeyError, OSError):
                pass
            # A corrupt paragraph must not poison or silently bypass its chunks.
            prepared_source, _, _, _ = prepare_translation_source(
                item["source_text"], lang_out, term_library=term_library
            )
            for chunk in translator.chunk_checkpoint.glob("*.json"):
                try:
                    chunk_source = json.loads(chunk.read_text()).get("source", "")
                    if chunk_source and chunk_source in prepared_source:
                        chunk.unlink()
                except (OSError, ValueError):
                    pass
        try:
            result = _translate_item(
                item, translator, item_cancel, lang_out, term_library=term_library
            )
        except ValueError as exc:
            if direct_mode:
                raise
            atomic_json(
                output / f"quality-failure-{item['item_id']}.json",
                {
                    "item": item["item_id"],
                    "source": getattr(exc, "source", item["source_text"]),
                    "target": getattr(exc, "target", ""),
                    "error": str(exc),
                },
            )
            return {
                **item,
                "translated_text": "",
                "quality": {"warnings": [], "failure": str(exc)},
                "failed": True,
            }

        _cancel(cancel_event)
        if True:  # Ignore reads during fresh runs, but retain validated checkpoints.
            atomic_json(
                path,
                {
                    "key": key,
                    "translated_text": result["translated_text"],
                    "quality": result["quality"],
                    "integrity": digest([result["translated_text"], result["quality"]]),
                },
            )
        return result

    from pdf2zh.retain_resources import PhaseLease

    with (
        __import__("contextlib").nullcontext(),
        concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(int(threads), 4))
        ) as pool,
    ):
        futures = [pool.submit(checked, item) for item in tasks]
        try:
            for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
                _cancel(cancel_event)
                item = future.result()
                cache_hits += bool(item.get("cache_hit"))
                results[item["item_id"]] = item
                source_page = int(item.get("page_idx", -1))
                page_completed_counts[source_page] = (
                    page_completed_counts.get(source_page, 0) + 1
                )
                if item.get("failed"):
                    failed_blocks += 1
                    page_failed_counts[source_page] = (
                        page_failed_counts.get(source_page, 0) + 1
                    )
                if (
                    source_page in page_task_counts
                    and page_completed_counts[source_page]
                    == page_task_counts[source_page]
                ):
                    if page_failed_counts.get(source_page, 0) == 0:
                        completed_pages.add(source_page)
                progress.event(
                    "translate",
                    completed=len(results),
                    total=len(tasks),
                    page=(source_page + 1) if source_page >= 0 else None,
                    pages=page_total,
                    message=(
                        f"段落已完成：{item['item_id']}"
                        + (
                            "（缓存命中）"
                            if item.get("cache_hit")
                            else "（翻译校验失败）" if item.get("failed") else ""
                        )
                    ),
                    legacy_value=0.1 + 0.65 * n / len(tasks),
                    cache_hits=cache_hits,
                    pages_completed=len(completed_pages),
                    failed_blocks=failed_blocks,
                    paragraph_id=item["item_id"],
                    cache_hit=bool(item.get("cache_hit")),
                )
                atomic_json(
                    output / "retain-progress.json",
                    {
                        "version": QUALITY_VERSION,
                        "fingerprint": fingerprint,
                        "completed": len(results),
                        "total": len(tasks),
                        "cache_hits": cache_hits,
                        "stage": "translate",
                        "page": (source_page + 1) if source_page >= 0 else None,
                        "pages": page_total,
                        "pages_completed": len(completed_pages),
                        "paragraph_id": item["item_id"],
                        "failed_blocks": failed_blocks,
                    },
                )
        except BaseException:
            stop.set()
            raise
        finally:
            for future in futures:
                future.cancel()
    progress.event(
        "translate",
        completed=len(results),
        total=len(tasks),
        pages=page_total,
        message="段落翻译阶段完成",
        legacy_value=progress.value,
        cache_hits=cache_hits,
        pages_completed=len(completed_pages),
        failed_blocks=failed_blocks,
    )
    if tasks and failed_blocks >= len(tasks):
        failures_by_page = {}
        for item in tasks:
            page = int(item.get("page_idx", -1)) + 1
            result = results.get(item["item_id"], {})
            failures_by_page.setdefault(page, []).append(
                {
                    "paragraph_id": item["item_id"],
                    "type": "missing_translation",
                    "source": "translation_rules",
                    "severity": "critical",
                    "round": 0,
                    "status": "failed",
                    "evidence": result.get("quality", {}).get(
                        "failure", "译文未通过校验"
                    ),
                    "source_text": item.get("source_text", ""),
                }
            )
        atomic_json(
            output / "quality-report.json",
            {
                "version": QUALITY_VERSION,
                "hard_failure": True,
                "export_status": "blocked",
                "failure_reason": "all_translation_paragraphs_failed",
                "pages": [
                    {
                        "page": page,
                        "status": "needs_human",
                        "label": "需要人工核对",
                        "visual_status": "not_reviewed",
                        "issues": issues,
                        "rendered_paragraphs": [],
                    }
                    for page, issues in sorted(failures_by_page.items())
                ],
            },
        )
        atomic_json(
            output / "retain-progress.json",
            {
                "version": QUALITY_VERSION,
                "fingerprint": fingerprint,
                "completed": len(results),
                "total": len(tasks),
                "cache_hits": cache_hits,
                "stage": "failed",
                "pages": page_total,
                "pages_completed": len(completed_pages),
                "failed_blocks": failed_blocks,
                "reason": "all_translation_paragraphs_failed",
            },
        )
        progress.event(
            "failed",
            completed=len(results),
            total=len(tasks),
            pages=page_total,
            message="所有段落翻译均未通过校验；已阻止排版导出并保留诊断",
            legacy_value=progress.value,
            cache_hits=cache_hits,
            pages_completed=len(completed_pages),
            failed_blocks=failed_blocks,
        )
        raise ValueError("所有段落翻译均未通过校验，已阻止排版导出；请查看逐段诊断文件")
    managed_host = (
        managed_ollama_host(envs)
        if translator_class.__name__ == "OllamaTranslator"
        else None
    )
    if managed_host:
        import requests

        model_name = _ollama_model_name(envs, translator)
        if not model_name:
            raise RuntimeError("无法识别本地模型名称，已停止排版以避免模型资源状态不明")
        response = requests.post(
            managed_host + "/api/generate",
            json={"model": model_name, "keep_alive": 0, "stream": False},
            timeout=30,
        )
        response.raise_for_status()
        if requests.get(managed_host + "/api/ps", timeout=3).json().get("models"):
            raise RuntimeError("项目单槽模型未释放，排版保持待处理")
    translated_pages = {
        str(index): [results[item["item_id"]] for item in page]
        for index, page in items.items()
    }
    translated = time.perf_counter()
    mono, dual = (
        output / f"{source.stem}.retain.mono.pdf",
        output / f"{source.stem}.retain.dual.pdf",
    )
    spec = {
        "source": str(snapshot),
        "mono": str(mono),
        "dual": str(dual),
        "delivery_mode": "direct",
        "dual_layout": dual_layout,
        "pages": translated_pages,
        "workers": max(1, min(4, int(threads))),
        "selected_pages": selected,
        "source_sha256": source_hash,
        "preserved_regions": skipped,
        "ledger": build_ledger(source_hash, selected, items, skipped),
        "quality_version": QUALITY_VERSION,
        "ignore_render_cache": ignore_cache,
    }
    spec["term_library"] = {
        "version": "term-library-1",
        "fingerprint": term_library.fingerprint,
        "entries": [t.record() for t in term_library.entries],
    }
    _cancel(cancel_event)
    progress.event(
        "render",
        completed=0,
        total=1,
        pages=page_total,
        message="RetainPDF 正在排版并生成 PDF",
        legacy_value=progress.value,
    )
    render_started = time.perf_counter()
    render_cache_hit = _run_renderer(spec, output, cancel_event)
    render_finished = time.perf_counter()
    if direct_mode:
        progress.event(
            "render",
            completed=1,
            total=1,
            pages=page_total,
            message="RetainPDF 排版完成",
            legacy_value=progress.value,
        )
        export_total = 2
        progress.event(
            "export",
            completed=0,
            total=export_total,
            pages=page_total,
            message="正在准备 Mono 与 Dual PDF 下载",
            legacy_value=progress.value,
        )
        for exported_count, path in enumerate((mono, dual), 1):
            with _DOCUMENT_LOCK, fitz.open(path) as doc:
                if not len(doc):
                    raise RuntimeError("RetainPDF 生成了空 PDF")
            _cancel(cancel_event)
            progress.event(
                "export",
                completed=exported_count,
                total=export_total,
                pages=page_total,
                message=f"已生成 PDF：{path.name}",
                legacy_value=0.75 + 0.24 * exported_count / export_total,
                artifact=path.name,
            )
        write_direct_export(spec, output)
        report = {
            "backend": "retain-local",
            "parser": "PyMuPDF + local DocLayout",
            "renderer": "newnol/retain-pdf-en@eacf62beca74e9f195890484352d34c04eca74c2",
            "source_sha256": source_hash,
            "delivery_mode": "direct",
            "export_status": "unverified",
            "quality_report": None,
            "direct_export": str(output / "direct-export.json"),
            "inference": {
                "translator": translator_class.__name__,
                "model": getattr(translator, "model", None),
                "options": getattr(translator, "options", {}),
                "maximum_parallel_blocks": max(1, min(4, int(threads))),
            },
            "translated_blocks": len(tasks),
            "selected_pages": [p + 1 for p in selected],
            "preserved_regions": skipped,
            "cache": {
                "layout_hit": layout_hit,
                "translation_hits": cache_hits,
                "render_hit": bool(render_cache_hit),
                "total_blocks": len(tasks),
            },
            "formula_counts": {
                "inline": sum(
                    sum(not m.get("superscript") for m in i.get("inline_math", []))
                    for i in results.values()
                ),
                "superscript_references": sum(
                    sum(bool(m.get("superscript")) for m in i.get("inline_math", []))
                    for i in results.values()
                ),
                "inline_code_retries": sum(
                    i.get("direct_info", {}).get("inline_code_retries", 0)
                    for i in results.values()
                ),
                "source_fragments_preserved": sum(
                    i.get("direct_info", {}).get("source_fragments_preserved", 0)
                    for i in results.values()
                ),
            },
            "timings": {
                "parse": parsed - started,
                "translate": translated - parsed,
                "render": render_finished - render_started,
                "total": render_finished - started,
            },
        }
        (output / "retain-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
        atomic_json(
            output / "retain-progress.json",
            {
                "version": QUALITY_VERSION,
                "fingerprint": fingerprint,
                "completed": len(results),
                "total": len(tasks),
                "cache_hits": cache_hits,
                "stage": "complete",
                "pages": page_total,
                "pages_completed": len(completed_pages),
                "failed_blocks": failed_blocks,
            },
        )
        progress.event(
            "complete",
            completed=1,
            total=1,
            pages=page_total,
            message="翻译和 Mono/Dual PDF 已导出",
            legacy_value=1,
            cache_hits=cache_hits,
            pages_completed=len(completed_pages),
            failed_blocks=failed_blocks,
            translation_blocks=len(results),
        )
        return {
            "mono": mono,
            "dual": dual,
            "quality_report": None,
            "direct_export": output / "direct-export.json",
        }
    quality_path = output / "quality-report.json"
    if not quality_path.is_file():
        atomic_json(
            quality_path,
            {
                "version": QUALITY_VERSION,
                "hard_failure": True,
                "export_status": "blocked",
                "failure_reason": "renderer_quality_report_missing",
                "pages": [],
            },
        )
        raise RuntimeError("RetainPDF 未生成逐页质检报告，已阻止未验证文件导出")
    progress.event(
        "render",
        completed=1,
        total=1,
        pages=page_total,
        message="RetainPDF 排版进程已完成",
        legacy_value=progress.value,
    )
    progress.event(
        "quality",
        completed=0,
        total=0,
        pages=page_total,
        message="正在读取逐页质检结果",
        legacy_value=progress.value,
    )
    repair_rounds = 0
    if quality_path.exists():
        before_repair = json.loads(quality_path.read_text())
        checked_pages = len(before_repair.get("pages", []))
        progress.event(
            "quality",
            completed=checked_pages,
            total=checked_pages,
            pages=page_total,
            message=f"程序质检完成：{checked_pages} 页",
            legacy_value=progress.value,
            issue_count=sum(
                len(page.get("issues", [])) for page in before_repair.get("pages", [])
            ),
            hard_failure=bool(before_repair.get("hard_failure")),
        )
        from pdf2zh.retain_audit import bounded_repair

        progress.event(
            "repair",
            completed=0,
            total=0,
            pages=page_total,
            message="检查是否需要安全的自动排版修复",
            legacy_value=progress.value,
        )
        repair_round = 1
        while repair_round <= 2:
            before = json.loads(quality_path.read_text())
            candidate, changes = bounded_repair(before, spec, round=repair_round)
            if not changes:
                if repair_round == 1:
                    repair_round = 2
                    candidate, changes = bounded_repair(
                        before, spec, round=repair_round
                    )
                    if not changes:
                        break
                else:
                    break
            progress.event(
                "repair",
                completed=repair_round - 1,
                total=0,
                pages=page_total,
                message=f"开始第 {repair_round} 轮排版修复：{len(changes)} 处候选",
                legacy_value=progress.value,
                repair_round=repair_round,
                changes=len(changes),
            )
            backup = output / f"repair-before-{repair_round}"
            backup.mkdir(exist_ok=True)
            for path in (mono, dual, quality_path):
                if path.exists():
                    shutil.copyfile(path, backup / path.name)
            _run_renderer(candidate, output, cancel_event)
            after = json.loads(quality_path.read_text())
            old_serious = {
                i["id"]
                for p in before["pages"]
                for i in p["issues"]
                if i["severity"] == "critical"
            }
            new_serious = {
                i["id"]
                for p in after["pages"]
                for i in p["issues"]
                if i["severity"] == "critical"
            }
            old_issues = sum(len(p["issues"]) for p in before["pages"])
            new_issues = sum(len(p["issues"]) for p in after["pages"])
            old_types = {
                (i["paragraph_id"], i["type"])
                for p in before["pages"]
                for i in p["issues"]
            }
            new_types = {
                (i["paragraph_id"], i["type"])
                for p in after["pages"]
                for i in p["issues"]
            }
            fallback_changes = [
                c for c in changes if c.get("action") == "fallback_preserve"
            ]
            new_regressions = {
                t for t in (new_types - old_types) if t[1] != "preserved_prose_review"
            }
            old_defects = sum(
                1
                for p in before["pages"]
                for i in p["issues"]
                if i["type"]
                in {"text_overflow", "paragraph_collision", "page_overflow"}
            )
            new_defects = sum(
                1
                for p in after["pages"]
                for i in p["issues"]
                if i["type"]
                in {"text_overflow", "paragraph_collision", "page_overflow"}
            )
            improved = (new_issues < old_issues) or (
                bool(fallback_changes) and new_defects < old_defects
            )
            accepted = (
                not (new_serious - old_serious) and not new_regressions and improved
            )
            history = {
                "round": repair_round,
                "changes": changes,
                "before": before,
                "after": after,
                "accepted": accepted,
            }
            atomic_json(output / f"repair-round-{repair_round}.json", history)
            repair_rounds = repair_round
            progress.event(
                "repair",
                completed=repair_round,
                total=0,
                pages=page_total,
                message=(
                    f"第 {repair_round} 轮排版修复已接受"
                    if accepted
                    else f"第 {repair_round} 轮排版修复已回滚"
                ),
                legacy_value=progress.value,
                repair_round=repair_round,
                accepted=accepted,
                remaining_issues=new_issues,
            )
            if accepted:
                spec = candidate
                repair_round += 1
            else:
                for path in (mono, dual, quality_path):
                    previous = backup / path.name
                    if previous.exists():
                        shutil.copyfile(previous, path)
                atomic_json(output / "retain-spec.json", spec)
                break
        progress.event(
            "repair",
            completed=repair_rounds,
            total=repair_rounds,
            pages=page_total,
            message=(
                f"自动排版修复阶段完成，共 {repair_rounds} 轮"
                if repair_rounds
                else "无需自动排版修复"
            ),
            legacy_value=progress.value,
        )
    else:
        progress.event(
            "quality",
            completed=0,
            total=0,
            pages=page_total,
            message="渲染器未生成质检报告",
            legacy_value=progress.value,
        )
        progress.event(
            "repair",
            completed=0,
            total=0,
            pages=page_total,
            message="没有质检报告，未执行自动修复",
            legacy_value=progress.value,
        )
    quality_report = (
        json.loads(quality_path.read_text()) if quality_path.exists() else None
    )
    if quality_report and quality_report.get("hard_failure"):
        for path in (mono, dual):
            if path.exists():
                path.rename(path.with_name(path.stem + ".blocked.pdf"))
        raise ValueError(
            "缺段或保护损坏：成功导出已阻止，请查看 quality-report.json 与诊断 PDF"
        )
    if quality_report and quality_report["export_status"] == "review_required":
        renamed = []
        for path in (mono, dual):
            review = path.with_name(path.stem + ".待复核.pdf")
            path.replace(review)
            renamed.append(review)
        mono, dual = renamed
    export_total = len((mono, dual))
    progress.event(
        "export",
        completed=0,
        total=export_total,
        pages=page_total,
        message="开始验证 Mono 与 Dual 导出文件",
        legacy_value=progress.value,
        pending_review=bool(
            quality_report and quality_report["export_status"] == "review_required"
        ),
    )
    for exported_count, path in enumerate((mono, dual), 1):
        with _DOCUMENT_LOCK, fitz.open(path) as doc:
            if not len(doc):
                raise RuntimeError("RetainPDF 生成空 PDF")
        progress.event(
            "export",
            completed=exported_count,
            total=export_total,
            pages=page_total,
            message=f"已验证导出文件：{path.name}",
            legacy_value=0.75 + 0.24 * exported_count / export_total,
            artifact=path.name,
            pending_review=bool(
                quality_report and quality_report["export_status"] == "review_required"
            ),
        )
    report = {
        "backend": "retain-local",
        "parser": "PyMuPDF + local DocLayout",
        "renderer": "newnol/retain-pdf-en@eacf62beca74e9f195890484352d34c04eca74c2",
        "source_sha256": source_hash,
        "export_status": (
            quality_report["export_status"] if quality_report else "legacy_unverified"
        ),
        "quality_report": str(quality_path),
        "inference": {
            "translator": translator_class.__name__,
            "model": getattr(translator, "model", None),
            "options": getattr(translator, "options", {}),
            "maximum_parallel_blocks": max(1, min(4, int(threads))),
        },
        "translated_blocks": len(tasks),
        "selected_pages": [p + 1 for p in selected],
        "preserved_regions": skipped,
        "cache": {
            "layout_hit": layout_hit,
            "translation_hits": cache_hits,
            "render_hit": bool(
                quality_report and quality_report.get("render_cache_hit")
            ),
            "total_blocks": len(tasks),
        },
        "quality": {
            "version": QUALITY_VERSION,
            "checked_blocks": len(results),
            "inline_formulas": sum(
                sum(not m.get("superscript") for m in i.get("inline_math", []))
                for i in results.values()
            ),
            "superscript_references": sum(
                sum(bool(m.get("superscript")) for m in i.get("inline_math", []))
                for i in results.values()
            ),
            "retries": sum(
                i.get("quality", {}).get("retries", 0)
                for i in results.values()
                if not i.get("cache_hit")
            ),
            "warnings": [
                {"item": i["item_id"], "warnings": i["quality"]["warnings"]}
                for i in results.values()
                if i.get("quality", {}).get("warnings")
            ],
            "semantic_review": "required",
            "render": json.loads(
                (output / "retain-work/render-quality.json").read_text()
            ),
        },
        "limitations": [
            "仅文字层 PDF；扫描件需另接 OCR",
            "图表内部和独立公式保留原文",
            "行内公式依据原 PDF 字体与坐标识别；仍需人工核验",
            "结构检查不能证明语义无误",
        ],
        "timings": {
            "parse": parsed - started,
            "translate": translated - parsed,
            "render": time.perf_counter() - translated,
            "total": time.perf_counter() - started,
        },
    }
    (output / "retain-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    atomic_json(
        output / "retain-progress.json",
        {
            "version": QUALITY_VERSION,
            "fingerprint": fingerprint,
            "completed": len(results),
            "total": len(tasks),
            "cache_hits": cache_hits,
            "stage": "complete",
            "pages": page_total,
            "pages_completed": len(completed_pages),
            "failed_blocks": failed_blocks,
        },
    )
    progress.event(
        "complete",
        completed=1,
        total=1,
        pages=page_total,
        message="翻译、质检与 Mono/Dual 导出完成",
        legacy_value=1,
        cache_hits=cache_hits,
        pages_completed=len(completed_pages),
        failed_blocks=failed_blocks,
        translation_blocks=len(results),
        repair_rounds=repair_rounds,
    )
    return {"mono": mono, "dual": dual, "quality_report": quality_path}


def translate_retain(
    source,
    output,
    translator_class,
    *,
    envs,
    lang_in,
    lang_out,
    pages=None,
    prompt="",
    threads=4,
    ignore_cache=False,
    dual_layout="side_by_side",
    cancel_event=None,
    progress=None,
    prepared_document=None,
    term_library=None,
):
    from pdf2zh.retain_resources import (
        ResourceMonitor,
        ResourcePolicy,
        ResourcePauseRequested,
        process_tree_rss_bytes,
        process_tree_physical_footprint_bytes,
    )

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # A new attempt may reuse this directory. Keep old PDFs on disk, while
    # preventing a failed or interrupted attempt from advertising them anew.
    from pdf2zh.retain_direct import MANIFEST_NAME, SCHEMA

    atomic_json(
        out / MANIFEST_NAME,
        {"schema": SCHEMA, "delivery_mode": "direct", "export_status": "processing"},
    )
    progress = _progress_reporter(progress)
    resource_policy = ResourcePolicy.for_runtime()
    progress.pages = (
        len(prepared_document[1])
        if prepared_document is not None
        else _selected_page_count(source, pages)
    )
    is_ollama = translator_class.__name__ == "OllamaTranslator"
    managed_host = managed_ollama_host(envs) if is_ollama else None

    def rss(pid):
        total = process_tree_rss_bytes(pid)
        model_pid = read_model_process_id() if is_ollama else None
        return (
            total + process_tree_rss_bytes(model_pid)
            if model_pid is not None
            else total
        )

    def physical(pid):
        value = process_tree_physical_footprint_bytes(pid)
        model_pid = read_model_process_id() if is_ollama else None
        if model_pid is None or value is None:
            return value
        remote = process_tree_physical_footprint_bytes(model_pid)
        return value + remote if remote is not None else None

    from contextlib import nullcontext
    from pdf2zh.retain_resources import PhaseLease, PhaseBusy

    phase = (
        nullcontext()
        if getattr(translator_class, "manages_phase", False)
        else PhaseLease(
            stage="translate_layout", timeout=0.5, cancel_event=cancel_event
        )
    )
    if isinstance(phase, PhaseLease):
        phase_queue_reported = False
        while True:
            try:
                phase.acquire()
                break
            except PhaseBusy:
                if not phase_queue_reported:
                    progress.event(
                        "queued",
                        completed=0,
                        total=0,
                        pages=progress.pages,
                        message="等待本地模型阶段资源锁",
                        legacy_value=progress.value,
                        reason="another protected model phase is active",
                    )
                    atomic_json(
                        out / "retain-progress.json",
                        {
                            "stage": "queued",
                            "reason": "another protected model phase is active",
                            "completed": 0,
                            "total": 0,
                            "pages": progress.pages,
                        },
                    )
                    phase_queue_reported = True
    with phase:
        from pdf2zh.retain_resources import read_system_memory_pressure

        if resource_policy.should_wait_for_pressure(read_system_memory_pressure()):
            queue_monitor = ResourceMonitor(
                rss_reader=rss, physical_reader=physical, policy=resource_policy
            ).start()
            queued_event_sent = False
            try:
                while resource_policy.should_wait_for_pressure(
                    read_system_memory_pressure()
                ):
                    if not queued_event_sent:
                        progress.event(
                            "queued",
                            completed=0,
                            total=0,
                            pages=progress.pages,
                            message="等待系统内存压力恢复；翻译模型尚未加载",
                            legacy_value=progress.value,
                            reason="system memory pressure not normal; model has not been loaded",
                        )
                        queued_event_sent = True
                    atomic_json(
                        out / "retain-progress.json",
                        {
                            "stage": "queued",
                            "reason": "system memory pressure not normal; model has not been loaded",
                            "completed": 0,
                            "total": 0,
                            "pages": progress.pages,
                        },
                    )
                    _cancel(cancel_event)
                    if queue_monitor.paused:
                        atomic_json(
                            out / "retain-progress.json",
                            {
                                "stage": "paused",
                                "progress_stage": "resource_paused",
                                "reason": queue_monitor.pause_reason,
                                "model_loaded": False,
                                "resume": "same source/config with cache enabled",
                                "completed": 0,
                                "total": 0,
                                "pages": progress.pages,
                            },
                        )
                        progress.event(
                            "resource_paused",
                            completed=0,
                            total=0,
                            pages=progress.pages,
                            message="资源保护已暂停；翻译模型尚未加载",
                            legacy_value=progress.value,
                            reason=queue_monitor.pause_reason,
                            model_loaded=False,
                            resume="same source/config with cache enabled",
                        )
                        raise ResourcePauseRequested(
                            "加载前资源保护暂停，模型未加载；任务已保留："
                            + str(queue_monitor.pause_reason)
                        )
                    time.sleep(0.5)
            finally:
                queue_monitor.stop()
                queue_monitor.write_jsonl(out / "queue-resources.jsonl")
                atomic_json(
                    out / "queue-resources-summary.json", queue_monitor.summary()
                )
        from pdf2zh.retain_quality import ModelCoolingRequired

        soft_backoff = Event()
        warning_started = [None]

        def sample(row):
            if (
                row.memory_pressure_level == resource_policy.warning_pressure_level
                and resource_policy.warning_pressure_seconds is not None
            ):
                if warning_started[0] is None:
                    warning_started[0] = time.monotonic()
                soft_backoff.set()  # Finish the current checked chunk, then release promptly.
            else:
                warning_started[0] = None
                soft_backoff.clear()

        monitor = ResourceMonitor(
            rss_reader=rss,
            physical_reader=physical,
            on_sample=sample,
            policy=resource_policy,
        ).start()

        class GuardCancel:
            def is_set(self):
                return monitor.paused or bool(cancel_event and cancel_event.is_set())

        guard = GuardCancel()
        guard.soft_backoff = (
            soft_backoff
            if resource_policy.warning_pressure_seconds is not None and managed_host
            else None
        )
        cooling_round = 0
        read_cache = ignore_cache
        try:
            while True:
                try:
                    return _translate_retain_impl(
                        source,
                        out,
                        translator_class,
                        envs=envs,
                        lang_in=lang_in,
                        lang_out=lang_out,
                        pages=pages,
                        prompt=prompt,
                        threads=threads,
                        ignore_cache=read_cache,
                        dual_layout=dual_layout,
                        cancel_event=guard,
                        progress=progress,
                        prepared_document=prepared_document,
                        term_library=term_library,
                    )
                except ModelCoolingRequired:
                    import requests

                    cooling_round += 1
                    progress.event(
                        "queued",
                        completed=0,
                        total=0,
                        pages=progress.pages,
                        message="正在释放翻译模型并等待资源冷却",
                        legacy_value=progress.value,
                        reason="model cooling requested",
                        cooling_round=cooling_round,
                    )
                    model_name = _ollama_model_name(
                        envs,
                        translator_class=translator_class,
                        lang_in=lang_in,
                        lang_out=lang_out,
                    )
                    if not model_name:
                        raise RuntimeError("无法识别本地模型名称，已停止冷却重试")
                    ollama_host = (
                        envs.get("OLLAMA_HOST")
                        or os.environ.get("OLLAMA_HOST")
                        or "http://127.0.0.1:11434"
                    ).rstrip("/")
                    response = requests.post(
                        ollama_host + "/api/generate",
                        json={"model": model_name, "keep_alive": 0, "stream": False},
                        timeout=30,
                    )
                    response.raise_for_status()
                    checkpoint = out / "retain-progress.json"
                    record = (
                        json.loads(checkpoint.read_text())
                        if checkpoint.exists()
                        else {}
                    )
                    atomic_json(
                        checkpoint,
                        {
                            **record,
                            "stage": "cooling",
                            "cooling_round": cooling_round,
                            "reason": "warning; checkpoint validated chunks before model reload",
                        },
                    )
                    while resource_policy.should_wait_for_pressure(
                        monitor.pressure_reader()
                    ):
                        _cancel(guard)
                        time.sleep(0.25)
                    monitor.raise_if_paused()
                    soft_backoff.clear()
                    warning_started[0] = None
                    read_cache = False
        except (
            concurrent.futures.CancelledError,
            InterruptedError,
            ResourcePauseRequested,
        ):
            if monitor.paused:
                path = out / "retain-progress.json"
                checkpoint = json.loads(path.read_text()) if path.exists() else {}
                atomic_json(
                    path,
                    {
                        **checkpoint,
                        "stage": "paused",
                        "progress_stage": "resource_paused",
                        "reason": monitor.pause_reason,
                        "resume": "same source/config with cache enabled",
                    },
                )
                progress.event(
                    "resource_paused",
                    completed=0,
                    total=0,
                    pages=progress.pages,
                    message="资源保护已暂停；断点和已校验段落已保留",
                    legacy_value=progress.value,
                    reason=monitor.pause_reason,
                    model_loaded=None,
                    interrupted_stage=progress.last_stage,
                    resume="same source/config with cache enabled",
                )
                raise ResourcePauseRequested(
                    "资源阈值触发，已保存断点：" + str(monitor.pause_reason)
                )
            raise
        finally:
            release_error = None
            if managed_host:
                import requests

                model_name = _ollama_model_name(
                    envs,
                    translator_class=translator_class,
                    lang_in=lang_in,
                    lang_out=lang_out,
                )
                if not model_name:
                    release_error = "无法解析模型名称，跳过显式卸载"
                else:
                    try:
                        response = requests.post(
                            managed_host + "/api/generate",
                            json={
                                "model": model_name,
                                "keep_alive": 0,
                                "stream": False,
                            },
                            timeout=30,
                        )
                        response.raise_for_status()
                    except requests.RequestException as exc:
                        release_error = str(exc)
            monitor.stop()
            monitor.write_jsonl(out / "resources.jsonl")
            atomic_json(
                out / "resources-summary.json",
                {
                    **monitor.summary(),
                    "cooling_rounds": cooling_round,
                    "model_release_error": release_error,
                },
            )


class LayoutPrefetch:
    """Parse one paper ahead while the current paper uses local inference.

    Single parse worker + layout lock keep ONNX memory and CPU bounded.
    Translations remain independent and are never sent by this worker.
    """

    def __init__(self, sources, pages, cancel_event):
        self.sources = [Path(p).resolve() for p in sources]
        self.pages = pages
        self.cancel_event = cancel_event
        self.stop = Event()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.index = 0
        self._submit()

    def is_set(self):
        return self.stop.is_set() or bool(
            self.cancel_event and self.cancel_event.is_set()
        )

    def _submit(self):
        if self.index < len(self.sources) and not self.is_set():
            self.future = self.pool.submit(
                prepare_local_document, self.sources[self.index], self.pages, self
            )

    def consume(self, source):
        if (
            self.index >= len(self.sources)
            or Path(source).resolve() != self.sources[self.index]
        ):
            return
        future = self.future
        self.index += 1
        self.future = None
        try:
            if future is not None:
                return future.result()
        finally:
            self._submit()

    def close(self):
        self.stop.set()
        if self.future is not None:
            self.future.cancel()
        self.pool.shutdown(wait=True, cancel_futures=True)
