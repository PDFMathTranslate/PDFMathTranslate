"""Versioned source ledger and conservative translation-layer quality checks.

A rule pass is never a semantic acceptance. All coordinates are PDF points.
This module also runs inside the isolated renderer, without importing pdf2zh.
"""

import builtins
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import unicodedata
import fitz


def numeric_module():
    import importlib.util

    if not hasattr(numeric_module, "module"):
        spec = importlib.util.spec_from_file_location(
            "retain_render_invariants", Path(__file__).with_name("retain_invariants.py")
        )
        numeric_module.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(numeric_module.module)
    return numeric_module.module


VERSION = "retain-audit-8"
TOLERANCE = 1.0
HARD = {
    "missing_node",
    "missing_translation",
    "missing_rendered_text",
    "unattributed_rendered_text",
    "protected_token_mismatch",
    "formula_damage",
    "number_damage",
    "unit_damage",
    "preserved_text_covered",
    "added_formula_delimiters",
    "chemical_charge_mismatch",
}


def area(rect):
    return max(0, rect.width) * max(0, rect.height)


def caption_font_floor(item):
    """Allow a constrained caption to use its native print size down to 7 pt."""
    try:
        size = float(item.get("source_font_size_pt") or 8.0)
    except (TypeError, ValueError):
        return 8.0
    return max(7.0, min(8.0, size)) if math.isfinite(size) and size > 0 else 8.0


def preserved_horizontal_rules(page, covers=(), *, display_frame=False):
    """Individual thin rules can disappear from clustered drawing obstacles."""
    rules = []
    try:
        drawings = page.get_drawings()
    except (RuntimeError, ValueError, AttributeError):
        return rules
    for drawing in drawings:
        rect = fitz.Rect(drawing["rect"])
        if display_frame:
            rect *= page.rotation_matrix
        if (
            not all(math.isfinite(v) for v in rect)
            or rect.width < 40
            or rect.height > 3
        ):
            continue
        # Stroke paths can have zero geometric height but still paint ink.
        stroke = (
            float(drawing.get("width") or 0)
            if drawing.get("type") in {"s", "fs"}
            else 0
        )
        rect = fitz.Rect(rect.x0, rect.y0 - stroke / 2, rect.x1, rect.y1 + stroke / 2)
        if area(rect) <= 0:
            continue
        if any(area(rect & fitz.Rect(cover)) >= area(rect) * 0.9 for cover in covers):
            continue
        value = list(rect)
        if value not in rules:
            rules.append(value)
    return rules


LABELS = {
    "rules_pass": "通过规则检查（不代表语义正确）",
    "needs_visual": "需要视觉复核",
    "needs_human": "需要人工核对",
}


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def source_node(
    page, block, line, raw, *, role="paragraph", disposition="translate", reason=None
):
    text = "".join(s["text"] for s in raw["spans"])
    return {
        "node_id": f"p{page+1}-b{block}-l{line}",
        "page": page + 1,
        "block": block,
        "span": [line, line + 1],
        "original": text,
        "bbox": list(raw["bbox"]),
        "reading_order": [page, block, line],
        "role": role,
        "source_font_pt": min((s["size"] for s in raw["spans"]), default=0),
        "disposition": disposition,
        "reason": reason,
    }


def build_ledger(source_hash, selected, items, skipped):
    nodes, paragraphs = [], []
    for page in sorted(items):
        for item in items[page]:
            members = item.get("source_nodes", [])
            nodes.extend(
                {**n, "paragraph_id": item["item_id"], "status": "pending"}
                for n in members
            )
            paragraphs.append(
                {
                    k: deepcopy(item.get(k))
                    for k in (
                        "item_id",
                        "page_idx",
                        "source_text",
                        "bbox",
                        "layout_role",
                        "source_nodes",
                        "inline_math",
                        "logical_id",
                        "continuation",
                    )
                }
            )
            if "layout_frame" in item:
                paragraphs[-1]["layout_frame"] = item["layout_frame"]
    for skip in skipped:
        nodes.extend(
            {**n, "paragraph_id": None, "status": "preserved"}
            for n in skip.get("source_nodes", [])
        )
    ids = [n["node_id"] for n in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source node identity")
    return {
        "version": VERSION,
        "source_sha256": source_hash,
        "selected_pages": [i + 1 for i in selected],
        "nodes": sorted(nodes, key=lambda n: n["reading_order"]),
        "paragraphs": paragraphs,
        "integrity": fingerprint([nodes, paragraphs]),
    }


def link_continuations(items, page_sizes):
    """Conservative logical links keep original per-page anchors intact.

    Ambiguous return anchors always fall back to per-page translation; the
    manifest records that fallback so it cannot appear as a confirmed merge.
    """
    logical = []
    for page in sorted(items):
        if page + 1 not in items or not items[page] or not items[page + 1]:
            continue
        a, b = items[page][-1], items[page + 1][0]
        wa, ha = page_sizes[page]
        wb, hb = page_sizes[page + 1]
        ar, br = fitz.Rect(a["bbox"]), fitz.Rect(b["bbox"])
        if a["layout_role"] != "paragraph" or b["layout_role"] != "paragraph":
            continue
        if (
            ar.y1 < ha * 0.75
            or br.y0 > hb * 0.27
            or abs(ar.x0 - br.x0) > 25
            or abs(ar.width - br.width) > 40
        ):
            continue
        if re.search(r"[.!?:]\s*$", a["source_text"]) or not re.match(
            r"^[a-z]", b["source_text"]
        ):
            continue
        identifier = "logical-" + fingerprint([a["item_id"], b["item_id"]])[:16]
        record = {
            "logical_id": identifier,
            "anchors": [a["item_id"], b["item_id"]],
            "source_text": a["source_text"] + " " + b["source_text"],
            "strategy": "page_fallback",
            "reason": "page anchors require human verification",
            "global_markers": [
                "{v" + str(int(fingerprint(i["item_id"])[:12], 16)) + "}"
                for i in (a, b)
            ],
        }
        logical.append(record)
        for item in (a, b):
            item["logical_id"] = identifier
            item["continuation"] = record
    return logical


EXPECTED = {
    "missing_node": "Each source node has exactly one recorded translated or policy-preserved destination.",
    "missing_translation": "Each translatable paragraph has complete checked translation.",
    "missing_rendered_text": "The independent translation layer contains every translated character.",
    "unattributed_rendered_text": "Every rendered span belongs to a single authorized paragraph box.",
    "number_damage": "The original numeric values remain unchanged.",
    "unit_damage": "The original units and their association remain intact.",
    "formula_damage": "Every protected formula marker has its own original rendered asset.",
    "protected_token_mismatch": "Every protection marker survives exactly once as required.",
    "page_overflow": "Rendered ink remains inside the page within 1 pt tolerance.",
    "text_overflow": "Rendered ink fits its authorized content/cover box.",
    "paragraph_collision": "Different paragraphs do not overlap beyond 1 pt tolerance.",
    "protected_region_covered": "Translation covers do not obscure figures, tables or standalone formulae.",
    "preserved_text_covered": "Translation masks must not erase policy-preserved bibliography text.",
    "added_formula_delimiters": "Do not add literal braces around protected scientific formulae.",
    "chemical_charge_mismatch": "Preserve source-attested chemical charge signs.",
    "preserved_rule_collision": "Translated ink must not cross a preserved source-page separator rule.",
    "small_font": "Body font is at least 9 pt; footnotes at least 7 pt.",
    "cross_page_fallback": "Ambiguous page anchors keep original nodes and require human alignment review.",
    "preserved_prose_review": "Check prose intentionally kept in the source language because a safe rectangular translation mask was not available.",
}


def complete_issue_record(problem, page):
    problem.setdefault("source_page", page)
    problem.setdefault(
        "expected_behavior",
        EXPECTED.get(
            problem["type"],
            "Compare the cited source assertion and target evidence; human acceptance required.",
        ),
    )
    problem.setdefault("actual_result", problem.get("evidence"))
    return problem


def issue(
    item, kind, evidence, *, region=None, severity="warning", source="program", round=0
):
    return {
        "id": fingerprint([item.get("item_id"), kind, evidence, region])[:20],
        "paragraph_id": item.get("item_id"),
        "type": kind,
        "source": source,
        "evidence": evidence,
        "actual_result": evidence,
        "expected_behavior": EXPECTED.get(
            kind,
            "Compare the source assertion with translation; human review required.",
        ),
        "source_page": (
            int(re.search(r"p(\d+)-", item.get("item_id") or "").group(1))
            if re.search(r"p(\d+)-", item.get("item_id") or "")
            else item.get("page_idx", 0) + 1
        ),
        "original_evidence": item.get("source_text", ""),
        "region": region or item.get("bbox"),
        "severity": severity,
        "round": round,
        "status": "open",
    }


def rect_outside(rect, bounds):
    a, b = fitz.Rect(rect), fitz.Rect(bounds)
    return (
        a.x0 < b.x0 - TOLERANCE
        or a.y0 < b.y0 - TOLERANCE
        or a.x1 > b.x1 + TOLERANCE
        or a.y1 > b.y1 + TOLERANCE
    )


def _page_has_large_background_image(page, coverage_ratio_threshold=0.75):
    """Mirror the pinned RetainPDF image-page decision for redaction padding."""
    page_area = max(area(fitz.Rect(page.rect)), 1.0)
    try:
        images = page.get_images(full=True)
    except Exception:
        return True
    for image in images:
        if not image:
            continue
        try:
            rects = page.get_image_rects(image[0])
        except Exception:
            return True
        for rect in rects:
            rect = fitz.Rect(rect)
            if (
                not rect.is_empty
                and area(rect & page.rect) / page_area >= coverage_ratio_threshold
            ):
                return True
    return False


def _renderer_mask_bbox(rect, *, image_page=False):
    """Match the pinned RetainPDF paragraph-mask expansion in PDF points."""
    rect = fitz.Rect(rect)
    if image_page:
        return fitz.Rect(rect.x0 - 2.5, rect.y0 - 6.0, rect.x1 + 2.5, rect.y1 + 3.0)
    return fitz.Rect(rect.x0 - 1.5, rect.y0 - 1.0, rect.x1 + 1.5, rect.y1 + 1.0)


def _formula_position_matches(
    item, observation, marker, page_rect, protected_region=None
):
    """Require inline math in its paragraph and protected math in its source slot."""
    source_bbox = marker.get("source_bbox") or marker.get("bbox")
    if not source_bbox:
        return False
    try:
        source = fitz.Rect(source_bbox)
        page = fitz.Rect(page_rect)
        content = fitz.Rect(observation.get("content_bbox") or item.get("bbox"))
        cover = fitz.Rect(observation.get("cover_bbox") or item.get("bbox"))
        authorized = content | cover
        authorized = fitz.Rect(
            authorized.x0 - TOLERANCE,
            authorized.y0 - TOLERANCE,
            authorized.x1 + TOLERANCE,
            authorized.y1 + TOLERANCE,
        )
        if source.is_empty or area(source) <= 0:
            return False
        # The pinned renderer's 1.8 x 1.2 pt formula mask pad is relevant only
        # when a standalone source equation must be re-emitted in-place.
        source_near = fitz.Rect(
            source.x0 - 1.8, source.y0 - 1.2, source.x1 + 1.8, source.y1 + 1.2
        )
        protected_near = None
        if protected_region is not None:
            region = fitz.Rect(protected_region)
            if area(source & region) <= 0:
                return False
            protected_near = fitz.Rect(
                region.x0 - 1.8, region.y0 - 1.2, region.x1 + 1.8, region.y1 + 1.2
            )
    except (TypeError, ValueError, RuntimeError):
        return False
    page_idx = item.get("page_idx")
    if page_idx is None:
        m_pid = re.search(r"p(\d+)-", item.get("item_id") or "")
        page_idx = int(m_pid.group(1)) - 1 if m_pid else 0
    token = str(marker.get("token", "")).strip("{}")
    asset = str(marker.get("asset") or (f"math-{page_idx}-{token}" if token else ""))
    for position in observation.get("formula_positions", []):
        if not isinstance(position, dict):
            continue
        position_asset = str(position.get("asset") or "")
        if not (
            (asset and position_asset == asset)
            or (
                token
                and re.search(
                    r"(?:^|[-_])" + re.escape(token) + r"(?:$|[-_])", position_asset
                )
            )
        ):
            continue
        try:
            rendered = fitz.Rect(position.get("bbox"))
        except (TypeError, ValueError, RuntimeError):
            continue
        if rendered.is_empty or area(rendered) <= 0 or rect_outside(rendered, page):
            continue
        rend_area = area(rendered)
        if rend_area <= 0:
            continue
        overlap = area(rendered & authorized)
        if overlap / rend_area < 0.95:
            continue
        if protected_region is not None:
            source_overlap = area(rendered & source_near)
            if source_overlap / rend_area < 0.95:
                continue
        if protected_near is not None:
            prot_overlap = area(rendered & protected_near)
            if prot_overlap / rend_area < 0.95:
                continue
        return True
    return False


def _formula_reemitted(item, observation, protected_region, page_rect):
    """Only forgive a covered source formula if its asset is redrawn in place."""
    region = fitz.Rect(protected_region)
    for marker in item.get("inline_math", []):
        source_bbox = marker.get("source_bbox") or marker.get("bbox")
        if not source_bbox:
            continue
        try:
            if area(fitz.Rect(source_bbox) & region) <= 0:
                continue
        except (TypeError, ValueError, RuntimeError):
            continue
        token = str(marker.get("token", "")).strip("{}")
        page_idx = item.get("page_idx")
        if page_idx is None:
            m_pid = re.search(r"p(\d+)-", item.get("item_id") or "")
            page_idx = int(m_pid.group(1)) - 1 if m_pid else 0
        asset = marker.get("asset") or (f"math-{page_idx}-{token}" if token else None)
        m_with_asset = {**marker, "asset": asset} if asset else marker
        if _formula_position_matches(
            item, observation, m_with_asset, page_rect, region
        ):
            return True
    return False


def _invisible_control_span(span, alpha, image_size):
    """Ignore only non-printable extraction artifacts that have no rendered ink."""
    text = span.get("text", "")
    if not text or any(character.isprintable() for character in text):
        return False
    rect = fitz.Rect(span.get("bbox", (0, 0, 0, 0)))
    width, height = image_size
    crop = (
        max(0, int(rect.x0 * 2)),
        max(0, int(rect.y0 * 2)),
        min(width, int(rect.x1 * 2 + 1)),
        min(height, int(rect.y1 * 2 + 1)),
    )
    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        return True
    return alpha.crop(crop).getbbox() is None


_ATTRIBUTION_PUNCTUATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u2035": "'",
        "\u02bc": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)


def canonical_fragment(text):
    """Normalize typography before matching extracted PDF spans to target text."""
    text = unicodedata.normalize("NFKC", re.sub(r"\{v\d+\}", "", text))
    return re.sub(r"\s+", "", text.translate(_ATTRIBUTION_PUNCTUATION))


def page_quality(
    page_number,
    page_rect,
    items,
    observations,
    preserved=(),
    *,
    orphan_spans=(),
    preserved_rules=(),
    round=0,
    image_page=False,
):
    problems = []
    observed = {o["paragraph_id"]: o for o in observations}
    geometry = []
    for number, span in enumerate(orphan_spans, 1):
        item = {
            "item_id": f"p{page_number}-orphan-{number}",
            "page_idx": page_number - 1,
            "source_text": span.get("text", ""),
            "bbox": span.get("bbox"),
        }
        problems.append(
            issue(
                item,
                "unattributed_rendered_text",
                {
                    "text": span.get("text", ""),
                    "bbox": span.get("bbox"),
                    "reason": "rendered span does not overlap any authorized paragraph content box",
                },
                region=span.get("bbox"),
                severity="critical",
                round=round,
            )
        )
    for item in items:
        o = observed.get(item["item_id"])
        target = item.get("translated_text", "")
        for error in numeric_module().formula_surface_errors(
            item["source_text"], target
        ):
            problems.append(
                issue(
                    item,
                    error,
                    "source/target scientific surface differs",
                    severity="critical",
                    round=round,
                )
            )
        if not target.strip():
            problems.append(
                issue(
                    item,
                    "missing_translation",
                    "empty translation",
                    severity="critical",
                    round=round,
                )
            )
        if Counter(re.findall(r"\{v\d+\}", item["source_text"])) != Counter(
            re.findall(r"\{v\d+\}", target)
        ):
            problems.append(
                issue(
                    item,
                    "protected_token_mismatch",
                    "source and translated formula marker counts differ",
                    severity="critical",
                    round=round,
                )
            )
        if o is None:
            problems.append(
                issue(
                    item,
                    "missing_rendered_text",
                    "paragraph absent from translation-only layer",
                    severity="critical",
                    round=round,
                )
            )
            continue
        expected = Counter(
            c
            for c in unicodedata.normalize("NFKC", re.sub(r"\{v\d+\}", "", target))
            if c.isalnum()
        )
        actual = Counter(
            c for c in unicodedata.normalize("NFKC", o.get("text", "")) if c.isalnum()
        )
        missing = sum((expected - actual).values())
        # Literal digits are checked in the translation layer as well as at
        # inference time. Formula markers are native SVGs, never plain text.
        invariant = numeric_module()
        source_numbers = invariant.numeric_values(re.sub(r"\{v\d+\}", "", target))
        rendered_numbers = invariant.numeric_values(o.get("text", ""))
        if source_numbers - rendered_numbers:
            problems.append(
                issue(
                    item,
                    "number_damage",
                    dict(source_numbers - rendered_numbers),
                    severity="critical",
                    round=round,
                )
            )
        plain_target = re.sub(r"\{v\d+\}", "", target)
        for unit in ("mg/kg", "mg/mL", "μM", "mM", "°C", "%"):
            if re.sub(r"\s+", "", plain_target).count(unit) > re.sub(
                r"\s+", "", o.get("text", "")
            ).count(unit):
                problems.append(
                    issue(
                        item,
                        "unit_damage",
                        {"unit": unit},
                        severity="critical",
                        round=round,
                    )
                )
        if invariant.numeric_unit_pairs(plain_target) - invariant.numeric_unit_pairs(
            o.get("text", "")
        ):
            problems.append(
                issue(
                    item,
                    "unit_damage",
                    "rendered numeric/unit association changed",
                    severity="critical",
                    round=round,
                )
            )
        for proof in item.get("quality", {}).get("checked_chunks", []):
            if invariant.numeric_unit_pairs(
                proof["source"]
            ) - invariant.numeric_unit_pairs(proof["target"]):
                problems.append(
                    issue(
                        item,
                        "unit_damage",
                        "checked translation numeric/unit association changed",
                        severity="critical",
                        round=round,
                    )
                )
            if proof.get("errors") or proof.get("integrity") != fingerprint(
                [proof["source"], proof["target"]]
            ):
                problems.append(
                    issue(
                        item,
                        "number_damage",
                        "translation invariant proof is invalid",
                        severity="critical",
                        round=round,
                    )
                )
        if missing:
            problems.append(
                issue(
                    item,
                    "missing_rendered_text",
                    {
                        "missing_alphanumeric_chars": missing,
                        "characters": dict(expected - actual),
                    },
                    severity="critical",
                    round=round,
                )
            )
        if o.get("unassigned"):
            problems.append(
                issue(
                    item,
                    "ambiguous_render_attribution",
                    "overlapping paragraph anchors prevent unique text assignment",
                    round=round,
                )
            )
        floor = (
            7
            if item.get("layout_role") == "footnote"
            else 8 if item.get("layout_role") == "caption" else 9
        )
        if item.get("layout_role") == "caption":
            native_floor = caption_font_floor(item)
            if o.get("minimum_font_pt") == native_floor:
                floor = native_floor
        override_floor = item.get("render_override", {}).get("minimum_font_pt")
        if override_floor is not None and item.get("layout_role") not in {
            "footnote",
            "caption",
            "heading",
        }:
            # A bounded repair may lower one congested body block to the same
            # readable floor already used for captions. Never let document
            # input choose an arbitrary tiny font.
            floor = max(8.0, min(floor, float(override_floor)))
        if o.get("font_size_pt", 0) < floor - 0.05:
            problems.append(
                issue(
                    item,
                    "small_font",
                    {"actual_pt": o.get("font_size_pt"), "minimum_pt": floor},
                    round=round,
                )
            )
        bounds = o.get("actual_bbox")
        if bounds:
            if rect_outside(bounds, page_rect):
                problems.append(
                    issue(
                        item,
                        "page_overflow",
                        {"actual": bounds},
                        region=bounds,
                        round=round,
                    )
                )
            if rect_outside(
                bounds, list(fitz.Rect(o["content_bbox"]) | fitz.Rect(o["cover_bbox"]))
            ):
                problems.append(
                    issue(
                        item,
                        "text_overflow",
                        {"actual": bounds, "content": o["content_bbox"]},
                        region=bounds,
                        round=round,
                    )
                )
            geometry.append((item, o, fitz.Rect(bounds)))
        else:
            problems.append(
                issue(
                    item,
                    "missing_rendered_text",
                    "no text span in layer",
                    severity="critical",
                    round=round,
                )
            )
        for m in item.get("inline_math", []):
            token = str(m.get("token", "")).strip("{}")
            asset = m.get("asset") or (
                f"math-{item.get('page_idx', page_number - 1)}-{token}"
                if token
                else None
            )
            marker = {**m, "asset": asset} if asset else m
            if not asset or not _formula_position_matches(item, o, marker, page_rect):
                problems.append(
                    issue(
                        item,
                        "formula_damage",
                        {
                            "reason": "native formula asset is missing, outside the page, or outside its paragraph",
                            "asset": asset,
                            "source_bbox": m.get("source_bbox") or m.get("bbox"),
                        },
                        severity="critical",
                        round=round,
                    )
                )
        for warning in item.get("quality", {}).get("warnings", []):
            problems.append(
                issue(
                    item,
                    warning,
                    "source assertion requires human comparison",
                    source="translation_rules",
                    round=round,
                )
            )
        if item.get("continuation"):
            problems.append(
                issue(
                    item,
                    "cross_page_fallback",
                    item["continuation"],
                    source="parser",
                    round=round,
                )
            )
    for i, (a, oa, ra) in enumerate(geometry):
        for rule in preserved_rules:
            overlap = ra & fitz.Rect(rule)
            if area(overlap) > 4:
                problems.append(
                    issue(
                        a,
                        "preserved_rule_collision",
                        {"source_rule": rule},
                        region=list(overlap),
                        round=round,
                    )
                )
        for b, ob, rb in geometry[i + 1 :]:
            overlap = ra & rb
            if overlap.width > TOLERANCE and overlap.height > TOLERANCE:
                problems.append(
                    issue(
                        a,
                        "paragraph_collision",
                        {"other": b["item_id"]},
                        region=list(overlap),
                        round=round,
                    )
                )
        for p in preserved:
            if p.get("reason") not in {
                "figure",
                "table",
                "isolate_formula",
                "bibliography",
            }:
                continue
            mask_bbox = _renderer_mask_bbox(oa["cover_bbox"], image_page=image_page)
            overlap = mask_bbox & fitz.Rect(p["bbox"])
            if overlap.width > TOLERANCE and overlap.height > TOLERANCE:
                if p.get("reason") == "bibliography":
                    problems.append(
                        issue(
                            a,
                            "preserved_text_covered",
                            {"region_type": "bibliography"},
                            region=list(overlap),
                            severity="critical",
                            round=round,
                        )
                    )
                elif p.get("reason") == "isolate_formula":
                    if _formula_reemitted(a, oa, p["bbox"], page_rect):
                        continue
                    problems.append(
                        issue(
                            a,
                            "formula_damage",
                            {
                                "region_type": "isolate_formula",
                                "reason": "translation mask covers a protected formula without a matching re-emitted formula asset",
                                "source_region": p["bbox"],
                            },
                            region=list(overlap),
                            severity="critical",
                            round=round,
                        )
                    )
                else:
                    problems.append(
                        issue(
                            a,
                            "protected_region_covered",
                            {"region_type": p["reason"]},
                            region=list(overlap),
                            round=round,
                        )
                    )
    human = any(
        p["type"] in HARD
        or p["source"] == "translation_rules"
        or p["type"] == "cross_page_fallback"
        for p in problems
    )
    status = "needs_human" if human else "needs_visual" if problems else "rules_pass"
    return {
        "page": page_number,
        "status": status,
        "label": LABELS[status],
        "semantic_acceptance": "not_asserted",
        "visual_status": "not_reviewed",
        "issues": problems,
        "rendered_paragraphs": observations,
        "page_rect": list(page_rect),
        "hard_failure": any(p["type"] in HARD for p in problems),
    }


def document_quality(spec, layer_paths, render_blocks, formula_positions=None):
    reports = []
    for key, items in spec["pages"].items():
        index = int(key)
        layer = layer_paths.get(index)
        observations = []
        with fitz.open(spec["source"]) as source:
            source_page = source[index]
            bounds = source_page.rect
            image_page = _page_has_large_background_image(source_page)
            rules = preserved_horizontal_rules(
                source_page, [b["cover_bbox"] for b in render_blocks.get(index, [])]
            )
        if layer:
            with fitz.open(layer[0]) as doc:
                page = doc[layer[1]]
                from PIL import Image

                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=True)
                alpha = Image.frombytes(
                    "RGBA", (pix.width, pix.height), pix.samples
                ).getchannel("A")
                spans = [
                    s
                    for b in page.get_text("dict")["blocks"]
                    for l in b.get("lines", [])
                    for s in l["spans"]
                ]
                images = [b for b in page.get_text("dict")["blocks"] if b["type"] == 1]
                blocks = render_blocks.get(index, [])
                # Assign only by geometric overlap. A nearest-y fallback sends
                # same-baseline text from the opposite column into this box,
                # producing false overflow/collision attribution.
                assigned = {i["item_id"]: [] for i in items}
                ambiguous = set()
                orphan_spans = []
                for span in spans:
                    if _invisible_control_span(span, alpha, (pix.width, pix.height)):
                        continue
                    sr = fitz.Rect(span["bbox"])
                    fragment = canonical_fragment(span.get("text", ""))
                    matches = []
                    for block in blocks:
                        content = fitz.Rect(block["content_bbox"]) | fitz.Rect(
                            block["cover_bbox"]
                        )
                        expanded = fitz.Rect(
                            content.x0 - TOLERANCE,
                            content.y0 - TOLERANCE,
                            content.x1 + TOLERANCE,
                            content.y1 + TOLERANCE,
                        )
                        overlap = area(sr & expanded)
                        item = next(
                            i for i in items if i["item_id"] == block["paragraph_id"]
                        )
                        if overlap > 0 and fragment in canonical_fragment(
                            item.get("translated_text", "")
                        ):
                            matches.append((block, overlap))
                    if not matches:
                        # Overflow text still belongs to its paragraph. Recover
                        # it only inside the same column and when its literal
                        # glyph sequence occurs in that paragraph's source
                        # program; never use full-page nearest-y attribution.
                        owners = []
                        for block in blocks:
                            region = fitz.Rect(block["content_bbox"]) | fitz.Rect(
                                block["cover_bbox"]
                            )
                            width = max(
                                0, min(sr.x1, region.x1) - max(sr.x0, region.x0)
                            )
                            if (
                                width < max(1, sr.width) * 0.8
                                or sr.y0 < region.y0 - TOLERANCE
                            ):
                                continue
                            item = next(
                                i
                                for i in items
                                if i["item_id"] == block["paragraph_id"]
                            )
                            if fragment and fragment in canonical_fragment(
                                item.get("translated_text", "")
                            ):
                                owners.append((block, max(0, sr.y0 - region.y1)))
                        owners.sort(key=lambda pair: pair[1])
                        if (
                            owners
                            and owners[0][1] <= 72
                            and (
                                len(owners) == 1
                                or owners[1][1] > owners[0][1] + TOLERANCE
                            )
                        ):
                            assigned[owners[0][0]["paragraph_id"]].append(span)
                        else:
                            orphan_spans.append(
                                {"text": span.get("text", ""), "bbox": list(sr)}
                            )
                        continue
                    ranked = sorted(
                        matches,
                        key=lambda pair: (
                            -pair[1],
                            abs(sr.y0 - pair[0]["content_bbox"][1]),
                            pair[0]["content_bbox"][0],
                        ),
                    )
                    best_area = ranked[0][1]
                    if len(ranked) > 1 and ranked[1][1] >= best_area * 0.5:
                        ambiguous.update(pair[0]["paragraph_id"] for pair in ranked[:2])
                    assigned[ranked[0][0]["paragraph_id"]].append(span)
                for block in blocks:
                    ident = block["paragraph_id"]
                    ss = assigned.get(ident, [])
                    box = None
                    for s in ss:
                        box = (
                            fitz.Rect(s["bbox"])
                            if box is None
                            else box | fitz.Rect(s["bbox"])
                        )
                    if box:
                        # Font ascent/descent rectangles include empty space.
                        # Record the ink boundary in the independent raster layer.
                        crop = (
                            max(0, int(box.x0 * 2)),
                            max(0, int(box.y0 * 2)),
                            min(pix.width, int(box.x1 * 2 + 1)),
                            min(pix.height, int(box.y1 * 2 + 1)),
                        )
                        if crop[2] > crop[0] and crop[3] > crop[1]:
                            ink = alpha.crop(crop).getbbox()
                            if ink:
                                box = fitz.Rect(
                                    (crop[0] + ink[0]) / 2,
                                    (crop[1] + ink[1]) / 2,
                                    (crop[0] + ink[2]) / 2,
                                    (crop[1] + ink[3]) / 2,
                                )
                    positions = [
                        list(b["bbox"])
                        for b in images
                        if area(fitz.Rect(b["bbox"]) & fitz.Rect(block["content_bbox"]))
                        > 0
                    ]
                    if formula_positions is not None:
                        item = next(i for i in items if i["item_id"] == ident)
                        positions = []
                        for m in item.get("inline_math", []):
                            token = str(m.get("token", "")).strip("{}")
                            asset = m.get("asset") or (
                                f"math-{item.get('page_idx', index)}-{token}"
                                if token
                                else None
                            )
                            if asset and asset in formula_positions:
                                positions.extend(
                                    [
                                        {"asset": asset, "bbox": b}
                                        for b in formula_positions.get(asset, [])
                                    ]
                                )
                    if box is None:
                        for p in positions:
                            fb = fitz.Rect(p["bbox"] if isinstance(p, dict) else p)
                            if not fb.is_empty:
                                box = fb if box is None else (box | fb)
                    sizes = [s["size"] for s in ss]
                    ys = sorted(set(round(s["bbox"][1], 2) for s in ss))
                    font_pt = (
                        min(sizes)
                        if sizes
                        else (block.get("requested_font_pt", 9.0) if positions else 0)
                    )
                    observations.append(
                        {
                            **block,
                            "text": " ".join(s["text"] for s in ss),
                            "actual_bbox": list(box) if box else None,
                            "font_size_pt": font_pt,
                            "actual_line_step_pt": min(
                                (b - a for a, b in zip(ys, ys[1:]) if b - a > 1),
                                default=None,
                            ),
                            "formula_positions": positions,
                            "unassigned": ident in ambiguous,
                        }
                    )
        preserved = [
            p for p in spec.get("preserved_regions", []) if p["page"] == index + 1
        ]
        report = page_quality(
            index + 1,
            bounds,
            items,
            observations,
            preserved,
            orphan_spans=orphan_spans if layer else (),
            preserved_rules=rules,
            round=spec.get("repair_round", 0),
            image_page=image_page,
        )
        for region in preserved:
            if region.get("reason") in {
                "author_contribution",
                "unsafe_rectangular_mask_overlap",
                "unsafe_inline_math_overflow",
            }:
                evidence = (
                    {
                        "reason": "legacy preservation of author contribution prose; reparse required"
                    }
                    if region.get("reason") == "author_contribution"
                    else (
                        {
                            "reason": "source prose retained because inline formulas cannot safely fit within paragraph bounds at readable font floor",
                            "paragraph_id": region.get("paragraph_id"),
                        }
                        if region.get("reason") == "unsafe_inline_math_overflow"
                        else {
                            "reason": "source prose retained to protect an overlapping figure/table",
                            "protected_region_type": region.get(
                                "protected_region_type"
                            ),
                            "protected_region_bbox": region.get(
                                "protected_region_bbox"
                            ),
                            "overlap_bbox": region.get("overlap_bbox"),
                        }
                    )
                )
                report["issues"].append(
                    issue(
                        {
                            "item_id": f"preserved-p{index+1}-"
                            + fingerprint([region["bbox"], region.get("text", "")])[
                                :12
                            ],
                            "source_text": region.get("text", ""),
                            "bbox": region["bbox"],
                        },
                        "preserved_prose_review",
                        evidence,
                        source="policy",
                    )
                )
                report["status"] = "needs_human"
                report["label"] = LABELS["needs_human"]
        reports.append(report)
    ledger = deepcopy(spec.get("ledger", {}))
    by_id = {i["item_id"]: i for items in spec["pages"].values() for i in items}
    for node in ledger.get("nodes", []):
        if node.get("disposition") == "preserve":
            node["status"] = "preserved"
            continue
        # A node with a checked non-empty translation has a destination even
        # when another invariant (number, formula, or rendered fit) blocks the
        # document. Do not inflate that paragraph failure into a missing-node
        # issue for every line in the paragraph.
        item = by_id.get(node.get("paragraph_id"))
        node["status"] = (
            "translated"
            if item and item.get("translated_text", "").strip()
            else "failed"
        )
    missing = [n for n in ledger.get("nodes", []) if n["status"] == "failed"]
    for node in missing:
        p = next(p for p in reports if p["page"] == node["page"])
        p["issues"].append(
            issue(
                {
                    "item_id": node.get("paragraph_id"),
                    "source_text": node["original"],
                    "bbox": node["bbox"],
                },
                "missing_node",
                node["node_id"],
                severity="critical",
            )
        )
        p["hard_failure"] = True
        p["status"] = "needs_human"
        p["label"] = LABELS[p["status"]]
    for page in reports:
        for problem in page["issues"]:
            complete_issue_record(problem, page["page"])
    return {
        "version": VERSION,
        "source_sha256": spec.get("source_sha256"),
        "layer": "translation_only",
        "rule_pass_is_semantic_acceptance": False,
        "pages": reports,
        "ledger": ledger,
        "hard_failure": any(p["hard_failure"] for p in reports),
        "export_status": (
            "blocked"
            if any(p["hard_failure"] for p in reports)
            else (
                "review_required" if any(p["issues"] for p in reports) else "rules_pass"
            )
        ),
        "repair_history": spec.get("repair_history", []),
    }


def choose_visual_pages(report, *, fixed=False, seed=42):
    pages = report["pages"]
    flagged = {p["page"] for p in pages if p["issues"]}
    body = [
        p["page"]
        for p in pages
        if any(
            n.get("role") == "paragraph" and n["page"] == p["page"]
            for n in report.get("ledger", {}).get("nodes", [])
        )
    ]
    chosen = set(p["page"] for p in pages) if fixed else flagged
    if body:
        chosen.update([body[0], body[-1]])
    remaining = sorted(set(p["page"] for p in pages) - chosen)
    if remaining:
        chosen.add(random.Random(seed).choice(remaining))
    return sorted(chosen)


def _estimate_rendered_lines(item, obs, box, font_size, current_leading):
    text = (
        item.get("translated_text") or obs.get("text") or item.get("source_text") or ""
    ).strip()
    if not text:
        return 1
    if "\n" in text:
        explicit = len([l for l in text.split("\n") if l.strip()])
        if explicit >= 2:
            return explicit
    box_width = max(1.0, box.width)
    cjk_count = len(re.findall(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]", text))
    non_cjk_count = len(text) - cjk_count
    # Width estimate in points: CJK chars ~ 1.0 font_size, non-CJK ~ 0.55 font_size
    est_text_width = (cjk_count * 1.0 + non_cjk_count * 0.55) * font_size
    text_lines = max(1, int(math.ceil(est_text_width / max(1.0, box_width - 4.0))))

    actual = fitz.Rect(obs.get("actual_bbox", box))
    actual_height = max(1.0, actual.y1 - actual.y0)
    line_step = float(
        obs.get("actual_line_step_pt") or (font_size * (1.0 + current_leading))
    )
    geom_lines = max(1, round(actual_height / max(1.0, line_step)))

    if text_lines >= 2 and geom_lines >= 2:
        return geom_lines
    elif text_lines >= 2:
        return text_lines
    return 1


def bounded_repair(report, spec, *, round):
    """Use free space below a box or micro-adjust leading; never reduce font below floor."""
    candidate = deepcopy(spec)
    changes = []
    for page in report["pages"]:
        page_idx = page["page"] - 1
        page_key = None
        for k in (str(page_idx), page_idx, str(page["page"]), page["page"]):
            if k in candidate.get("pages", {}):
                page_key = k
                break
        if page_key is None:
            continue
        items = candidate["pages"].get(page_key, [])
        for problem in page["issues"]:
            if problem["type"] != "text_overflow":
                continue
            item = next(
                (i for i in items if i["item_id"] == problem["paragraph_id"]), None
            )
            if not item or item.get("fallback_preserved"):
                continue
            obs = next(
                (
                    o
                    for o in page["rendered_paragraphs"]
                    if o["paragraph_id"] == item["item_id"]
                ),
                None,
            )
            if not obs or not obs.get("actual_bbox"):
                continue
            box = fitz.Rect(obs["content_bbox"])
            actual = fitz.Rect(obs["actual_bbox"])
            has_math = bool(
                item.get("inline_math")
                or re.search(r"\{v\d+\}", item.get("source_text", ""))
            )

            def do_fallback():
                item["fallback_preserved"] = True
                candidate["pages"][page_key] = [
                    i
                    for i in candidate["pages"][page_key]
                    if i["item_id"] != item["item_id"]
                ]
                region = {
                    "page": page["page"],
                    "reason": "unsafe_inline_math_overflow",
                    "paragraph_id": item["item_id"],
                    "text": item.get("source_text", ""),
                    "bbox": item["bbox"],
                }
                if "layout_frame" in item:
                    region["layout_frame"] = item["layout_frame"]
                candidate.setdefault("preserved_regions", []).append(region)
                for node in candidate.get("ledger", {}).get("nodes", []):
                    if node.get("paragraph_id") == item["item_id"]:
                        node["disposition"] = "preserve"
                changes.append(
                    {
                        "paragraph_id": item["item_id"],
                        "round": round,
                        "action": "fallback_preserve",
                        "status": "candidate",
                    }
                )

            authorized = box | fitz.Rect(obs.get("cover_bbox", box))
            if (
                actual.x1 > authorized.x1 + TOLERANCE
                or actual.x0 < authorized.x0 - TOLERANCE
                or actual.y0 < authorized.y0 - TOLERANCE
            ):
                # A small right-edge overhang can be given real clearance,
                # but only after checking the complete proposed rectangle.
                # Keep the audit tolerance unchanged and re-render the result.
                if (
                    actual.y0 >= box.y0 - TOLERANCE
                    and actual.x0 >= box.x0 - TOLERANCE
                    and box.x1 + TOLERANCE < actual.x1 <= box.x1 + 3
                    and actual.y1 <= box.y1 + 40
                    and spec.get("source")
                ):
                    proposed = fitz.Rect(
                        box.x0, box.y0, actual.x1 + 1, max(box.y1, actual.y1 + 1)
                    )
                    obstacles = [
                        i["bbox"] for i in items if i["item_id"] != item["item_id"]
                    ]
                    obstacles += [
                        o["actual_bbox"]
                        for o in page["rendered_paragraphs"]
                        if o["paragraph_id"] != item["item_id"] and o.get("actual_bbox")
                    ]
                    obstacles += [
                        p["bbox"]
                        for p in candidate.get("preserved_regions", [])
                        if p["page"] == page["page"]
                    ]
                    with fitz.open(spec["source"]) as source:
                        source_page = source[page_idx]
                        obstacles += preserved_horizontal_rules(
                            source_page,
                            display_frame=item.get("layout_frame") == "display",
                        )
                        safe = not rect_outside(proposed, source_page.rect)
                    if safe and not any(
                        area(proposed & fitz.Rect(o)) > 1 for o in obstacles
                    ):
                        item["render_override"] = {
                            **item.get("render_override", {}),
                            "content_bbox": list(proposed),
                        }
                        changes.append(
                            {
                                "paragraph_id": item["item_id"],
                                "round": round,
                                "action": "right_edge_clearance",
                                "before": obs,
                                "parameters": item["render_override"],
                                "status": "candidate",
                            }
                        )
                        continue
                if round >= 2 and has_math:
                    do_fallback()
                continue
            proposed = fitz.Rect(box)
            proposed.y1 = min(box.y1 + 40, actual.y1 + 1)
            if proposed.y1 <= box.y1 + 1:
                if round >= 2 and has_math:
                    do_fallback()
                continue
            page_bounds = fitz.Rect(page["page_rect"]) if "page_rect" in page else None
            if (
                page_bounds is None
                and spec.get("source")
                and Path(spec["source"]).exists()
            ):
                try:
                    with fitz.open(spec["source"]) as src_doc:
                        page_bounds = fitz.Rect(src_doc[page["page"] - 1].rect)
                except Exception:
                    page_bounds = None
            has_page_overflow = any(
                p.get("type") == "page_overflow"
                and p.get("paragraph_id") == item["item_id"]
                for p in page.get("issues", [])
            )
            obstacles = [i["bbox"] for i in items if i["item_id"] != item["item_id"]]
            obstacles += [
                p["bbox"]
                for p in candidate.get("preserved_regions", [])
                if p["page"] == page["page"]
            ]
            obstacles += [
                o["actual_bbox"]
                for o in page["rendered_paragraphs"]
                if o["paragraph_id"] != item["item_id"] and o.get("actual_bbox")
            ]
            if spec.get("source") and Path(spec["source"]).exists():
                with fitz.open(spec["source"]) as source:
                    obstacles += preserved_horizontal_rules(
                        source[page_idx],
                        display_frame=item.get("layout_frame") == "display",
                    )
            extension = fitz.Rect(box.x0, box.y1, box.x1, proposed.y1)
            has_obstacle_collision = any(
                area(extension & fitz.Rect(o)) > 1 for o in obstacles
            )
            page_bottom_collision = bool(
                has_page_overflow
                or (
                    page_bounds
                    and (
                        proposed.y1 > page_bounds.y1 - TOLERANCE
                        or rect_outside(proposed, page_bounds)
                    )
                )
            )
            can_expand_y1 = not page_bottom_collision and not has_obstacle_collision

            role = item.get("layout_role")
            floor = 7 if role == "footnote" else 8 if role == "caption" else 9
            min_leading_floor = (
                0.30 if role == "footnote" else 0.35 if role == "caption" else 0.40
            )
            current_leading = float(
                obs.get("requested_leading_em")
                or item.get("render_override", {}).get("leading_em")
                or (0.50 if role in {"caption", "footnote"} else 0.65)
            )
            font_size = float(
                obs.get("font_size_pt") or obs.get("requested_font_pt") or floor
            )
            overflow_y = actual.y1 - box.y1
            est_lines = _estimate_rendered_lines(
                item, obs, box, font_size, current_leading
            )

            repaired = False
            # If downward expansion would collide with an obstacle or page bottom, attempt adaptive leading micro-adjustment
            if (
                not can_expand_y1
                and est_lines >= 2
                and current_leading > min_leading_floor + 0.04
            ):
                limit_y1 = (
                    (page_bounds.y1 - TOLERANCE) if page_bounds else (box.y1 + 40.0)
                )
                col_obstacles = [
                    fitz.Rect(o)
                    for o in obstacles
                    if (
                        min(box.x1, fitz.Rect(o).x1) - max(box.x0, fitz.Rect(o).x0)
                        > TOLERANCE
                    )
                    and fitz.Rect(o).y1 > box.y1 - TOLERANCE
                ]
                if col_obstacles:
                    limit_y1 = min(
                        limit_y1,
                        min(max(box.y1, o.y0) for o in col_obstacles) - TOLERANCE,
                    )
                safe_gap = max(0.0, limit_y1 - box.y1)

                needed_compression = max(0.0, overflow_y + 1.0 - safe_gap)
                gaps = est_lines - 1
                delta_leading = (
                    (needed_compression / (gaps * font_size)) if gaps > 0 else 0.15
                )
                target_leading = max(
                    min_leading_floor,
                    min(
                        current_leading - 0.04,
                        builtins.round(current_leading - delta_leading - 0.02, 2),
                    ),
                )
                max_possible_compression = (
                    gaps * (current_leading - min_leading_floor) * font_size
                )

                if (
                    needed_compression <= max_possible_compression + 1.0
                    and target_leading < current_leading
                ):
                    safe_proposed_y1 = min(box.y1 + safe_gap, proposed.y1)
                    new_box = fitz.Rect(box.x0, box.y0, box.x1, safe_proposed_y1)
                    item["render_override"] = {
                        "content_bbox": list(new_box),
                        "leading_em": target_leading,
                        "minimum_font_pt": (
                            8.0
                            if has_math
                            and role not in {"footnote", "caption", "heading"}
                            and float(item.get("source_font_size_pt") or 0) >= 8.0
                            else floor
                        ),
                        "fit_min_leading_em": (0.20 if has_math else min_leading_floor),
                    }
                    changes.append(
                        {
                            "paragraph_id": item["item_id"],
                            "round": round,
                            "action": "adaptive_leading",
                            "before": obs,
                            "parameters": item["render_override"],
                            "status": "candidate",
                        }
                    )
                    repaired = True

            elif can_expand_y1:
                item["render_override"] = {
                    "content_bbox": list(proposed),
                    "minimum_font_pt": floor,
                }
                changes.append(
                    {
                        "paragraph_id": item["item_id"],
                        "round": round,
                        "before": obs,
                        "parameters": item["render_override"],
                        "status": "candidate",
                    }
                )
                repaired = True

            if (
                not repaired
                and round == 1
                and has_math
                and role not in {"footnote", "caption", "heading"}
                and float(item.get("source_font_size_pt") or 0) >= 8.0
            ):
                # The source block can be shorter than a Chinese translation,
                # especially when citation superscripts are represented as
                # inline formula assets. Before preserving the whole source
                # paragraph, allow this one block to fit down to 8pt with
                # bounded leading. The renderer still chooses the largest
                # size that fits; this is a local lower bound, not a global
                # typography change.
                item["render_override"] = {
                    **item.get("render_override", {}),
                    "content_bbox": list(box),
                    "minimum_font_pt": 8.0,
                    "fit_min_leading_em": 0.20,
                }
                changes.append(
                    {
                        "paragraph_id": item["item_id"],
                        "round": round,
                        "action": "compact_body_fit",
                        "before": obs,
                        "parameters": item["render_override"],
                        "status": "candidate",
                    }
                )
                repaired = True

            if not repaired:
                if round >= 2 and has_math:
                    do_fallback()
                continue

    candidate["repair_round"] = round
    candidate["repair_history"] = spec.get("repair_history", []) + changes
    return candidate, changes
