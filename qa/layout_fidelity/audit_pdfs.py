"""Compare source, mono and dual PDFs with source-bound layout checks.

Use --help for the explicit coverage of a run. This is an offline QA tool,
independent of the default PDF export workflow.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import fitz
import numpy as np

PAGE_BOXES = ("rect", "mediabox", "cropbox", "trimbox", "bleedbox", "artbox")
GEOMETRY_TOLERANCE_PT = 0.01


def geometry(page):
    return {name: tuple(getattr(page, name)) for name in PAGE_BOXES} | {
        "rotation": (page.rotation,),
    }


def coordinate_delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def render_pixels(page, rect=None, *, origin=(0, 0), scale, annots=False):
    # Align the right panel to the same device pixel grid as the mono page,
    # even when the source width is fractional in PDF points.
    tx, ty = origin
    matrix = fitz.Matrix(scale, 0, 0, scale, -tx * scale, -ty * scale)
    return page.get_pixmap(matrix=matrix, clip=rect, annots=annots)


def compare_pixels(first, second):
    a = (first.x, first.y, first.width, first.height)
    b = (second.x, second.y, second.width, second.height)
    if a != b:
        return {"first_pixel_rect": a, "second_pixel_rect": b}
    if first.digest == second.digest:
        return {}
    original = np.frombuffer(first.samples_mv, dtype=np.uint8).reshape(
        first.height, first.width, 3
    )
    candidate = np.frombuffer(second.samples_mv, dtype=np.uint8).reshape(
        second.height, second.width, 3
    )
    y, x = np.nonzero(np.any(original != candidate, axis=2))
    return {
        "changed_pixels": len(x),
        "total_pixels": first.width * first.height,
        "pixel_diff_bbox": [
            int(x.min()),
            int(y.min()),
            int(x.max()) + 1,
            int(y.max()) + 1,
        ],
    }


def navigation(page):
    """Retain exact URI/GOTO identity and normalize object IDs out of the data."""
    records = []
    for link in page.get_links():
        kind = link["kind"]
        if kind == fitz.LINK_URI:
            destination = link["uri"]
        elif (
            kind == fitz.LINK_NAMED
            and link.get("nameddest")
            and isinstance(link.get("to"), fitz.Point)
        ):
            # get_links reports a named XYZ point in PDF space. Resolve its
            # URI to the same viewer coordinates used for an explicit GoTo.
            page_index, x, y = page.parent.resolve_link(
                "#nameddest=" + quote(link["nameddest"], safe="")
            )
            if page_index < 0:
                continue
            kind = fitz.LINK_GOTO
            destination = (page_index, (x, y), link.get("zoom", 0))
        elif kind == fitz.LINK_GOTO:
            point = link.get("to")
            destination = (
                link["page"],
                tuple(point) if isinstance(point, fitz.Point) else point,
                link.get("zoom", 0),
            )
        else:
            continue
        records.append((kind, destination, tuple(link["from"])))
    return list(dict.fromkeys(records))


def compare_navigation(before, after):
    # Link geometry is in the reader's reported coordinates. Use a tolerance
    # instead of rounding to a grid that can split two nearly equal values.
    remaining = list(after)
    missing = []
    for kind, dest, rect in before:
        for i, (candidate_kind, candidate_dest, candidate_rect) in enumerate(remaining):
            if candidate_kind != kind:
                continue
            if (
                kind == fitz.LINK_GOTO
                and isinstance(dest[1], tuple)
                and isinstance(candidate_dest[1], tuple)
            ):
                same_target = (
                    dest[0] == candidate_dest[0]
                    and abs(dest[2] - candidate_dest[2]) <= GEOMETRY_TOLERANCE_PT
                    and coordinate_delta(dest[1], candidate_dest[1])
                    <= GEOMETRY_TOLERANCE_PT
                )
            else:
                same_target = dest == candidate_dest
            if (
                same_target
                and coordinate_delta(rect, candidate_rect) <= GEOMETRY_TOLERANCE_PT
            ):
                remaining.pop(i)
                break
        else:
            missing.append((kind, dest, rect))
    return {"missing": missing, "added_or_moved": remaining}


def panel_links(source, document, page_index, offset, layout, panel_index):
    page = document[page_index]
    for kind, destination, rect in navigation(page):
        if kind == fitz.LINK_GOTO:
            target_page, point, zoom = destination
            if layout == "alternating":
                target_page = 2 * target_page + panel_index
            elif (
                panel_index
                and isinstance(point, tuple)
                and 0 <= target_page < len(document)
            ):
                x, y = point
                point = (x + source[target_page].rect.width, y)
            destination = (target_page, point, zoom)
        view = fitz.Rect(rect)
        if layout == "side_by_side":
            view &= page.rect
            if view.is_empty:
                continue
        x0, y0, x1, y1 = view
        yield kind, destination, (x0 + offset, y0, x1 + offset, y1)


def compare_panel_links(source, mono, dual, page_index, layout):
    def mapped(document, panel, offset=0):
        # The translated right panel's target-page offset comes from the
        # corresponding original page, which can have a different width.
        return list(panel_links(source, document, page_index, offset, layout, panel))

    if layout == "alternating":
        return {
            "source": compare_navigation(
                mapped(source, 0), navigation(dual[2 * page_index])
            ),
            "mono": compare_navigation(
                mapped(mono, 1), navigation(dual[2 * page_index + 1])
            ),
        }
    expected = mapped(source, 0) + mapped(mono, 1, source[page_index].rect.width)
    return {"both_panels": compare_navigation(expected, navigation(dual[page_index]))}


def display_rect(page, coordinates):
    """Map authored unrotated PyMuPDF region coordinates to the display."""
    return fitz.Rect(coordinates) * page.rotation_matrix


def audit_region(source_page, mono_page, check, scale):
    a = display_rect(source_page, check["bbox"])
    b = display_rect(mono_page, check["bbox"])
    if (
        a.is_empty
        or b.is_empty
        or not source_page.rect.contains(a)
        or not mono_page.rect.contains(b)
    ):
        raise ValueError(
            f"invalid protected region on page {source_page.number + 1}: {check['bbox']}"
        )
    return compare_pixels(
        render_pixels(source_page, a, scale=scale),
        render_pixels(mono_page, b, scale=scale),
    )


def audit_anchor(source_page, mono_page, check):
    def matches(page, side):
        coordinates = check.get(f"{side}_within", check.get("within"))
        clip = fitz.Rect(coordinates) if coordinates is not None else None
        return page.search_for(check[side], clip=clip)

    start = matches(source_page, "source")
    end = matches(mono_page, "target")
    if len(start) != 1 or len(end) != 1:
        return {
            "passed": False,
            "source_matches": len(start),
            "target_matches": len(end),
        }
    x = end[0].x0 - start[0].x0
    y = end[0].y0 - start[0].y0
    return {
        "passed": abs(x) <= check.get("x_tolerance_pt", 2)
        and abs(y) <= check.get("y_tolerance_pt", 2),
        "delta_pt": [round(x, 3), round(y, 3)],
        "source_bbox": tuple(start[0]),
        "target_bbox": tuple(end[0]),
    }


def _page_transparency_group(document, page):
    kind, value = document.xref_get_key(page.xref, "Group")
    if kind == "xref":
        value = document.xref_object(int(value.split()[0]), compressed=False)
    elif kind != "dict":
        return None
    # Page groups in the papers checked here use inline values (for example,
    # /CS /DeviceRGB). Do not silently leave references dangling across PDFs.
    if re.search(r"\b\d+\s+\d+\s+R\b", value):
        raise ValueError("page transparency group contains cross-document references")
    return value


def _attach_transparency_group(document, form_xref, group):
    if group is None:
        return False
    group_xref = document.get_new_xref()
    document.update_object(group_xref, group)
    document.xref_set_key(form_xref, "Group", f"{group_xref} 0 R")
    return True


def compare_embedded_composite(source, mono, dual, page_index, scale):
    """Compare a dual page with both source pages embedded at their target positions.

    This replay explains straight-page versus Form raster differences. Page
    transparency groups are page-level state, so copy them onto the Forms that
    show_pdf_page creates. When a translated page dropped the source page's
    group, use the source group as the replay context for that panel too.
    The normal panel comparisons always run first and remain in the report.
    """
    source_page = source[page_index]
    mono_page = mono[page_index]
    target = dual[page_index]
    if target.rotation:
        return {"eligible": False, "reason": "rotated_composite_page"}
    expected_width = source_page.rect.width + mono_page.rect.width
    expected_height = max(source_page.rect.height, mono_page.rect.height)
    if (
        abs(target.rect.width - expected_width) > GEOMETRY_TOLERANCE_PT
        or abs(target.rect.height - expected_height) > GEOMETRY_TOLERANCE_PT
    ):
        return {"eligible": False, "reason": "panel_geometry_mismatch"}
    if source.get_ocgs() or mono.get_ocgs() or dual.get_ocgs():
        return {"eligible": False, "reason": "optional_content_groups_present"}

    try:
        with fitz.open() as replay:
            page = replay.new_page(width=expected_width, height=expected_height)
            source_form = None
            mono_form = None
            if source_page.get_contents():
                source_form = page.show_pdf_page(source_page.rect, source, page_index)
            if mono_page.get_contents():
                offset = source_page.rect.width
                mono_form = page.show_pdf_page(
                    mono_page.rect + (offset, 0, offset, 0), mono, page_index
                )
            source_group = _page_transparency_group(source, source_page)
            mono_group = _page_transparency_group(mono, mono_page)
            if mono_group is None:
                mono_group = source_group
            transparency_groups = {
                "source": "copied" if source_group is not None else "absent",
                "mono": "absent",
            }
            if mono_form is not None and mono_group is not None:
                _attach_transparency_group(replay, mono_form, mono_group)
                transparency_groups["mono"] = (
                    "source_fallback" if mono_group is source_group else "copied"
                )
            if source_form is not None:
                _attach_transparency_group(replay, source_form, source_group)
            comparisons = {}
            for annotations, name in (
                (False, "without_annotations"),
                (True, "with_annotations"),
            ):
                expected = render_pixels(
                    page, page.rect, origin=(0, 0), scale=scale, annots=annotations
                )
                actual = render_pixels(
                    target, target.rect, origin=(0, 0), scale=scale, annots=annotations
                )
                comparisons[name] = compare_pixels(expected, actual)
    except (RuntimeError, ValueError, fitz.FileDataError) as error:
        return {"eligible": False, "reason": "form_replay_failed", "detail": str(error)}
    return {
        "eligible": True,
        "transparency_groups": transparency_groups,
        **comparisons,
        "exact_without_annotations": not comparisons["without_annotations"],
        "exact_with_annotations": not comparisons["with_annotations"],
    }


def compare_pdfs(source, mono, dual, *, layout, translated_pages, checks, scale):
    count = len(source)
    expected_dual_count = count * (2 if layout == "alternating" else 1)
    if len(mono) != count or len(dual) != expected_dual_count:
        return {
            "issues": [
                {
                    "check": "page_count",
                    "source": count,
                    "mono": len(mono),
                    "dual": len(dual),
                    "expected_dual": expected_dual_count,
                }
            ]
        }

    selected = (
        set(translated_pages)
        if translated_pages is not None
        else set(range(1, count + 1))
    )
    if not selected <= set(range(1, count + 1)):
        raise ValueError("translated pages must be within the source PDF")

    issues, anchors, diagnostics = [], [], []
    coverage = Counter()
    grouped_checks = {key: {} for key in ("protected_regions", "text_anchors")}
    for key, by_page in grouped_checks.items():
        for check in checks.get(key, []):
            if not 1 <= check["page"] <= count:
                raise ValueError(f"check page outside source PDF: {check['page']}")
            by_page.setdefault(check["page"], []).append(check)

    def record(kind, page_number, passed, **details):
        coverage[kind] += 1
        if not passed:
            issues.append({"check": kind, "page": page_number, **details})

    form_replays = {}

    def record_panel_pixels(kind, page_number, base, panel_rect, offset, page_index):
        diff = compare_pixels(
            render_pixels(base, scale=scale, annots=True),
            render_pixels(
                dual[page_index],
                panel_rect,
                origin=(offset, 0),
                scale=scale,
                annots=True,
            ),
        )
        coverage[kind] += 1
        if not diff:
            return
        if page_index not in form_replays:
            form_replays[page_index] = compare_embedded_composite(
                source, mono, dual, page_index, scale
            )
        replay = form_replays[page_index]
        if (
            replay.get("eligible")
            and replay["exact_without_annotations"]
            and replay["exact_with_annotations"]
        ):
            coverage["embedded_form_replay"] += 1
            diagnostics.append(
                {
                    "check": "verified_form_rasterization",
                    "panel_check": kind,
                    "page": page_number,
                    "straight_page_diff": diff,
                    "embedded_form_replay": replay,
                }
            )
            return
        issues.append(
            {"check": kind, "page": page_number, **diff, "embedded_form_replay": replay}
        )

    source_outline = source.get_toc()
    dual_outline = [
        [
            level,
            title,
            (
                2 * page_number - 1
                if layout == "alternating" and page_number > 0
                else page_number
            ),
        ]
        for level, title, page_number in source_outline
    ]
    for name, expected, actual in (
        ("mono_outline", source_outline, mono.get_toc()),
        ("dual_outline", dual_outline, dual.get_toc()),
    ):
        record(name, None, expected == actual, expected=expected, actual=actual)

    if source.get_page_labels():
        labels = [page.get_label() for page in source]
        dual_labels = (
            [label for label in labels for _ in range(2)]
            if layout == "alternating"
            else labels
        )
        for name, expected, document in (
            ("mono_page_labels", labels, mono),
            ("dual_page_labels", dual_labels, dual),
        ):
            actual = [page.get_label() for page in document]
            record(name, None, expected == actual, expected=expected, actual=actual)

    for i, source_page in enumerate(source):
        page_number = i + 1
        mono_page = mono[i]
        expected = geometry(source_page)
        actual = geometry(mono_page)
        changed = {
            name: {"source": expected[name], "mono": actual[name]}
            for name in expected
            if coordinate_delta(expected[name], actual[name]) > GEOMETRY_TOLERANCE_PT
        }
        record("mono_page_geometry", page_number, not changed, changes=changed)
        if page_number not in selected:
            diff = compare_pixels(
                render_pixels(source_page, scale=scale, annots=True),
                render_pixels(mono_page, scale=scale, annots=True),
            )
            record("untouched_mono_page", page_number, not diff, **diff)
        links = compare_navigation(navigation(source_page), navigation(mono_page))
        record("mono_navigation", page_number, not any(links.values()), **links)

        if layout == "alternating":
            original, translation = dual[2 * i], dual[2 * i + 1]
            for name, base, panel in (
                ("dual_source", source_page, original),
                ("dual_translation", mono_page, translation),
            ):
                panel_geometry = geometry(panel)
                record(
                    f"{name}_geometry",
                    page_number,
                    all(
                        coordinate_delta(values, panel_geometry[box])
                        <= GEOMETRY_TOLERANCE_PT
                        for box, values in geometry(base).items()
                    ),
                )
                diff = compare_pixels(
                    render_pixels(base, scale=scale, annots=True),
                    render_pixels(panel, scale=scale, annots=True),
                )
                record(f"{name}_pixels", page_number, not diff, **diff)
        else:
            composite = dual[i]
            left_width = source_page.rect.width
            expected_rect = fitz.Rect(
                0,
                0,
                left_width + mono_page.rect.width,
                max(source_page.rect.height, mono_page.rect.height),
            )
            record(
                "dual_page_geometry",
                page_number,
                not composite.rotation
                and coordinate_delta(expected_rect, composite.rect)
                <= GEOMETRY_TOLERANCE_PT,
                expected=tuple(expected_rect),
                actual=tuple(composite.rect),
                rotation=composite.rotation,
            )
            for name, base, offset in (
                ("dual_source", source_page, 0),
                ("dual_translation", mono_page, left_width),
            ):
                clip = base.rect + (offset, 0, offset, 0)
                record_panel_pixels(
                    f"{name}_pixels", page_number, base, clip, offset, i
                )
        for panel, links in compare_panel_links(source, mono, dual, i, layout).items():
            record(
                "dual_navigation",
                page_number,
                not any(links.values()),
                panel=panel,
                **links,
            )

        for check in grouped_checks["protected_regions"].get(page_number, []):
            diff = audit_region(source_page, mono_page, check, scale)
            record(
                "protected_region_pixels",
                page_number,
                not diff,
                name=check["name"],
                bbox=check["bbox"],
                **diff,
            )
        for check in grouped_checks["text_anchors"].get(page_number, []):
            outcome = audit_anchor(source_page, mono_page, check)
            anchors.append({"page": page_number, "name": check["name"], **outcome})
            record(
                "text_anchor",
                page_number,
                outcome["passed"],
                name=check["name"],
                result=outcome,
            )

    return {
        "coverage": dict(coverage),
        "anchors": anchors,
        "diagnostics": diagnostics,
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "mono", "dual"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--layout", choices=("side_by_side", "alternating"), required=True
    )
    parser.add_argument(
        "--translated-pages",
        nargs="+",
        type=int,
        help="1-based subset when translating in place",
    )
    parser.add_argument(
        "--checks",
        type=Path,
        help="JSON file containing protected_regions and text_anchors",
    )
    parser.add_argument("--scale", type=int, default=2, choices=(1, 2, 3))
    args = parser.parse_args()
    paths = (args.source, args.mono, args.dual)
    with (
        fitz.open(args.source) as source,
        fitz.open(args.mono) as mono,
        fitz.open(args.dual) as dual,
    ):
        result = compare_pdfs(
            source,
            mono,
            dual,
            layout=args.layout,
            translated_pages=args.translated_pages,
            checks=json.loads(args.checks.read_text()) if args.checks else {},
            scale=args.scale,
        )
    hashes = {}
    for path in paths:
        with path.open("rb") as stream:
            hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "sha256": hashes,
                "pymupdf": fitz.VersionBind,
                "layout": args.layout,
                "scale": args.scale,
                "geometry_tolerance_pt": GEOMETRY_TOLERANCE_PT,
                **result,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
