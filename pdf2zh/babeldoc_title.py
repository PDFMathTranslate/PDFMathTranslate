"""Geometry helpers for centered, single-line BabelDOC title blocks."""

from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class CenteredTitleAnchor:
    center_x: float
    baseline_y: float


@dataclass(frozen=True)
class CenteredTitleShift:
    source_center_x: float
    source_baseline_y: float
    before_center_x: float
    before_baseline_y: float
    shift_x: float
    shift_y: float


def _box_coordinates(box):
    if box is None:
        return None
    try:
        coords = tuple(float(getattr(box, key)) for key in ("x", "y", "x2", "y2"))
    except (AttributeError, TypeError, ValueError):
        return None
    x0, y0, x1, y1 = coords
    if x1 <= x0 or y1 <= y0:
        return None
    return coords


def _page_box(page):
    cropbox = getattr(page, "cropbox", None)
    return _box_coordinates(getattr(cropbox, "box", cropbox))


def _line_characters(paragraph):
    lines = [
        composition.pdf_line
        for composition in getattr(paragraph, "pdf_paragraph_composition", ())
        if getattr(composition, "pdf_line", None) is not None
    ]
    if len(lines) != 1:
        return None
    return list(getattr(lines[0], "pdf_character", ()) or ())


def _paragraph_characters(paragraph):
    seen = set()
    for composition in getattr(paragraph, "pdf_paragraph_composition", ()):
        character = getattr(composition, "pdf_character", None)
        if character is not None and id(character) not in seen:
            seen.add(id(character))
            yield character
        line = getattr(composition, "pdf_line", None)
        for character in getattr(line, "pdf_character", ()) if line is not None else ():
            if id(character) not in seen:
                seen.add(id(character))
                yield character


def _horizontal_baseline(characters, tolerance_pt=1.0):
    boxes = [
        _box_coordinates(getattr(character, "box", None)) for character in characters
    ]
    if not boxes or any(box is None for box in boxes):
        return None
    if any(bool(getattr(character, "vertical", False)) for character in characters):
        return None
    baselines = [box[1] for box in boxes]
    if max(baselines) - min(baselines) > tolerance_pt:
        return None
    return median(baselines)


def centered_title_source_anchor(paragraph, page, *, center_tolerance_pt=3.0):
    """Capture a centered title's source glyph center and baseline on page one."""
    if getattr(page, "page_number", None) != 0:
        return None
    if str(getattr(paragraph, "layout_label", "") or "").strip().lower() != "title":
        return None
    if bool(getattr(paragraph, "vertical", False)):
        return None

    compositions = getattr(paragraph, "pdf_paragraph_composition", ())
    if any(
        getattr(composition, "pdf_formula", None) is not None
        for composition in compositions
    ):
        return None
    characters = _line_characters(paragraph)
    if not characters:
        return None
    baseline = _horizontal_baseline(characters)
    if baseline is None:
        return None

    boxes = [
        _box_coordinates(getattr(character, "box", None)) for character in characters
    ]
    left = min(box[0] for box in boxes)
    right = max(box[2] for box in boxes)
    cropbox = _page_box(page)
    if cropbox is None:
        return None
    page_left, page_bottom, page_right, page_top = cropbox
    page_height = page_top - page_bottom
    if page_height <= 0 or page_top - baseline > page_height * 0.4:
        return None
    center_x = (left + right) / 2
    if abs(center_x - (page_left + page_right) / 2) > center_tolerance_pt:
        return None
    if left < page_left or right > page_right:
        return None
    return CenteredTitleAnchor(center_x, baseline)


def _intersects(first, second):
    return min(first[2], second[2]) > max(first[0], second[0]) and min(
        first[3], second[3]
    ) > max(first[1], second[1])


def _safe_target(characters, page, paragraph, shift_x, shift_y):
    cropbox = _page_box(page)
    if cropbox is None:
        return False
    page_left, page_bottom, page_right, page_top = cropbox
    moved_boxes = []
    for character in characters:
        box = _box_coordinates(getattr(character, "box", None))
        if box is None:
            return False
        moved = (box[0] + shift_x, box[1] + shift_y, box[2] + shift_x, box[3] + shift_y)
        if (
            moved[0] < page_left
            or moved[1] < page_bottom
            or moved[2] > page_right
            or moved[3] > page_top
        ):
            return False
        moved_boxes.append(moved)

    for other in getattr(page, "pdf_paragraph", ()):
        if other is paragraph:
            continue
        for character in _paragraph_characters(other):
            obstacle = _box_coordinates(getattr(character, "box", None))
            if obstacle is not None and any(
                _intersects(box, obstacle) for box in moved_boxes
            ):
                return False
    return True


def center_translated_title(paragraph, page, anchor):
    """Move one horizontal output line to its source center and baseline safely."""
    compositions = getattr(paragraph, "pdf_paragraph_composition", ())
    if any(
        getattr(composition, "pdf_formula", None) is not None
        for composition in compositions
    ):
        return None
    characters = list(_paragraph_characters(paragraph))
    if not characters:
        return None
    baseline = _horizontal_baseline(characters)
    if baseline is None:
        return None

    boxes = [
        _box_coordinates(getattr(character, "box", None)) for character in characters
    ]
    left = min(box[0] for box in boxes)
    right = max(box[2] for box in boxes)
    center_x = (left + right) / 2
    shift_x = anchor.center_x - center_x
    shift_y = anchor.baseline_y - baseline
    if abs(shift_x) < 0.01 and abs(shift_y) < 0.01:
        return CenteredTitleShift(
            anchor.center_x, anchor.baseline_y, center_x, baseline, shift_x, shift_y
        )
    if not _safe_target(characters, page, paragraph, shift_x, shift_y):
        return None

    for character in characters:
        box = character.box
        box.x += shift_x
        box.x2 += shift_x
        box.y += shift_y
        box.y2 += shift_y
        visual = getattr(character, "visual_bbox", None)
        visual_box = getattr(visual, "box", None) if visual is not None else None
        if visual_box is not None:
            visual_box.x += shift_x
            visual_box.x2 += shift_x
            visual_box.y += shift_y
            visual_box.y2 += shift_y

    return CenteredTitleShift(
        anchor.center_x, anchor.baseline_y, center_x, baseline, shift_x, shift_y
    )
