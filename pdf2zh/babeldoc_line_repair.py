"""Repair uppercase words split across adjacent BabelDOC paragraphs."""

from babeldoc.document_il import Box
from babeldoc.document_il.utils.layout_helper import get_char_unicode_string

_MAX_LINE_GAP = 0.25
_CROSS_ROLE_LINE_GAP = 0.05
_MAX_BASELINE_DELTA = 0.25
_MIN_UPPERCASE_LETTERS = 16
_MAX_TITLE_LETTERS = 120


def _single_line(paragraph):
    compositions = paragraph.pdf_paragraph_composition
    if len(compositions) != 1 or compositions[0].pdf_line is None:
        return None
    return compositions[0].pdf_line


def _box(char):
    visual = getattr(char, "visual_bbox", None)
    return getattr(visual, "box", None) or getattr(char, "box", None)


def _style_signature(style):
    if style is None:
        return None
    return style.font_id, style.font_size, style.graphic_state


def _is_uppercase_title(left, right):
    characters = [
        char
        for line in (left, right)
        for char in line.pdf_character
        if getattr(char, "char_unicode", "")
    ]
    text = "".join(char.char_unicode for char in characters)
    letters = [character for character in text if character.isalpha()]
    return _MIN_UPPERCASE_LETTERS <= len(letters) <= _MAX_TITLE_LETTERS and all(
        character.isupper() for character in letters
    )


def _can_join(left_paragraph, right_paragraph, left_line, right_line):
    left_role = left_paragraph.layout_label
    right_role = right_paragraph.layout_label
    same_role = bool(left_role and left_role == right_role)
    title_role_transition = left_role == "plain text" and right_role == "title"
    if not same_role and not title_role_transition:
        return False
    if left_paragraph.vertical != right_paragraph.vertical:
        return False
    if left_paragraph.xobj_id != right_paragraph.xobj_id:
        return False

    left_chars = left_line.pdf_character
    right_chars = right_line.pdf_character
    if not left_chars or not right_chars:
        return False
    left_char = left_chars[-1]
    right_char = right_chars[0]
    left_text = getattr(left_char, "char_unicode", "") or ""
    right_text = getattr(right_char, "char_unicode", "") or ""
    if not left_text[-1:].isalnum() or not right_text[:1].isalnum():
        return False

    left_box = _box(left_char)
    right_box = _box(right_char)
    if left_box is None or right_box is None:
        return False
    gap = right_box.x - left_box.x2
    max_gap = _CROSS_ROLE_LINE_GAP if title_role_transition else _MAX_LINE_GAP
    if not -max_gap <= gap <= max_gap:
        return False
    if abs(right_box.y - left_box.y) > _MAX_BASELINE_DELTA:
        return False
    if abs(right_box.y2 - left_box.y2) > _MAX_BASELINE_DELTA:
        return False

    style = _style_signature(getattr(left_char, "pdf_style", None))
    if style is None or style != _style_signature(
        getattr(right_char, "pdf_style", None)
    ):
        return False
    if any(
        _style_signature(getattr(char, "pdf_style", None)) != style
        for line in (left_line, right_line)
        for char in line.pdf_character
    ):
        return False
    return _is_uppercase_title(left_line, right_line)


def _update_bounds(paragraph, line):
    boxes = [_box(char) for char in line.pdf_character]
    boxes = [box for box in boxes if box is not None]
    if not boxes:
        return
    bounds = Box(
        x=min(box.x for box in boxes),
        y=min(box.y for box in boxes),
        x2=max(box.x2 for box in boxes),
        y2=max(box.y2 for box in boxes),
    )
    line.box = bounds
    paragraph.box = bounds
    paragraph.unicode = get_char_unicode_string(line.pdf_character)


def merge_adjacent_uppercase_word_fragments(paragraphs):
    """Join only a single-word break between touching, identically styled title lines."""
    repaired = []
    for paragraph in paragraphs:
        if repaired:
            previous = repaired[-1]
            left_line = _single_line(previous)
            right_line = _single_line(paragraph)
            if (
                left_line is not None
                and right_line is not None
                and _can_join(previous, paragraph, left_line, right_line)
            ):
                left_line.pdf_character.extend(right_line.pdf_character)
                previous.layout_label = paragraph.layout_label
                _update_bounds(previous, left_line)
                previous.first_line_indent = False
                continue
        repaired.append(paragraph)
    return repaired
