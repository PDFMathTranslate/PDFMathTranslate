"""Keep elementary function equations intact in BabelDOC's glyph stream."""

import re

_FUNCTION_EQUALITY = re.compile(r"(?<![\w(])[A-Za-z]\([A-Za-z]\) *= *[A-Za-z]")
_SUPERSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_PROSE_AFTER_EQUATION = re.compile(r"[^\W\d_]{2,}\b")


def equation_spans(characters):
    """Yield complete single-letter function equalities within a glyph line."""
    text = "".join(
        value if len(value := char.char_unicode or "") == 1 else "\ufffd"
        for char in characters
    )
    for match in _FUNCTION_EQUALITY.finditer(text):
        start, end = match.span()
        core = [char for char in characters[start:end] if char.char_unicode != " "]
        base = core[-1]
        size = base.pdf_style.font_size
        if size <= 0 or any(
            char.vertical
            or char.xobj_id != base.xobj_id
            or char.pdf_style.font_id != base.pdf_style.font_id
            or abs(char.pdf_style.font_size - size) > size * 0.08
            or abs(char.box.y - base.box.y) > size * 0.15
            for char in core
        ):
            continue
        if any(
            b.box.x < a.box.x or b.box.x - a.box.x2 > size * 0.85
            for a, b in zip(core, core[1:])
        ):
            continue

        superscript_start = end + int(text[end : end + 1] == " ")
        previous = base
        for index in range(superscript_start, min(superscript_start + 3, len(text))):
            candidate = characters[index]
            digit = text[index]
            raised_ascii = (
                digit in "0123456789"
                and candidate.pdf_style.font_size < size * 0.79
                and candidate.box.y - base.box.y >= size * 0.16
            )
            if (
                (digit not in _SUPERSCRIPT_DIGITS and not raised_ascii)
                or candidate.vertical
                or candidate.xobj_id != base.xobj_id
                or candidate.box.x < previous.box.x
                or not -size * 0.12 <= candidate.box.x - previous.box.x2 <= size * 0.85
            ):
                break
            end = index + 1
            previous = candidate

        suffix = text[end:].lstrip(" ")
        separated = text[end : end + 1] == " "
        if (
            suffix
            and suffix[0] not in ".,;:)?!"
            and not (separated and _PROSE_AFTER_EQUATION.match(suffix))
        ):
            # An operator or a second operand suggests a larger expression.
            continue
        yield start, end


def protect_function_equations(parser, paragraph):
    compositions = []
    for composition in paragraph.pdf_paragraph_composition:
        if not composition.pdf_line:
            compositions.append(composition)
            continue
        chars = composition.pdf_line.pdf_character
        matches = list(equation_spans(chars))
        if not matches:
            compositions.append(composition)
            continue
        position = 0
        for start, end in matches:
            if start > position:
                compositions.append(
                    parser.create_composition(chars[position:start], False)
                )
            compositions.append(parser.create_composition(chars[start:end], True))
            position = end
        if position < len(chars):
            compositions.append(parser.create_composition(chars[position:], False))
    paragraph.pdf_paragraph_composition = compositions
