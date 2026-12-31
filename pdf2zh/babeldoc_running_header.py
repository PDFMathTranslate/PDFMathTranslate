"""Find repeated running-header lines with room for one-line translation."""

from collections import defaultdict
from dataclasses import dataclass
import re

import fitz


@dataclass(frozen=True)
class RunningHeaderSlot:
    x0: float
    y0: float
    y1: float
    right: float
    divider_y: float
    source_text: str = ""
    source_x1: float | None = None


def _normalized_text(value):
    return " ".join(str(value or "").split()).casefold()


def _box_tuple(box):
    try:
        return tuple(float(getattr(box, key)) for key in ("x", "y", "x2", "y2"))
    except (AttributeError, TypeError, ValueError):
        return None


def _paragraph_characters(paragraph):
    characters = []
    for composition in paragraph.pdf_paragraph_composition:
        if composition.pdf_line:
            characters.extend(composition.pdf_line.pdf_character)
        elif composition.pdf_formula:
            characters.extend(composition.pdf_formula.pdf_character)
        elif composition.pdf_character:
            characters.append(composition.pdf_character)
        elif composition.pdf_same_style_characters:
            characters.extend(composition.pdf_same_style_characters.pdf_character)
    return characters


def _source_header_characters(characters, slot, tolerance=2.5):
    """Find the original source glyph run for a slot before parsing mutates it."""
    if not slot.source_text or slot.source_x1 is None:
        return ()
    matching = []
    for character in characters:
        box = _box_tuple(getattr(getattr(character, "visual_bbox", None), "box", None))
        if box is None:
            continue
        x0, y0, x1, y1 = box
        if (
            x1 > slot.x0 - tolerance
            and x0 < slot.source_x1 + tolerance
            and y1 > slot.y0 - tolerance
            and y0 < slot.y1 + tolerance
        ):
            matching.append((x0, character))
    matching.sort(key=lambda item: item[0])
    matched = tuple(character for _, character in matching)
    text = "".join(
        getattr(character, "char_unicode", "") or "" for character in matched
    )
    return (
        matched if _normalized_text(text) == _normalized_text(slot.source_text) else ()
    )


def repeated_running_header_slots(source_path):
    """Return repeated top-margin lines that have a nearby horizontal divider."""
    with fitz.open(source_path) as document:
        page_lines = []
        occurrences = defaultdict(list)
        for page_number, page in enumerate(document):
            if page.rotation or page.cropbox != page.mediabox:
                page_lines.append([])
                continue
            lines = []
            layout = page.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
            )
            for block in layout.get("blocks", []):
                for line in block.get("lines", ()):
                    text = " ".join(
                        "".join(span["text"] for span in line["spans"]).split()
                    )
                    x0, y0, x1, y1 = line["bbox"]
                    if not text or y1 > 48 or y1 - y0 > 18:
                        continue
                    line_data = {"text": text, "box": (x0, y0, x1, y1)}
                    lines.append(line_data)
                    if x0 <= page.rect.width * 0.15:
                        key = re.sub(r"\s+", " ", text).casefold()
                        occurrences[key].append((page_number, line_data))
            page_lines.append(lines)

        repeated = {}
        for entries in occurrences.values():
            page_numbers = {entry[0] for entry in entries}
            if len(page_numbers) < 2:
                continue
            boxes = [entry[1]["box"] for entry in entries]
            if max(box[0] for box in boxes) - min(box[0] for box in boxes) > 3:
                continue
            if max(box[1] for box in boxes) - min(box[1] for box in boxes) > 3:
                continue
            for page_number, line in entries:
                repeated.setdefault(page_number, []).append(line)

        result = {}
        for page_number, lines in repeated.items():
            page = document[page_number]
            slots = []
            drawings = page.get_drawings()
            graphic_boxes = [shape["rect"] for shape in drawings]
            graphic_boxes.extend(
                fitz.Rect(image["bbox"]) for image in page.get_image_info()
            )
            for line in lines:
                x0, y0, x1, y1 = line["box"]
                peers = [
                    other["box"][0]
                    for other in page_lines[page_number]
                    if other is not line
                    and other["box"][2] > x1 - 0.5
                    and other["box"][3] > y0 - 1.5
                    and other["box"][1] < y1 + 1.5
                ]
                right = min(peers, default=page.rect.width * 0.95) - 3
                # Native images and vector marks can occupy header space even
                # when no extracted text provides a peer boundary.
                for rect in graphic_boxes:
                    if rect.y1 <= y0 - 1.5 or rect.y0 >= y1 + 1.5:
                        continue
                    if rect.x1 <= x0 or rect.x0 >= page.rect.width * 0.95:
                        continue
                    if rect.x0 <= x1 + 1.5:
                        right = min(right, x1 - 3)
                    else:
                        right = min(right, rect.x0 - 3)
                if right <= x1 + 12:
                    continue
                rule = next(
                    (
                        shape["rect"]
                        for shape in drawings
                        if shape["rect"].width >= page.rect.width * 0.6
                        and shape["rect"].height <= 1.25
                        and y1 <= shape["rect"].y0 <= y1 + 12
                    ),
                    None,
                )
                if rule is None:
                    continue
                height = page.rect.height
                slots.append(
                    RunningHeaderSlot(
                        x0, height - y1, height - y0, right, rule.y0, line["text"], x1
                    )
                )
            if slots:
                result[page_number] = tuple(slots)
        return result


def expand_repeated_header_lines(page, slots, fits_one_line):
    """Expand a matching line only when the actual PDF typesetter fits it once."""
    changed = 0
    for paragraph in tuple(page.pdf_paragraph):
        box = paragraph.box
        if box is None:
            continue
        paragraph_slot = getattr(paragraph, "_pdfmath_running_header_slot", None)
        matches = [slot for slot in slots if paragraph_slot == slot]
        if len(matches) != 1:
            continue
        slot = matches[0]
        expanded = type(box)(x=box.x, y=box.y, x2=slot.right, y2=box.y2)
        if fits_one_line(paragraph, expanded, slot):
            paragraph.box = expanded
        else:
            source_characters = getattr(paragraph, "_pdfmath_source_characters", None)
            if source_characters is None:
                continue
            page.pdf_paragraph.remove(paragraph)
            page.pdf_character.extend(source_characters)
        changed += 1
    return changed


def capture_repeated_header_characters(original_finder, slots_by_page):
    """Bind source glyphs to their parsed paragraph before parser box mutation."""
    from copy import deepcopy

    class RunningHeaderParagraphFinder(original_finder):
        def process_page(self, page):
            slots = slots_by_page.get(page.page_number, ())
            source_page_characters = tuple(page.pdf_character)
            source_character_ids = {
                id(character) for character in source_page_characters
            }
            snapshots = {}
            for slot in slots:
                characters = _source_header_characters(source_page_characters, slot)
                if characters:
                    snapshots[slot] = (
                        deepcopy(characters),
                        {id(character) for character in characters},
                    )
            result = super().process_page(page)
            for paragraph in page.pdf_paragraph:
                if _normalized_text(paragraph.unicode) == "":
                    continue
                characters = _paragraph_characters(paragraph)
                paragraph_source_ids = {
                    id(character)
                    for character in characters
                    if id(character) in source_character_ids
                }
                for slot, (source_characters, source_ids) in snapshots.items():
                    if (
                        _normalized_text(paragraph.unicode)
                        == _normalized_text(slot.source_text)
                        and paragraph_source_ids == source_ids
                    ):
                        paragraph._pdfmath_source_characters = source_characters
                        paragraph._pdfmath_running_header_slot = slot
                        break
            return result

    return RunningHeaderParagraphFinder
