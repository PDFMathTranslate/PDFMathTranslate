"""Preserve native note and popup pairs in composed PDF panels."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz
import pikepdf

from pdf2zh.pdf_destinations import native_to_display

_NO_ROTATE = 16
_NOT_ON_SCREEN = 1 | 2 | 32
_GEOMETRY_TOLERANCE = 0.01


@dataclass(frozen=True)
class _Note:
    reference: tuple[int, int]
    rect: fitz.Rect
    popup_rect: fitz.Rect


@dataclass(frozen=True)
class PanelNotes:
    source: Path
    pages: dict[int, list[_Note]]


def _reference(obj):
    return obj.objgen if isinstance(obj, pikepdf.Object) and obj.is_indirect else None


def _flags(annotation):
    value = annotation.get("/F", 0)
    return value if type(value) is int else 0


def _rect(obj):
    if not isinstance(obj, pikepdf.Array) or len(obj) != 4:
        return None
    try:
        rect = fitz.Rect(tuple(float(value) for value in obj)).normalize()
    except (ValueError, TypeError, OverflowError):
        return None
    return (
        rect if rect.is_valid and not rect.is_empty and not rect.is_infinite else None
    )


def _display_rect(annotation, transform, *, upright=False):
    rect = _rect(annotation.get("/Rect"))
    if rect is None:
        return None
    if upright and _flags(annotation) & _NO_ROTATE:
        # NoRotate anchors the upright artwork at the original upper-left point.
        origin = fitz.Point(rect.x0, rect.y1) * transform
        unit = max(abs(transform.a), abs(transform.b))
        return fitz.Rect(
            origin.x,
            origin.y,
            origin.x + rect.width * unit,
            origin.y + rect.height * unit,
        )
    return rect * transform


def _normal_appearance(annotation):
    appearance = annotation.get("/AP")
    if not isinstance(appearance, pikepdf.Dictionary):
        return None
    normal = appearance.get("/N")
    if isinstance(normal, pikepdf.Dictionary):
        state = annotation.get("/AS")
        return normal.get(str(state)) if isinstance(state, pikepdf.Name) else None
    return normal


def _valid_pair(text, popup, page, references, replies, angle):
    if (
        not isinstance(popup, pikepdf.Dictionary)
        or popup.get("/Subtype") != pikepdf.Name.Popup
    ):
        return False
    text_id, popup_id = _reference(text), _reference(popup)
    if (
        text_id is None
        or popup_id is None
        or references[text_id] != 1
        or references[popup_id] != 1
        or text_id in replies
        or _reference(popup.get("/Parent")) != text_id
    ):
        return False
    for obj in (text, popup):
        if (
            obj.get("/Open", False) is not False
            or _flags(obj) & _NOT_ON_SCREEN
            or any(key in obj for key in ("/IRT", "/OC", "/StructParent", "/A", "/AA"))
            or ("/P" in obj and _reference(obj.get("/P")) != page.objgen)
        ):
            return False
    contents = text.get("/Contents")
    if not isinstance(contents, pikepdf.String) or not str(contents).strip():
        return False
    appearance = _normal_appearance(text)
    return (
        (not angle or bool(_flags(text) & _NO_ROTATE))
        and isinstance(appearance, pikepdf.Stream)
        and appearance.get("/Subtype") == pikepdf.Name.Form
        and _rect(appearance.get("/BBox")) is not None
    )


def detach_panel_notes(pdf, document, source):
    """Remove eligible notes from the flattening view and record exactly those removed."""
    pages = {}
    for index, pdf_page in enumerate(pdf.pages):
        page = pdf_page.obj
        annots = page.get("/Annots")
        if not isinstance(annots, pikepdf.Array):
            continue
        dictionaries = [obj for obj in annots if isinstance(obj, pikepdf.Dictionary)]
        if not any(obj.get("/Subtype") == pikepdf.Name.Text for obj in dictionaries):
            continue

        original_page = document[index]
        transform = native_to_display(original_page)
        bounds = original_page.rect
        references = Counter(_reference(obj) for obj in dictionaries)
        replies = {_reference(obj.get("/IRT")) for obj in dictionaries if "/IRT" in obj}
        blockers = []
        removed = set()
        notes = []
        for obj in reversed(dictionaries):
            subtype = obj.get("/Subtype")
            if subtype == pikepdf.Name.Popup or _flags(obj) & _NOT_ON_SCREEN:
                continue
            rect = _display_rect(obj, transform, upright=True)
            if subtype == pikepdf.Name.Text:
                popup = obj.get("/Popup")
                if _valid_pair(
                    obj, popup, page, references, replies, original_page.rotation
                ):
                    popup_rect = _display_rect(popup, transform)
                    if (
                        rect is not None
                        and bounds.contains(rect)
                        and popup_rect is not None
                        and bounds.contains(popup_rect)
                        and all(
                            box is not None and not rect.intersects(box)
                            for box in blockers
                        )
                    ):
                        notes.append(_Note(obj.objgen, rect, popup_rect))
                        removed.update((obj.objgen, popup.objgen))
                        continue
            # Any later painted markup or clickable link must remain above the note.
            if subtype == pikepdf.Name.Link or isinstance(
                _normal_appearance(obj), pikepdf.Stream
            ):
                blockers.append(rect)
        if notes:
            page.Annots = pikepdf.Array(
                [obj for obj in annots if _reference(obj) not in removed]
            )
            pages[index] = list(reversed(notes))
    return PanelNotes(source, pages) if pages else None


def _move_rect(rect, offset, to_native):
    x, y = offset
    return pikepdf.Array(tuple((rect + (x, y, x, y)) * to_native))


def _keep_unique_name(annotation, names):
    if "/NM" not in annotation:
        return
    base = str(annotation.NM)
    name = base
    index = 1
    while name in names:
        name = f"{base}-pdf2zh-{index}"
        index += 1
    if name != base:
        annotation.NM = name
    names.add(name)


def _restore_panel(pdf, input_pdf, notes, view, other, dual, *, left, center):
    for index, page_notes in notes.pages.items():
        panel = view[index].rect
        neighbor = other[index].rect
        output = dual[index]
        width, height = panel.width + neighbor.width, max(panel.height, neighbor.height)
        if (
            output.rotation
            or abs(output.rect.width - width) > _GEOMETRY_TOLERANCE
            or abs(output.rect.height - height) > _GEOMETRY_TOLERANCE
        ):
            raise ValueError("side-by-side page does not match its source panels")
        offset = (
            0 if left else neighbor.width,
            (height - panel.height) / 2 if center else 0,
        )
        to_native = ~native_to_display(output)
        page = pdf.pages[index].obj
        annots = list(page.get("/Annots", ()))
        names = {
            str(obj.NM)
            for obj in annots
            if isinstance(obj, pikepdf.Dictionary) and "/NM" in obj
        }
        for note in page_notes:
            text = pdf.copy_foreign(input_pdf.get_object(note.reference))
            popup = text.Popup
            text.Rect = _move_rect(note.rect, offset, to_native)
            popup.Rect = _move_rect(note.popup_rect, offset, to_native)
            text.P = popup.P = page
            popup.Parent = text
            _keep_unique_name(text, names)
            _keep_unique_name(popup, names)
            annots.extend((text, popup))
        page.Annots = pikepdf.Array(annots)


def restore_side_by_side_notes(
    source, mono, dual, plans, *, translated_first=False, center_vertically=False
):
    """Restore the notes removed from the two views without reselecting annotations."""
    if not any(plans):
        return dual
    if not len(source) == len(mono) == len(dual):
        raise ValueError("cannot restore notes to mismatched side-by-side pages")
    with TemporaryDirectory(prefix="pdf2zh-notes-") as work:
        path = Path(work) / "panels.pdf"
        restored = Path(work) / "with-notes.pdf"
        dual.save(path, garbage=0, clean=False)
        with pikepdf.open(path) as pdf:
            panels = (
                (plans[0], source, mono, not translated_first),
                (plans[1], mono, source, translated_first),
            )
            for plan, view, other, left in panels:
                if plan is not None:
                    # Reopen each panel separately so QPDF creates independent objects.
                    with pikepdf.open(plan.source) as input_pdf:
                        _restore_panel(
                            pdf,
                            input_pdf,
                            plan,
                            view,
                            other,
                            dual,
                            left=left,
                            center=center_vertically,
                        )
            pdf.save(restored, compress_streams=False)
        return fitz.open(stream=restored.read_bytes(), filetype="pdf")
