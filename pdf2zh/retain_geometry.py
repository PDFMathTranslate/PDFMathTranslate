"""Page-space helpers for RetainPDF's rotation-aware work copies."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path

import fitz

from pdf2zh.pdf_geometry import normalize_page_to_display

_DISPLAY_HORIZONTAL_DOMINANCE = 0.75
_DISPLAY_MIN_TEXT_CHARS = 32
_SUPPORTED_REBUILT_LINKS = {fitz.LINK_URI, fitz.LINK_GOTO}


def _page_has_non_link_annotations(page: fitz.Page) -> bool:
    """Return whether a page has annotations that need the original page tree."""
    if list(page.annots() or ()):
        return True
    try:
        return bool(list(page.widgets() or ()))
    except (AttributeError, RuntimeError, ValueError):
        # An unreadable widget tree is not evidence that a page is safe to bake.
        return True


def _can_keep_interactive_page_tree(document: fitz.Document) -> bool:
    catalog = document.pdf_catalog()
    if any(
        document.xref_get_key(catalog, key)[0] != "null"
        for key in ("AcroForm/XFA", "Perms", "OCProperties", "StructTreeRoot")
    ):
        return False
    if document.get_sigflags() > 0:
        return False
    return not document.is_form_pdf or not any(
        widget.field_type == fitz.PDF_WIDGET_TYPE_SIGNATURE
        for page in document
        for widget in (page.widgets() or ())
    )


def _has_safe_acroform_page_tree(document: fitz.Document) -> bool:
    """Whether page artwork can be grafted while retaining a native form tree."""
    return bool(document.is_form_pdf and _can_keep_interactive_page_tree(document))


def choose_rotation_work_pages(document: fitz.Document) -> set[int]:
    """Choose rotated pages whose text is predominantly horizontal in reader view.

    Pages with too little text, mixed orientation, unsupported link actions, or
    interactive trees that require special catalog handling stay on the legacy
    clear-/Rotate path.
    Character weighting makes a long paragraph count more than a short label.
    """
    if not hasattr(fitz.Page, "remove_rotation"):
        return set()

    pages = list(document)
    selected: set[int] = set()
    can_keep_interactive = None
    for index, page in enumerate(pages):
        if not page.rotation:
            continue
        if _page_has_non_link_annotations(page):
            if can_keep_interactive is None:
                can_keep_interactive = _can_keep_interactive_page_tree(document)
            if not can_keep_interactive:
                continue
        if any(
            link.get("kind") not in _SUPPORTED_REBUILT_LINKS
            for link in page.get_links()
        ):
            continue
        horizontal_chars = 0
        total_chars = 0
        origin = fitz.Point(0, 0) * page.rotation_matrix
        flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        for block in page.get_text("dict", flags=flags).get("blocks", []):
            for line in block.get("lines", []):
                text = "".join(span.get("text", "") for span in line.get("spans", []))
                char_count = sum(not char.isspace() for char in text)
                if not char_count:
                    continue
                total_chars += char_count
                direction = line.get("dir")
                if not direction or len(direction) != 2:
                    continue
                view_direction = fitz.Point(direction) * page.rotation_matrix - origin
                if view_direction.x > 0.999 and abs(view_direction.y) <= 0.001:
                    horizontal_chars += char_count
        if (
            total_chars >= _DISPLAY_MIN_TEXT_CHARS
            and horizontal_chars >= _DISPLAY_MIN_TEXT_CHARS
            and horizontal_chars / total_chars >= _DISPLAY_HORIZONTAL_DOMINANCE
        ):
            selected.add(index)
    return selected


def _display_page_indices(
    document: fitz.Document, display_pages: Iterable[int]
) -> set[int]:
    try:
        indices = {int(index) for index in display_pages}
    except (TypeError, ValueError) as exc:
        raise ValueError("display_pages must contain page indices") from exc
    if any(index < 0 or index >= len(document) for index in indices):
        raise ValueError("display_pages contains an out-of-range page index")
    return indices


def _apply_rotation_work_modes(
    document: fitz.Document,
    display_pages: set[int],
    *,
    keep_other_rotations: bool = False,
) -> list[int] | None:
    rotations = [int(page.rotation) for page in document]
    rotated = {index for index, rotation in enumerate(rotations) if rotation}
    unexpected = display_pages - rotated
    if unexpected:
        raise ValueError(
            f"display_pages must refer to rotated pages: {sorted(unexpected)}"
        )
    if not rotated:
        return None
    if display_pages and not hasattr(fitz.Page, "remove_rotation"):
        raise RuntimeError(
            "display-frame rotation work requires PyMuPDF Page.remove_rotation"
        )
    for index, rotation in enumerate(rotations):
        page = document[index]
        if not rotation:
            continue
        if index in display_pages:
            if _page_has_non_link_annotations(page):
                # Normalizing via remove_rotation would mutate the annotation
                # objects and their appearances. Render only the page artwork.
                document.xref_set_key(page.xref, "Annots", "null")
                page = document.reload_page(page)
            normalize_page_to_display(page)
        elif not keep_other_rotations:
            page.set_rotation(0)
    return rotations


def rotation_work_document_copy(
    document: fitz.Document,
    *,
    display_pages: Iterable[int],
    keep_other_rotations: bool = False,
) -> fitz.Document | None:
    """Return an in-memory page work copy using the same modes as the file helper."""
    indices = _display_page_indices(document, display_pages)
    if not any(page.rotation for page in document):
        if indices:
            raise ValueError("display_pages must refer to rotated pages")
        return None
    copy = fitz.open(stream=document.tobytes(), filetype="pdf")
    try:
        _apply_rotation_work_modes(
            copy, indices, keep_other_rotations=keep_other_rotations
        )
        return copy
    except BaseException:
        copy.close()
        raise


def make_rotation_work_copy(
    source,
    destination,
    *,
    display_pages: Iterable[int],
    keep_other_rotations: bool = False,
) -> list[int] | None:
    """Write a work PDF with selected pages baked to reader view and others unrotated.

    Rotated pages omitted from ``display_pages`` retain the legacy behavior of
    clearing only /Rotate unless ``keep_other_rotations`` is true. The return
    value is the source's per-page rotations.
    """
    source = Path(source)
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("rotation work copy requires a separate destination PDF")
    with fitz.open(source) as document:
        indices = _display_page_indices(document, display_pages)
        rotations = _apply_rotation_work_modes(
            document, indices, keep_other_rotations=keep_other_rotations
        )
        if rotations is None:
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".rotation-work.tmp.pdf",
            dir=destination.parent,
        )
        os.close(fd)
        try:
            document.save(temporary, garbage=0, deflate=False, clean=False)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
    os.replace(temporary, destination)
    return rotations


def unrotated_document_copy(document: fitz.Document) -> fitz.Document | None:
    """Return a temporary in-memory document with only /Rotate cleared.

    Text, link, and drawing coordinates from PyMuPDF are in the page's
    unrotated coordinate system. Its raster output and ``page.rect`` follow
    ``/Rotate``. Clearing that metadata on a private copy makes the raster,
    boxes, and extracted coordinates agree without transforming page content
    or changing MediaBox/CropBox.
    """
    if not any(page.rotation for page in document):
        return None
    copy = fitz.open(stream=document.tobytes(), filetype="pdf")
    for page in copy:
        if page.rotation:
            page.set_rotation(0)
    return copy


def make_unrotated_pdf_copy(source, destination) -> list[int] | None:
    """Save a renderer input copy with page rotation metadata cleared only.

    The returned list contains each page's original effective rotation. A
    ``None`` result means the source already has no rotated pages and no copy
    was written.
    """
    source = Path(source)
    destination = Path(destination)
    with fitz.open(source) as document:
        rotations = [int(page.rotation) for page in document]
        if not any(rotations):
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)
        for page in document:
            if page.rotation:
                page.set_rotation(0)
        document.save(
            destination,
            garbage=0,
            deflate=False,
            clean=False,
        )
    return rotations


def restore_pdf_page_rotations(source, output) -> bool:
    """Restore source /Rotate metadata after RetainPDF rendered a zero-rotate copy.

    RetainPDF's render stage must use unrotated page geometry. Its output should
    retain the original page boxes, and only the rotation metadata is restored
    here. A box mismatch is rejected because applying /Rotate to a resized page
    would silently change the source page's visible geometry.
    """
    source = Path(source)
    output = Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("RetainPDF rotation restore requires a separate source PDF")
    changed = False
    with fitz.open(source) as original, fitz.open(output) as rendered:
        if len(original) != len(rendered):
            raise ValueError("RetainPDF rotated output has a different page count")
        for index, (source_page, output_page) in enumerate(zip(original, rendered)):
            box_pairs = (
                (tuple(source_page.mediabox), tuple(output_page.mediabox)),
                (tuple(source_page.cropbox), tuple(output_page.cropbox)),
            )
            if any(
                len(source_box) != len(output_box)
                or any(
                    abs(source_value - output_value) > 0.01
                    for source_value, output_value in zip(source_box, output_box)
                )
                for source_box, output_box in box_pairs
            ):
                raise ValueError(
                    f"RetainPDF changed page boxes before restoring rotation (page {index + 1})"
                )
            rotation = int(source_page.rotation)
            if output_page.rotation != rotation:
                output_page.set_rotation(rotation)
                changed = True
        if not changed:
            return False
        fd, temporary = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".rotation.tmp.pdf", dir=output.parent
        )
        os.close(fd)
        try:
            rendered.save(
                temporary,
                garbage=0,
                deflate=False,
                clean=False,
            )
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
    os.replace(temporary, output)
    return True


def restore_rotation_work_output(
    source,
    output,
    *,
    display_pages: Iterable[int],
    work_source=None,
    translated_pages: Iterable[int] | None = None,
) -> bool:
    """Restore display-frame work pages to the source page frame in-place.

    The rendered work PDF must have the same page tree and page boxes as the
    work copy made by :func:`make_rotation_work_copy`. Display-baked pages are
    inverse-normalized over their full MediaBox, then receive the source's exact
    page boxes and rotation. Source link annotations are copied as raw PDF
    objects so URI actions, GOTO destination modes and repeated references keep
    their original structure. If a display page has non-link annotations, the
    translated artwork is grafted onto the original PDF page and field tree.
    ``work_source`` can supply the already-created
    normalized PDF for box validation and avoid rebuilding it in memory.
    """
    source = Path(source)
    output = Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("RetainPDF rotation restore requires a separate source PDF")
    display_pages = tuple(display_pages)
    if not display_pages:
        if restore_retain_form_page_tree(source, output, pages=translated_pages):
            return True
        rotated = restore_pdf_page_rotations(source, output)
        links_restored = restore_retain_links(source, output)
        return rotated or links_restored
    if not hasattr(fitz.Page, "remove_rotation"):
        raise RuntimeError(
            "display-frame rotation restore requires PyMuPDF Page.remove_rotation"
        )

    with fitz.open(source) as original, fitz.open(output) as rendered:
        if len(original) != len(rendered):
            raise ValueError("RetainPDF rotated output has a different page count")
        indices = _display_page_indices(original, display_pages)
        rotations = [int(page.rotation) for page in original]
        if any(not rotations[index] for index in indices):
            raise ValueError("display_pages must refer to rotated source pages")

        keep_page_tree = _has_safe_acroform_page_tree(original) or any(
            _page_has_non_link_annotations(original[index]) for index in indices
        )
        if keep_page_tree and not _can_keep_interactive_page_tree(original):
            raise ValueError(
                "Cannot graft rotated artwork onto this interactive PDF page tree"
            )
        changed_pages = (
            set(range(len(original)))
            if translated_pages is None
            else _display_page_indices(original, translated_pages) | indices
        )

        # Validate each rendered page against the frame in which the worker
        # rendered it before changing any page geometry.
        if work_source is None:
            work_template = rotation_work_document_copy(original, display_pages=indices)
        else:
            work_template = fitz.open(work_source)
        if work_template is None:
            raise ValueError(
                "Cannot restore display pages from a document without rotated pages"
            )
        try:
            if len(work_template) != len(original):
                raise ValueError(
                    "RetainPDF rotation work source has a different page count"
                )
            for index, (source_page, work_page, output_page) in enumerate(
                zip(original, work_template, rendered)
            ):
                if index in indices:
                    if (
                        output_page.rotation != 0
                        or work_page.rotation != 0
                        or not _boxes_match(
                            output_page, work_page, ("mediabox", "cropbox")
                        )
                    ):
                        raise ValueError(
                            f"RetainPDF work output has an unknown page frame (page {index + 1})"
                        )
                else:
                    if output_page.rotation not in {0, source_page.rotation}:
                        raise ValueError(
                            f"RetainPDF work output has unexpected page rotation (page {index + 1})"
                        )
                    if not _boxes_match(
                        output_page,
                        source_page,
                        ("mediabox", "cropbox", "trimbox", "bleedbox", "artbox"),
                    ):
                        raise ValueError(
                            f"RetainPDF changed an unselected page box (page {index + 1})"
                        )

            for index, (source_page, output_page) in enumerate(zip(original, rendered)):
                if index in indices:
                    output_page.set_rotation((360 - rotations[index]) % 360)
                    normalize_page_to_display(output_page)
                    output_page.set_rotation(0)
                    output_page.set_mediabox(source_page.mediabox)
                    output_page.set_cropbox(source_page.cropbox)
                    output_page.set_trimbox(source_page.trimbox)
                    output_page.set_bleedbox(source_page.bleedbox)
                    output_page.set_artbox(source_page.artbox)
                if output_page.rotation != rotations[index]:
                    output_page.set_rotation(rotations[index])

            fd, temporary = tempfile.mkstemp(
                prefix=f".{output.name}.",
                suffix=".rotation-restore.tmp.pdf",
                dir=output.parent,
            )
            os.close(fd)
            try:
                rendered.save(temporary, garbage=0, deflate=False, clean=False)
            except BaseException:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise
        finally:
            work_template.close()

    if keep_page_tree:
        try:
            _graft_rendered_page_artwork(source, temporary, output, changed_pages)
        finally:
            os.unlink(temporary)
        return True

    try:
        restore_retain_links(source, temporary, display_pages=indices)
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return True


def _link_has_explicit_visible_style(document, xref):
    """Return whether a link has a border or appearance that must be preserved."""
    appearance_kind, _ = document.xref_get_key(xref, "AP/N")
    if appearance_kind != "null":
        return True

    border_style_kind, border_style = document.xref_get_key(xref, "BS")
    if border_style_kind == "xref":
        border_style = document.xref_object(
            int(border_style.split()[0]), compressed=False
        )
        border_style_kind = (
            "dict" if border_style.lstrip().startswith("<<") else "other"
        )
    if border_style_kind == "dict":
        width_kind, width = document.xref_get_key(xref, "BS/W")
        if width_kind == "xref":
            width = document.xref_object(
                int(width.split()[0]), compressed=False
            ).strip()
            width_kind = (
                "number"
                if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", width)
                else "other"
            )
        if width_kind in {"int", "float"}:
            try:
                return float(width) > 0
            except (TypeError, ValueError, OverflowError):
                return False
        if width_kind == "number":
            try:
                return float(width) > 0
            except (TypeError, ValueError, OverflowError):
                return False
        # PDF's default border-style width is one point when omitted.
        return width_kind == "null"
    if border_style_kind != "null":
        return False

    border_kind, border = document.xref_get_key(xref, "Border")
    if border_kind == "xref":
        border = document.xref_object(int(border.split()[0]), compressed=False)
        border_kind = "array" if border.lstrip().startswith("[") else "other"
    if border_kind == "array":
        numbers = re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", border)
        if len(numbers) >= 3:
            try:
                return float(numbers[2]) > 0
            except (TypeError, ValueError, OverflowError):
                return False
        return False

    # A color without an explicit border width uses the PDF link-border default.
    color_kind, color = document.xref_get_key(xref, "C")
    if color_kind == "xref":
        color = document.xref_object(int(color.split()[0]), compressed=False).strip()
        color_kind = "array" if color.startswith("[") else "other"
    return color_kind == "array"


def restore_retain_links(source, output, *, display_pages=()):
    """Restore links with special destinations, geometry, or visible styles."""
    import pikepdf

    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("RetainPDF link restore requires a separate source PDF")
    native_pages = set(display_pages)
    with fitz.open(source) as original:
        for page in original:
            if page.number in native_pages:
                continue
            for xref, subtype, *_ in page.annot_xrefs():
                if xref <= 0 or subtype != fitz.PDF_ANNOT_LINK:
                    continue
                if (
                    original.xref_get_key(xref, "QuadPoints")[0] != "null"
                    or original.xref_get_key(xref, "Dest")[0] in {"name", "string"}
                    or (
                        original.xref_get_key(xref, "A/S")[1] == "/GoTo"
                        and original.xref_get_key(xref, "A/D")[0] in {"name", "string"}
                    )
                    or _link_has_explicit_visible_style(original, xref)
                ):
                    native_pages.add(page.number)
                    break
    if not native_pages:
        return False

    # Replacing the raw objects keeps styles and local destinations, and
    # avoids PyMuPDF regenerating the annotation with a rectangular hotspot.
    fd, annotations_temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".annots-restore.tmp.pdf", dir=output.parent
    )
    os.close(fd)
    try:
        with pikepdf.open(source) as source_pdf, pikepdf.open(output) as output_pdf:
            if len(source_pdf.pages) != len(output_pdf.pages):
                raise ValueError("RetainPDF link restore requires matching page counts")
            page_indices = {
                tuple(page.obj.objgen): index
                for index, page in enumerate(source_pdf.pages)
            }

            def destination_page_index(destination):
                if not isinstance(destination, pikepdf.Array) or not destination:
                    return None
                objgen = getattr(destination[0], "objgen", None)
                if not objgen or objgen == (0, 0):
                    return None
                return page_indices.get(tuple(objgen))

            for index, source_pdf_page in enumerate(source_pdf.pages):
                output_pdf_page = output_pdf.pages[index]
                source_annots = list(source_pdf_page.obj.get("/Annots", ()) or ())
                existing_annots = list(output_pdf_page.obj.get("/Annots", ()) or ())

                def is_link(annotation):
                    return isinstance(
                        annotation, pikepdf.Dictionary
                    ) and annotation.get("/Subtype") == pikepdf.Name("/Link")

                def local_destination(annotation):
                    destination = annotation.get("/Dest")
                    if destination is not None:
                        return destination
                    action = annotation.get("/A")
                    if isinstance(action, pikepdf.Dictionary) and action.get(
                        "/S"
                    ) == pikepdf.Name("/GoTo"):
                        return action.get("/D")
                    return None

                if index not in native_pages and not any(
                    is_link(annotation)
                    and destination_page_index(local_destination(annotation))
                    in display_pages
                    for annotation in source_annots
                ):
                    continue

                def copy_link(source_link):
                    if not source_link.is_indirect:
                        source_link = source_pdf.make_indirect(source_link)
                    restored = output_pdf.copy_foreign(source_link)
                    if "/P" in source_link:
                        restored["/P"] = output_pdf_page.obj
                    target_index = destination_page_index(
                        local_destination(source_link)
                    )
                    output_destination = local_destination(restored)
                    if target_index is not None and output_destination is not None:
                        output_destination[0] = output_pdf.pages[target_index].obj
                    return restored

                source_links = [
                    annotation for annotation in source_annots if is_link(annotation)
                ]
                output_non_links = [
                    annotation
                    for annotation in existing_annots
                    if not is_link(annotation)
                ]
                if len(source_annots) == len(existing_annots) and all(
                    is_link(source_annot) == is_link(output_annot)
                    for source_annot, output_annot in zip(
                        source_annots, existing_annots
                    )
                ):
                    # Keep non-link annotations at their existing array positions.
                    annots = pikepdf.Array(
                        (
                            copy_link(source_annot)
                            if is_link(source_annot)
                            else output_annot
                        )
                        for source_annot, output_annot in zip(
                            source_annots, existing_annots
                        )
                    )
                else:
                    # Preserve every interactive non-link object even if the
                    # renderer changed link array multiplicity or ordering.
                    restored_links = [
                        copy_link(annotation) for annotation in source_links
                    ]
                    annots = pikepdf.Array(output_non_links + restored_links)
                if annots:
                    output_pdf_page.obj["/Annots"] = annots
                else:
                    if "/Annots" in output_pdf_page.obj:
                        del output_pdf_page.obj["/Annots"]
            output_pdf.save(annotations_temporary, compress_streams=False)
        os.replace(annotations_temporary, output)
        return True
    finally:
        Path(annotations_temporary).unlink(missing_ok=True)


def _boxes_match(left, right, names):
    return all(
        abs(a - b) <= 0.01
        for name in names
        for a, b in zip(getattr(left, name), getattr(right, name))
    )


def restore_retain_form_page_tree(
    source, output, *, pages: Iterable[int] | None
) -> bool:
    """Keep a safe native AcroForm tree while installing rendered page artwork.

    Only the changed page content streams and resource dictionaries are copied
    onto the source page tree. This retains the original field hierarchy,
    annotation references, page rotations, and page boxes. Catalog structures
    that need specialized handling, including signatures, optional content,
    XFA, permissions, and tagged structure, are left to their existing paths.
    """
    source = Path(source)
    output = Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("RetainPDF form restore requires a separate source PDF")

    with fitz.open(source) as original, fitz.open(output) as rendered:
        if not _has_safe_acroform_page_tree(original):
            return False
        if len(original) != len(rendered):
            raise ValueError("RetainPDF form restore requires matching page counts")
        page_indices = (
            set(range(len(original)))
            if pages is None
            else _display_page_indices(original, pages)
        )
        for index in page_indices:
            source_page = original[index]
            output_page = rendered[index]
            if output_page.rotation not in {0, source_page.rotation}:
                raise ValueError(
                    f"RetainPDF form output has unexpected page rotation (page {index + 1})"
                )
            if not _boxes_match(output_page, source_page, ("mediabox", "cropbox")):
                raise ValueError(
                    f"RetainPDF form output changed page boxes before grafting (page {index + 1})"
                )

    _graft_rendered_page_artwork(source, output, output, page_indices)
    return True


def _graft_rendered_page_artwork(source, rendered, output, pages):
    """Install translated content without copying or renumbering field relationships."""
    import pikepdf

    fd, staged = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".interactive-restore.tmp.pdf",
        dir=output.parent,
    )
    os.close(fd)
    try:
        with pikepdf.open(source) as original, pikepdf.open(rendered) as translated:
            for index in sorted(pages):
                native = original.pages[index].obj
                candidate = translated.pages[index].obj
                for key in ("/Contents", "/Resources"):
                    artwork = candidate.get(key)
                    if artwork is not None:
                        if not artwork.is_indirect:
                            artwork = translated.make_indirect(artwork)
                        native[key] = original.copy_foreign(artwork)
                    elif key in native:
                        del native[key]
            original.save(staged, compress_streams=False)
        os.replace(staged, output)
    finally:
        if os.path.exists(staged):
            os.unlink(staged)
