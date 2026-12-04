"""Navigation annotations for composed bilingual PDF pages."""

import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import fitz

from pdf2zh.pdf_destinations import (
    LocalDestinations,
    has_destination_names,
    map_destination,
    native_to_display,
    pdf_number,
)
from pdf2zh.pdf_link_geometry import place_quads, read_quads

_MAIL_LOCAL_PART = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~%-]+$")
_DESTINATION_ARRAY = re.compile(r"^\[\s*(\d+)\s+\d+\s+R\s*(.+?)\s*\]$", re.S)
_LINK_STYLE_KEYS = (("Border", "array"), ("BS", "dict"), ("C", "array"), ("H", "name"))
_KNOWN_LINK_KINDS = frozenset(
    getattr(fitz, f"LINK_{name}")
    for name in ("GOTO", "GOTOR", "LAUNCH", "URI", "NAMED", "NONE")
    if hasattr(fitz, f"LINK_{name}")
)


def _safe_uri(value):
    """Accept ordinary web and mail links while rejecting malformed actions."""
    if (
        not isinstance(value, str)
        or not value
        or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        return False
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        if scheme in {"http", "https"}:
            port = parsed.port
            return bool(
                parsed.hostname
                and parsed.username is None
                and parsed.password is None
                and (port is None or 0 < port < 65536)
            )
        if scheme != "mailto":
            return False
    except (TypeError, ValueError):
        return False

    # Encoded newlines can alter mail headers in some clients.
    if parsed.netloc or not parsed.path or re.search(r"%0[ad]", value, re.IGNORECASE):
        return False
    for mailbox in parsed.path.split(","):
        if mailbox.count("@") != 1:
            return False
        local, domain = mailbox.rsplit("@", 1)
        if not local or not domain or not _MAIL_LOCAL_PART.fullmatch(local):
            return False
        if domain.startswith(".") or domain.endswith(".") or ".." in domain:
            return False
        labels = domain.split(".")
        if any(
            not label
            or not label[0].isalnum()
            or not label[-1].isalnum()
            or any(not (char.isalnum() or char == "-") for char in label)
            for label in labels
        ):
            return False
    return True


def _rect_signature(value):
    try:
        rect = fitz.Rect(value)
        values = tuple(round(float(number), 3) for number in rect)
        return (
            values
            if rect.is_valid
            and not rect.is_empty
            and all(math.isfinite(number) for number in values)
            else None
        )
    except (TypeError, ValueError, OverflowError):
        return None


def _link_signature(link):
    """Return a stable identity used to avoid adding an existing annotation twice."""
    kind = link.get("kind")
    rect = _rect_signature(link.get("from"))
    if rect is None:
        return None
    if kind == fitz.LINK_URI:
        uri = link.get("uri")
        return (kind, rect, uri) if isinstance(uri, str) else None
    if kind == fitz.LINK_GOTO:
        page = link.get("page")
        if isinstance(page, bool) or not isinstance(page, int):
            return None
        try:
            point = fitz.Point(link.get("to"))
            target = (round(float(point.x), 3), round(float(point.y), 3))
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(math.isfinite(value) for value in target):
            return None
        try:
            zoom = float(link.get("zoom", 0.0) or 0.0)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(zoom):
            return None
        return (kind, rect, page, target, round(zoom, 6))
    return None


def _copy_panel_links(
    source_page,
    target_page,
    panel_rect,
    x_offset,
    y_offset,
    destination_offsets,
    *,
    source_destinations=None,
    target_destinations=None,
):
    """Copy safe native link actions into one clipped bilingual panel."""
    try:
        source_links = list(_native_link_regions(source_page))
    except (AttributeError, RuntimeError, ValueError, fitz.mupdf.FzErrorBase):
        # A damaged annotation array should not block the rest of the export.
        return
    source_destinations = source_destinations or LocalDestinations(source_page.parent)
    target_destinations = target_destinations or LocalDestinations(target_page.parent)
    existing = {
        (
            _rect_signature(region),
            _quad_signature(quads),
            target_destinations.link(xref),
        )
        for xref, region, quads in _native_link_regions(target_page)
    }
    pending = []
    for xref, region, quads in source_links:
        action = source_destinations.link(xref)
        if action is None:
            continue
        kind, index, value, flags = action
        if kind == "URI" and not _safe_uri(value):
            continue
        rect = (region + (x_offset, y_offset, x_offset, y_offset)) & panel_rect
        bounds = _rect_signature(rect)
        if bounds is None:
            continue
        quads = place_quads(quads, (x_offset, y_offset), rect)
        if quads == ():
            continue
        if kind == "GoTo":
            if not 0 <= index < len(destination_offsets):
                continue
            value = map_destination(
                value,
                source_page.parent[index],
                target_page.parent[index],
                destination_offsets[index],
            )
        action = (kind, index, value, flags)
        signature = (bounds, _quad_signature(quads), action)
        if signature not in existing:
            pending.append(
                (
                    rect,
                    quads,
                    action,
                    _native_link_style(
                        source_page.parent,
                        xref,
                    ),
                )
            )
            existing.add(signature)
    _append_native_links(target_page, pending)


def _quad_signature(quads):
    return (
        None
        if quads is None
        else tuple(
            tuple(round(coordinate, 3) for point in quad for coordinate in point)
            for quad in quads
        )
    )


def _native_link_regions(page):
    """Read native hotspot geometry that is unavailable through get_links()."""
    transform = native_to_display(page)
    pdf = fitz.mupdf.pdf_document_from_fz_document(page.parent)
    for xref, subtype, *_ in page.annot_xrefs():
        if subtype != fitz.PDF_ANNOT_LINK or not _valid_xref(xref):
            continue
        try:
            annotation = fitz.mupdf.pdf_load_object(pdf, xref)
            rectangle = annotation.pdf_dict_gets("Rect")
            if rectangle.pdf_array_len() != 4 or not all(
                rectangle.pdf_array_get(i).pdf_is_number() for i in range(4)
            ):
                continue
            native = rectangle.pdf_to_rect()
            region = fitz.Rect(native.x0, native.y0, native.x1, native.y1)
            quads = read_quads(annotation, region, transform)
        except fitz.mupdf.FzErrorBase:
            continue
        yield xref, region * transform, quads


def _native_link_style(document, xref):
    """Return portable link styles, empty when the source defines none.

    ``None`` means at least one style field exists but cannot be copied safely;
    an empty tuple means those fields were read and are absent on the source.
    """
    copied = []
    has_style = False
    for key, expected_type in _LINK_STYLE_KEYS:
        kind, value = document.xref_get_key(xref, key)
        if kind == "null":
            continue
        has_style = True
        if kind == "xref":
            value = document.xref_object(
                int(value.split()[0]), compressed=False
            ).strip()
            kind = (
                "array"
                if value.startswith("[")
                else (
                    "dict"
                    if value.startswith("<<")
                    else "name" if value.startswith("/") else "other"
                )
            )
        if kind != expected_type:
            return None
        # These style values are scalar arrays / dictionaries. Never copy a
        # reference that would point back into the source PDF after composition.
        if re.search(r"\b\d+\s+\d+\s+R\b", value):
            return None
        copied.append((key, value))
    return tuple(copied) if has_style else ()


def _append_native_links(page, links):
    if not links:
        return
    document = page.parent
    kind, annotations = document.xref_get_key(page.xref, "Annots")
    if kind == "xref":
        annotations = document.xref_object(int(annotations.split()[0])).strip()
    elif kind == "null":
        annotations = "[]"
    if not (annotations.startswith("[") and annotations.endswith("]")):
        return

    references = []
    to_native = ~native_to_display(page)
    for rect, quads, (kind, target_index, value, flags), style in links:
        coordinates = " ".join(pdf_number(number) for number in rect * to_native)
        quad_entry = ""
        if quads is not None:
            points = " ".join(
                pdf_number(number)
                for quad in quads
                for point in quad
                for number in point * to_native
            )
            quad_entry = f"/QuadPoints [{points}] "
        if kind == "GoTo":
            target_xref = document.page_xref(target_index)
            destination = f"/Dest [{target_xref} 0 R {value}]"
        elif kind == "Named":
            destination = f"/A << /S /Named /N /{value} >>"
        else:
            destination = f"/A << /S /URI /URI {fitz.get_pdf_str(value)} >>"
        if style is None:
            # Keep the previous fallback when a style exists but cannot be
            # copied safely. A confirmed empty source style must stay omitted.
            style_entry = "/BS << /W 0 >>"
        else:
            # Do not add /BS /W 0 when the source has no style: viewers may
            # otherwise ignore the PDF default /Border.
            style_entry = " ".join(f"/{key} {value}" for key, value in style)
        xref = document.get_new_xref()
        document.update_object(
            xref,
            f"<< /Type /Annot /Subtype /Link /Rect [{coordinates}] "
            f"{quad_entry}{style_entry} /F {flags} {destination} >>",
        )
        references.append(f"{xref} 0 R")
    document.xref_set_key(
        page.xref, "Annots", f"{annotations[:-1]} {' '.join(references)} ]"
    )


def copy_side_by_side_links(
    source, mono, dual, *, translated_first=False, center_vertically=False
):
    """Preserve safe links after all side-by-side pages exist.

    Source and translated pages may have different dimensions. Their links use
    PyMuPDF's displayed page coordinates, so cropped and rotated page geometry
    can be offset directly into the corresponding composite panel. GOTO points
    are mapped to the matching panel on their destination page.
    """
    page_count = len(source)
    if len(mono) != page_count or len(dual) != page_count:
        raise ValueError(
            "side-by-side links require matching source, mono, and dual page counts"
        )

    source_sizes = [
        (float(source[index].rect.width), float(source[index].rect.height))
        for index in range(page_count)
    ]
    mono_sizes = [
        (float(mono[index].rect.width), float(mono[index].rect.height))
        for index in range(page_count)
    ]

    source_destinations = []
    mono_destinations = []
    for target_index, (
        (target_source_width, target_source_height),
        (target_mono_width, target_mono_height),
    ) in enumerate(zip(source_sizes, mono_sizes)):
        target_height = float(dual[target_index].rect.height)
        source_y = (
            max(0.0, (target_height - target_source_height) / 2)
            if center_vertically
            else 0.0
        )
        mono_y = (
            max(0.0, (target_height - target_mono_height) / 2)
            if center_vertically
            else 0.0
        )
        if translated_first:
            source_destinations.append((target_mono_width, source_y))
            mono_destinations.append((0.0, mono_y))
        else:
            source_destinations.append((0.0, source_y))
            mono_destinations.append((target_source_width, mono_y))

    native_source = LocalDestinations(source)
    native_mono = LocalDestinations(mono)
    native_dual = LocalDestinations(dual)
    for index in range(page_count):
        dual_page = dual[index]
        dual_rect = dual_page.rect
        source_width, source_height = source_sizes[index]
        mono_width, mono_height = mono_sizes[index]
        source_x, source_y = source_destinations[index]
        mono_x, mono_y = mono_destinations[index]

        source_panel = (
            fitz.Rect(
                source_x,
                source_y,
                source_x + source_width,
                source_y + source_height,
            )
            & dual_rect
        )
        mono_panel = (
            fitz.Rect(
                mono_x,
                mono_y,
                mono_x + mono_width,
                mono_y + mono_height,
            )
            & dual_rect
        )

        _copy_panel_links(
            source[index],
            dual_page,
            source_panel,
            source_x,
            source_y,
            source_destinations,
            source_destinations=native_source,
            target_destinations=native_dual,
        )
        _copy_panel_links(
            mono[index],
            dual_page,
            mono_panel,
            mono_x,
            mono_y,
            mono_destinations,
            source_destinations=native_mono,
            target_destinations=native_dual,
        )


def insert_alternating_pdf_pages(source, mono, dual):
    """Interleave complete source and translated PDFs while keeping GOTO targets.

    Inserting one page at a time drops links whose destination is outside that
    single-page insertion range. Importing each document as a whole preserves
    its internal destinations; moving the imported translated pages between
    source pages then lets PyMuPDF update target page indices by page xref.
    """
    page_count = len(source)
    if len(mono) != page_count:
        raise ValueError(
            "alternating pages require matching source and mono page counts"
        )
    if len(dual):
        raise ValueError("alternating pages require an empty destination document")

    dual.insert_pdf(source, links=True, annots=True)
    dual.insert_pdf(mono, links=True, annots=True)
    for index in range(page_count):
        dual.move_page(page_count + index, to=2 * index + 1)
    restore_alternating_goto_positions(source, mono, dual)


def _needs_native_interleave(document):
    from pdf2zh.pdf_optional_content import has_optional_content

    if (
        document.is_form_pdf
        or has_destination_names(document)
        or has_optional_content(document)
    ):
        return True
    destinations = LocalDestinations(document)
    for page in document:
        for xref, subtype, *_ in page.annot_xrefs():
            if subtype != fitz.PDF_ANNOT_LINK:
                return True
            if (
                _valid_xref(xref)
                and document.xref_get_key(xref, "QuadPoints")[0] != "null"
            ):
                return True
            action = destinations.link(xref)
            if action is None:
                continue
            kind, _, value, flags = action
            if (
                flags
                or kind == "Named"
                or (
                    kind == "GoTo"
                    and (not value.startswith("/XYZ ") or "null" in value)
                )
            ):
                return True
    return False


def interleave_native_pages(source, mono, *, translated_first=False):
    """Compose interactive pages while keeping local destinations and editable fields."""
    if not (_needs_native_interleave(source) or _needs_native_interleave(mono)):
        return None

    import pikepdf

    from pdf2zh.pdf_optional_content import merge_imported_layers

    if not hasattr(pikepdf.Pdf, "add_pages_from"):
        return None
    if len(source) != len(mono):
        raise ValueError("alternating form pages require matching page counts")

    with TemporaryDirectory(prefix="pdf2zh-form-pairs-") as folder:
        source_path = Path(folder) / "source.pdf"
        mono_path = Path(folder) / "translated.pdf"
        output_path = Path(folder) / "paired.pdf"
        source.save(source_path, garbage=0, clean=False)
        mono.save(mono_path, garbage=0, clean=False)
        with pikepdf.open(source_path) as paired, pikepdf.open(mono_path) as translated:
            count = len(paired.pages)
            original_form = paired.Root.get("/AcroForm", {})
            original_fields = list(original_form.get("/Fields", ()))
            original_calculations = list(original_form.get("/CO", ()))
            # Copy both complete trees before moving pages, so AcroForm fields
            # and internal destinations continue to point at the same objects.
            paired.add_pages_from(translated, forms="preserve")
            merge_imported_layers(paired, translated)
            translated_form = translated.Root.get("/AcroForm", {})
            if any("/Kids" in field for field in translated_form.get("/Fields", ())):
                _restore_copied_field_tree(
                    paired, translated, count, original_fields, original_calculations
                )
            _keep_relative_page_actions(paired, source, 0)
            _keep_relative_page_actions(paired, mono, count)
            offset = 0 if translated_first else 1
            for index in range(count):
                page = paired.pages[count + index]
                del paired.pages[count + index]
                paired.pages.insert(2 * index + offset, page)
            paired.save(output_path, compress_streams=False)
        return fitz.open(stream=output_path.read_bytes(), filetype="pdf")


def _keep_relative_page_actions(paired, document, offset):
    """Advance to the next page in the same language as the link."""
    import pikepdf

    last = len(document) - 1
    for index in range(len(document)):
        page = paired.pages[offset + index].obj
        for link in page.get("/Annots", ()):
            if link.get("/Subtype") != pikepdf.Name.Link or "/Dest" in link:
                continue
            action = link.get("/A")
            if (
                not isinstance(action, pikepdf.Dictionary)
                or action.get("/S") != pikepdf.Name.Named
            ):
                continue
            name = action.get("/N")
            if name == pikepdf.Name.NextPage:
                target = index + 1
            elif name == pikepdf.Name.PrevPage:
                target = index - 1
            elif name == pikepdf.Name.FirstPage:
                target = 0
            elif name == pikepdf.Name.LastPage:
                target = last
            else:
                continue
            del link["/A"]
            if 0 <= target <= last:
                origin = fitz.Point(0, 0) * ~native_to_display(document[target])
                link.Dest = pikepdf.Array(
                    [
                        paired.pages[offset + target].obj,
                        pikepdf.Name.XYZ,
                        float(pdf_number(origin.x)),
                        float(pdf_number(origin.y)),
                        None,
                    ]
                )


def _restore_copied_field_tree(
    paired, translated, count, original_fields, original_calculations
):
    """Reconnect widget copies to one translated field tree across all pages."""
    import pikepdf

    for original, output in zip(translated.pages, paired.pages[count:], strict=True):
        widgets = [
            annot
            for annot in original.obj.get("/Annots", ())
            if annot.get("/Subtype") == pikepdf.Name.Widget
        ]
        annotations = output.obj.get("/Annots", ())
        positions = [
            index
            for index, annot in enumerate(annotations)
            if annot.get("/Subtype") == pikepdf.Name.Widget
        ]
        for index, source in zip(positions, widgets, strict=True):
            widget = paired.copy_foreign(source)
            widget.P = output.obj
            annotations[index] = widget

    original_names = {str(field.T) for field in original_fields if "/T" in field}
    imported_fields = []
    translated_form = translated.Root.AcroForm
    for source in translated_form.Fields:
        field = paired.copy_foreign(source)
        if "/T" in field:
            name = str(source.T)
            alias = name
            counter = 1
            while alias in original_names:
                alias = f"{name}+{counter}"
                counter += 1
            original_names.add(alias)
            if alias != name:
                field.T = pikepdf.String(alias)
        imported_fields.append(field)
    output_form = paired.Root.AcroForm
    output_form.Fields = pikepdf.Array(original_fields + imported_fields)
    calculations = original_calculations + [
        paired.copy_foreign(field) for field in translated_form.get("/CO", ())
    ]
    if calculations or "/CO" in output_form:
        output_form.CO = pikepdf.Array(calculations)


def restore_alternating_goto_positions(source, mono, dual, *, translated_first=False):
    """Restore local destinations and rotated link bounds after PyMuPDF imports."""
    # PyMuPDF 1.25 applies the link's source-page transform to the GOTO
    # coordinates during insert_pdf. Restore each original destination using
    # the interleaved page number and the destination-page transform.
    page_count = len(source)
    documents = (mono, source) if translated_first else (source, mono)
    for panel, document in enumerate(documents):
        for index, original in enumerate(document):
            page = dual[2 * index + panel]

            # On rotated pages, Page.update_link works in displayed coordinates
            # and can rewrite the annotation rectangle while repairing its
            # destination. Pair the full imported link sequence first, then
            # restore local GoTo arrays and rectangles in their native PDF
            # coordinate space when both source and imported page frames match.
            original_links = original.get_links()
            imported_links = page.get_links()
            safe_sequence = len(original_links) == len(imported_links)
            if safe_sequence:
                for source_link, imported_link in zip(original_links, imported_links):
                    kind = source_link.get("kind")
                    if (
                        kind != imported_link.get("kind")
                        or kind not in _KNOWN_LINK_KINDS
                    ):
                        safe_sequence = False
                        break
                    if kind == fitz.LINK_GOTO:
                        target_index = source_link.get("page")
                        if (
                            isinstance(target_index, bool)
                            or not isinstance(target_index, int)
                            or not 0 <= target_index < page_count
                            or imported_link.get("page") != 2 * target_index + panel
                        ):
                            safe_sequence = False
                            break

            if safe_sequence and (
                original.rotation
                or any(
                    dual[2 * link["page"] + panel].rotation
                    for link in original_links
                    if link.get("kind") == fitz.LINK_GOTO
                )
            ):
                for source_link, imported_link in zip(original_links, imported_links):
                    kind = source_link.get("kind")
                    if kind == fitz.LINK_URI:
                        if (
                            not original.rotation
                            or source_link.get("uri") != imported_link.get("uri")
                            or not _same_page_frame(original, page)
                        ):
                            continue
                    elif kind == fitz.LINK_GOTO:
                        target_index = source_link["page"]
                        target_page_index = 2 * target_index + panel
                        if not (original.rotation or dual[target_page_index].rotation):
                            continue
                        if not _same_page_frame(original, page) or not _same_page_frame(
                            document[target_index], dual[target_page_index]
                        ):
                            continue
                    else:
                        continue
                    source_rect = _raw_link_rect(document, source_link)
                    imported_xref = imported_link.get("xref")
                    if source_rect is None or not _valid_xref(imported_xref):
                        continue
                    if kind == fitz.LINK_GOTO:
                        source_destination = _raw_goto_destination(
                            document, source_link, target_index
                        )
                        if source_destination is None:
                            continue
                        target_xref = dual[target_page_index].xref
                        destination_key, suffix = source_destination
                        if destination_key == "Dest":
                            dual.xref_set_key(imported_xref, "A", "null")
                        dual.xref_set_key(
                            imported_xref,
                            destination_key,
                            f"[{target_xref} 0 R {suffix}]",
                        )
                    dual.xref_set_key(imported_xref, "Rect", source_rect)

            if page.rotation:
                continue
            positions = {}
            for link in original_links:
                if link["kind"] == fitz.LINK_GOTO and 0 <= link["page"] < page_count:
                    target = 2 * link["page"] + panel
                    key = (target, _rect_signature(link["from"]))
                    positions.setdefault(key, []).append(link)
            if not positions:
                continue
            for link in imported_links:
                if link["kind"] != fitz.LINK_GOTO:
                    continue
                target = link["page"]
                originals = positions.get((target, _rect_signature(link["from"])))
                if not originals or dual[target].rotation:
                    continue
                expected = originals.pop(0)
                if link["to"] != expected["to"] or link["zoom"] != expected["zoom"]:
                    page.update_link(
                        {**link, "to": expected["to"], "zoom": expected["zoom"]}
                    )


def _same_page_frame(source_page, imported_page):
    return (
        source_page.rotation == imported_page.rotation
        and tuple(source_page.mediabox) == tuple(imported_page.mediabox)
        and tuple(source_page.cropbox) == tuple(imported_page.cropbox)
    )


def _valid_xref(xref):
    return isinstance(xref, int) and not isinstance(xref, bool) and xref > 0


def _raw_link_rect(document, link):
    xref = link.get("xref")
    if not _valid_xref(xref):
        return None
    kind, value = document.xref_get_key(xref, "Rect")
    return value if kind == "array" else None


def _raw_goto_destination(document, link, target_index):
    """Return a direct native GoTo array suffix for a validated target page."""
    xref = link.get("xref")
    if not _valid_xref(xref):
        return None
    action_kind, action_type = document.xref_get_key(xref, "A/S")
    key = "A/D" if action_kind == "name" and action_type == "/GoTo" else "Dest"
    value_kind, value = document.xref_get_key(xref, key)
    if value_kind != "array":
        return None
    match = _DESTINATION_ARRAY.match(value)
    if not match or int(match.group(1)) != document[target_index].xref:
        return None
    suffix = match.group(2).strip()
    return (key, suffix) if suffix else None


def copy_source_page_labels(source, target, *, alternating=False):
    """Keep explicit source page labels, sharing each label across its pair."""
    rules = source.get_page_labels()
    if not rules:
        return False
    if len(target) != len(source) * (2 if alternating else 1):
        raise ValueError("page labels require the full source page sequence")
    if alternating:
        labels = [page.get_label() for page in source]
        if all(
            page.get_label() == labels[index // 2] for index, page in enumerate(target)
        ):
            return False
        # A prefix-only rule applies the same logical label to both pages.
        rules = [
            {"startpage": 2 * index, "prefix": label, "style": ""}
            for index, label in enumerate(labels)
        ]
    elif target.get_page_labels() == rules:
        return False
    target.set_page_labels(rules)
    return True
