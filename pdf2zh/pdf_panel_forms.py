"""Preserve editable form fields when PDF pages are composed into panels."""

from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import fitz
import pikepdf

from pdf2zh.pdf_destinations import native_to_display

_GEOMETRY_TOLERANCE = 0.01
_WIDGET_FLAGS_UNSUPPORTED = 8 | 16
_NOT_ON_SCREEN = 1 | 2 | 32
_DA_FONT = re.compile(r"/([^\s()<>\[\]{}/%]+)(\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s+Tf)")


@dataclass(frozen=True)
class _Widget:
    reference: tuple[int, int]
    native_rect: fitz.Rect
    display_rect: fitz.Rect


@dataclass(frozen=True)
class PanelForms:
    """A source copy and the page widgets removed before visual flattening."""

    source: Path
    pages: dict[int, list[_Widget]]


def _reference(obj):
    return obj.objgen if isinstance(obj, pikepdf.Object) and obj.is_indirect else None


def _display_rect(widget, transform):
    rect = widget.get("/Rect")
    if not isinstance(rect, pikepdf.Array) or len(rect) != 4:
        raise ValueError("cannot position a PDF form widget without a four-point /Rect")
    try:
        bounds = fitz.Rect(tuple(float(value) for value in rect)).normalize()
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "cannot position a PDF form widget with a malformed /Rect"
        ) from error
    if not bounds.is_valid or bounds.is_empty or bounds.is_infinite:
        raise ValueError("cannot position a PDF form widget with an empty /Rect")
    return bounds, bounds * transform


def _normal_appearance(annotation):
    appearance = annotation.get("/AP")
    if not isinstance(appearance, pikepdf.Dictionary):
        return None
    normal = appearance.get("/N")
    if isinstance(normal, pikepdf.Dictionary):
        state = annotation.get("/AS")
        return normal.get(str(state)) if isinstance(state, pikepdf.Name) else None
    return normal


def _visible_annotation_rect(annotation, transform):
    rect = annotation.get("/Rect")
    if not isinstance(rect, pikepdf.Array) or len(rect) != 4:
        return None
    try:
        bounds = fitz.Rect(tuple(float(value) for value in rect)).normalize()
    except (TypeError, ValueError, OverflowError):
        return None
    if not bounds.is_valid or bounds.is_empty or bounds.is_infinite:
        return None
    return bounds * transform


def _has_appearance(widget):
    normal = _normal_appearance(widget)
    return isinstance(normal, pikepdf.Stream) or (
        isinstance(normal, pikepdf.Dictionary)
        and any(isinstance(value, pikepdf.Stream) for value in normal.values())
    )


def _native_widget_references(form):
    if not isinstance(form, pikepdf.Dictionary):
        return set()
    pending = _field_roots(form)
    seen = set()
    widgets = set()
    while pending:
        field = pending.pop()
        reference = _reference(field)
        if reference is None or reference in seen:
            return None
        seen.add(reference)
        if field.get("/FT") == pikepdf.Name.Sig or "/A" in field or "/AA" in field:
            return None
        if field.get("/Subtype") == pikepdf.Name.Widget:
            widgets.add(reference)
        kids = field.get("/Kids")
        if isinstance(kids, pikepdf.Array):
            pending.extend(
                item for item in kids if isinstance(item, pikepdf.Dictionary)
            )
    return widgets


def _remove_widgets_from_tree(form):
    """Drop the disposable visual copy's field graph before flattening."""
    if not isinstance(form, pikepdf.Dictionary):
        return
    form.Fields = pikepdf.Array()
    if "/CO" in form:
        del form["/CO"]
    if "/XFA" in form:
        del form["/XFA"]


def detach_panel_forms(pdf, document, source):
    """Remove widgets from a temporary flattening view and retain their source."""
    form = pdf.Root.get("/AcroForm", {})
    if "/XFA" in form or "/Perms" in pdf.Root:
        # XFA owns a separate form model that cannot be combined as two native panels.
        return None
    pages = {}
    candidates = {}
    page_widget_references = []
    for index, pdf_page in enumerate(pdf.pages):
        page = pdf_page.obj
        annotations = page.get("/Annots")
        if not isinstance(annotations, pikepdf.Array):
            continue
        retained = []
        widgets = []
        blockers = []
        transform = native_to_display(document[index])
        for annotation in annotations:
            if not isinstance(annotation, pikepdf.Dictionary):
                retained.append(annotation)
                continue
            if annotation.get("/Subtype") != pikepdf.Name.Widget:
                retained.append(annotation)
                flags = annotation.get("/F", 0)
                if type(flags) is int and flags & _NOT_ON_SCREEN:
                    continue
                rect = _visible_annotation_rect(annotation, transform)
                if rect is not None:
                    blockers.append(rect)
                continue
            reference = _reference(annotation)
            if reference is None:
                return None
            page_widget_references.append(reference)
            flags = annotation.get("/F", 0)
            if (
                "/OC" in annotation
                or "/StructParent" in annotation
                or "/A" in annotation
                or "/AA" in annotation
                or (type(flags) is int and flags & _WIDGET_FLAGS_UNSUPPORTED)
                or not _has_appearance(annotation)
            ):
                return None
            try:
                native_rect, display_rect = _display_rect(annotation, transform)
            except ValueError:
                return None
            if not document[index].rect.contains(display_rect):
                return None
            widgets.append(_Widget(reference, native_rect, display_rect))
        if widgets:
            candidates[index] = (page, retained, widgets, blockers)
    if not candidates:
        return None
    if len(page_widget_references) != len(set(page_widget_references)):
        return None
    tree_widget_references = _native_widget_references(form)
    if tree_widget_references is None or tree_widget_references != set(
        page_widget_references
    ):
        return None
    for page, _, widgets, blockers in candidates.values():
        if any(
            widget.display_rect.intersects(blocker)
            for widget in widgets
            for blocker in blockers
        ):
            return None
    for index, (page, retained, widgets, _) in candidates.items():
        page.Annots = pikepdf.Array(retained)
        pages[index] = widgets
    _remove_widgets_from_tree(form)
    return PanelForms(Path(source), pages)


def _field_roots(form):
    fields = form.get("/Fields") if isinstance(form, pikepdf.Dictionary) else None
    return list(fields) if isinstance(fields, pikepdf.Array) else []


def _fully_qualified_name(parts):
    return ".".join(parts)


def _effective_default_appearance(node, inherited, form_default):
    current = node.get("/DA")
    if isinstance(current, pikepdf.String):
        return str(current)
    return inherited if inherited is not None else form_default


def _resource_aliases(output, source, output_resources, source_resources, *, prefix):
    aliases = {}
    if not isinstance(source_resources, pikepdf.Dictionary):
        return (
            output_resources
            if isinstance(output_resources, pikepdf.Dictionary)
            else pikepdf.Dictionary()
        ), aliases
    if not isinstance(output_resources, pikepdf.Dictionary):
        output_resources = pikepdf.Dictionary()
    for category_name, incoming in source_resources.items():
        if not isinstance(incoming, pikepdf.Dictionary):
            continue
        category = str(category_name)
        current = output_resources.get(category_name)
        if not isinstance(current, pikepdf.Dictionary):
            current = pikepdf.Dictionary()
            output_resources[category_name] = current
        for raw_name, resource in incoming.items():
            name = str(raw_name).lstrip("/")
            if isinstance(resource, pikepdf.Object) and not resource.is_indirect:
                resource = source.make_indirect(resource)
            if raw_name not in current:
                current[raw_name] = output.copy_foreign(resource)
                continue
            # Keep source and translation resources distinct even when they use
            # the same PDF name for different font or appearance objects.
            suffix = 1
            alias = f"{name}_{prefix}"
            while pikepdf.Name("/" + alias) in current:
                suffix += 1
                alias = f"{name}_{prefix}_{suffix}"
            current[pikepdf.Name("/" + alias)] = output.copy_foreign(resource)
            aliases[(category, name)] = alias
    return output_resources, aliases


def _rewrite_default_appearance(value, aliases):
    if not aliases or not isinstance(value, pikepdf.String):
        return value

    def replace(match):
        alias = aliases.get(("/Font", match.group(1)))
        return "/" + alias + match.group(2) if alias is not None else match.group(0)

    return pikepdf.String(_DA_FONT.sub(replace, str(value)))


def _copy_form_tree(output, source, *, imported_names, output_form, source_prefix):
    source_form = source.Root.get("/AcroForm")
    roots = _field_roots(source_form)
    copied_roots = [output.copy_foreign(root) for root in roots]
    source_default = (
        source_form.get("/DA") if isinstance(source_form, pikepdf.Dictionary) else None
    )
    source_resources = (
        source_form.get("/DR") if isinstance(source_form, pikepdf.Dictionary) else None
    )
    target_resources = output_form.get("/DR")
    target_resources, aliases = _resource_aliases(
        output,
        source,
        target_resources,
        source_resources,
        prefix=source_prefix,
    )
    output_form.DR = target_resources
    source_default_q = (
        source_form.get("/Q") if isinstance(source_form, pikepdf.Dictionary) else None
    )
    name_map = {}
    field_pairs = []

    def prepare_names(
        source_node, copied_node, parent_parts=(), inherited_da=None, inherited_q=None
    ):
        raw_name = source_node.get("/T")
        name = str(raw_name) if isinstance(raw_name, pikepdf.String) else None
        parts = parent_parts + ((name,) if name else ())
        if name:
            full_name = _fully_qualified_name(parts)
            alias = name
            counter = 1
            while _fully_qualified_name(parent_parts + (alias,)) in imported_names:
                alias = f"{name}+{counter}"
                counter += 1
            if alias != name:
                copied_node.T = pikepdf.String(alias)
                parts = parent_parts + (alias,)
                full_name = _fully_qualified_name(parts)
            imported_names.add(full_name)
        effective_da = _effective_default_appearance(
            source_node, inherited_da, source_default
        )
        own_q = source_node.get("/Q")
        effective_q = (
            own_q
            if type(own_q) is int
            else (inherited_q if inherited_q is not None else source_default_q)
        )
        if "/DA" in copied_node:
            copied_node.DA = _rewrite_default_appearance(copied_node.DA, aliases)
        elif "/FT" in source_node and effective_da is not None:
            copied_node.DA = _rewrite_default_appearance(effective_da, aliases)
        if "/DR" in copied_node:
            copied_node.DR = target_resources
        if (
            "/FT" in source_node
            and "/Q" not in copied_node
            and type(effective_q) is int
        ):
            copied_node.Q = effective_q
        source_id = _reference(source_node)
        if source_id is not None:
            name_map[source_id] = copied_node
        field_pairs.append((source_node, copied_node))
        source_kids = source_node.get("/Kids")
        copied_kids = copied_node.get("/Kids")
        if isinstance(source_kids, pikepdf.Array) and isinstance(
            copied_kids, pikepdf.Array
        ):
            for child, copied_child in zip(source_kids, copied_kids, strict=True):
                if isinstance(child, pikepdf.Dictionary) and isinstance(
                    copied_child, pikepdf.Dictionary
                ):
                    prepare_names(child, copied_child, parts, effective_da, effective_q)

    for source_root, copied_root in zip(roots, copied_roots, strict=True):
        prepare_names(source_root, copied_root)
    output_form.Fields = pikepdf.Array(
        list(output_form.get("/Fields", ())) + copied_roots
    )

    if isinstance(source_form, pikepdf.Dictionary):
        if "/NeedAppearances" in source_form and bool(source_form.NeedAppearances):
            output_form.NeedAppearances = True
        if "/SigFlags" in source_form:
            old_flags = output_form.get("/SigFlags", 0)
            new_flags = source_form.get("/SigFlags", 0)
            if type(old_flags) is int and type(new_flags) is int:
                output_form.SigFlags = old_flags | new_flags
        source_calculations = source_form.get("/CO")
        if isinstance(source_calculations, pikepdf.Array):
            existing = list(output_form.get("/CO", ()))
            for calculation in source_calculations:
                calculation_id = _reference(calculation)
                mapped = name_map.get(calculation_id)
                if mapped is not None:
                    existing.append(mapped)
            if existing:
                output_form.CO = pikepdf.Array(existing)

    widget_map = {}
    for source_node, copied_node in field_pairs:
        if source_node.get("/Subtype") == pikepdf.Name.Widget:
            source_id = _reference(source_node)
            if source_id is not None:
                widget_map[source_id] = copied_node
    return widget_map


def _panel_offset(page_index, view, other, *, left, center):
    panel = view[page_index].rect
    neighbor = other[page_index].rect
    output_width = panel.width + neighbor.width
    output_height = max(panel.height, neighbor.height)
    return (
        (
            0 if left else neighbor.width,
            (output_height - panel.height) / 2 if center else 0,
        ),
        output_width,
        output_height,
    )


def _clone_appearance_stream(output, stream, transform):
    copied = output.make_stream(stream.read_bytes())
    for key, value in stream.items():
        if str(key) not in {"/Length", "/Filter", "/DecodeParms"}:
            copied[key] = value
    raw_matrix = stream.get("/Matrix")
    matrix = (
        fitz.Matrix(tuple(float(value) for value in raw_matrix))
        if isinstance(raw_matrix, pikepdf.Array) and len(raw_matrix) == 6
        else fitz.Matrix(1, 0, 0, 1, 0, 0)
    )
    copied["/Matrix"] = pikepdf.Array(
        tuple(float(value) for value in matrix * transform)
    )
    return copied


def _clone_appearance_dictionary(output, widget, transform):
    appearance = widget.get("/AP")
    if not isinstance(appearance, pikepdf.Dictionary):
        return
    copied = pikepdf.Dictionary()
    for key, value in appearance.items():
        if isinstance(value, pikepdf.Stream):
            copied[key] = _clone_appearance_stream(output, value, transform)
        elif isinstance(value, pikepdf.Dictionary):
            states = pikepdf.Dictionary()
            for state, stream in value.items():
                states[state] = (
                    _clone_appearance_stream(output, stream, transform)
                    if isinstance(stream, pikepdf.Stream)
                    else stream
                )
            copied[key] = states
        else:
            copied[key] = value
    widget.AP = copied


def _update_widget_rotation(widget, source_page):
    rotation = source_page.rotation
    characteristics = widget.get("/MK")
    if not rotation:
        return
    copied = pikepdf.Dictionary()
    if isinstance(characteristics, pikepdf.Dictionary):
        for key, value in characteristics.items():
            copied[key] = value
    current = copied.get("/R", 0)
    if type(current) is int:
        copied.R = (current + rotation) % 360
    widget.MK = copied


def _restore_plan(
    output,
    input_pdf,
    plan,
    view,
    other,
    dual,
    *,
    left,
    center,
    imported_names,
    output_form,
    source_prefix,
):
    widget_map = _copy_form_tree(
        output,
        input_pdf,
        imported_names=imported_names,
        output_form=output_form,
        source_prefix=source_prefix,
    )
    for page_index, widgets in plan.pages.items():
        offset, width, height = _panel_offset(
            page_index, view, other, left=left, center=center
        )
        output_page = output.pages[page_index].obj
        output_fit_page = dual[page_index]
        if (
            output_fit_page.rotation
            or abs(output_fit_page.rect.width - width) > _GEOMETRY_TOLERANCE
            or abs(output_fit_page.rect.height - height) > _GEOMETRY_TOLERANCE
        ):
            raise ValueError("side-by-side page does not match its form panels")
        to_native = ~native_to_display(output_fit_page)
        transform = (
            native_to_display(view[page_index])
            * fitz.Matrix(1, 0, 0, 1, offset[0], offset[1])
            * to_native
        )
        annotations = list(output_page.get("/Annots", ()))
        for record in widgets:
            widget = widget_map.get(record.reference)
            if widget is None:
                original = input_pdf.get_object(record.reference)
                widget = output.copy_foreign(original)
            native_rect = record.native_rect * transform
            widget.Rect = pikepdf.Array(tuple(float(value) for value in native_rect))
            widget.P = output_page
            _clone_appearance_dictionary(output, widget, transform)
            _update_widget_rotation(widget, view[page_index])
            annotations.append(widget)
        if annotations:
            output_page.Annots = pikepdf.Array(annotations)


def restore_side_by_side_forms(
    source, mono, dual, plans, *, translated_first=False, center_vertically=False
):
    """Restore editable native widgets to their respective composed panels."""
    if not any(plans):
        return dual
    if not len(source) == len(mono) == len(dual):
        raise ValueError("cannot restore form fields to mismatched side-by-side pages")
    with TemporaryDirectory(prefix="pdf2zh-panel-forms-") as work:
        path = Path(work) / "panels.pdf"
        restored = Path(work) / "with-forms.pdf"
        dual.save(path, garbage=0, clean=False)
        with pikepdf.open(path) as output:
            output_form = output.Root.get("/AcroForm")
            if not isinstance(output_form, pikepdf.Dictionary):
                output_form = pikepdf.Dictionary(Fields=pikepdf.Array())
                output.Root.AcroForm = output.make_indirect(output_form)
            else:
                output_form.Fields = pikepdf.Array(list(output_form.get("/Fields", ())))
            names = set()
            panels = (
                (plans[0], source, mono, not translated_first, "source"),
                (plans[1], mono, source, translated_first, "translation"),
            )
            for plan, view, other, left, prefix in panels:
                if plan is None:
                    continue
                with pikepdf.open(plan.source) as input_pdf:
                    _restore_plan(
                        output,
                        input_pdf,
                        plan,
                        view,
                        other,
                        dual,
                        left=left,
                        center=center_vertically,
                        imported_names=names,
                        output_form=output_form,
                        source_prefix=prefix,
                    )
            output.save(restored, compress_streams=False)
        return fitz.open(stream=restored.read_bytes(), filetype="pdf")
