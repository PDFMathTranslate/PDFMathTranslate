"""Resolve RetainPDF text items to their source optional-content scopes.

PyMuPDF's public text APIs report an OCG *name*, which is not an identity and
does not expose enclosing marked-content or Form scopes.  This module makes a
throw-away, instrumented copy of the source, asks MuPDF's trace device for the
actual page execution tree, and maps its synthetic marker layers back to the
indirect OCG / OCMD objects in the untouched source file.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import tempfile
import unicodedata
from pathlib import Path
from xml.etree import ElementTree

import fitz
import pikepdf

_PROBE_KEY = "/Pdf2zhSourceLayerProbe"
_TEXT_EVENTS = {"fill_text", "stroke_text", "clip_text", "ignore_text"}


@dataclass(frozen=True)
class _TraceText:
    text: str
    conditions: tuple[tuple[int, int], ...]
    points: tuple[tuple[float, float], ...]


def _objgen(obj):
    try:
        if obj.is_indirect and obj.objgen != (0, 0):
            return tuple(map(int, obj.objgen))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return None


def _oc_type(obj):
    if not isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
        return False
    return str(obj.get("/Type", "")) in {"/OCG", "/OCMD"}


def _normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return "".join(ch for ch in text if not ch.isspace() and ch != "\u00ad")


def _page_resource(page_obj):
    current = page_obj
    seen = set()
    while isinstance(current, (pikepdf.Dictionary, pikepdf.Stream)):
        ident = _objgen(current)
        if ident and ident in seen:
            break
        if ident:
            seen.add(ident)
        resources = current.get("/Resources")
        if isinstance(resources, pikepdf.Dictionary):
            return resources
        current = current.get("/Parent")
    return pikepdf.Dictionary()


def _copy_resources(resources):
    """Make private resource/property dictionaries for the scratch document."""
    if not isinstance(resources, pikepdf.Dictionary):
        resources = pikepdf.Dictionary()
    result = pikepdf.Dictionary({str(key): value for key, value in resources.items()})
    old_properties = resources.get("/Properties")
    properties = (
        pikepdf.Dictionary({str(key): value for key, value in old_properties.items()})
        if isinstance(old_properties, pikepdf.Dictionary)
        else pikepdf.Dictionary()
    )
    result["/Properties"] = properties
    return result, properties


def _contents(owner):
    value = owner.get("/Contents")
    if isinstance(value, pikepdf.Array):
        return list(value), True
    if isinstance(value, pikepdf.Stream):
        return [value], False
    return [], False


def _set_contents(owner, streams, is_array):
    if is_array:
        owner["/Contents"] = pikepdf.Array(streams)
    elif streams:
        owner["/Contents"] = streams[0]


def _marker_instruction(alias):
    return pikepdf.ContentStreamInstruction(
        [pikepdf.Name("/OC"), pikepdf.Name(alias)], pikepdf.Operator("BDC")
    )


def _emc_instruction():
    return pikepdf.ContentStreamInstruction([], pikepdf.Operator("EMC"))


def _trace_xml(path, page_index):
    """Run MuPDF's native XML device; it preserves nested layer events."""
    import pymupdf.mupdf as mupdf

    with fitz.open(path) as document:
        if page_index < 0 or page_index >= len(document):
            return ""
        page = document[page_index]
        buffer = mupdf.fz_new_buffer(128)
        output = mupdf.FzOutput(buffer)
        device = mupdf.fz_new_trace_device(output)
        try:
            mupdf.fz_run_page_contents(
                page.this, device, mupdf.FzMatrix(), mupdf.FzCookie()
            )
            mupdf.fz_close_device(device)
            mupdf.fz_close_output(output)
            return mupdf.fz_buffer_extract(buffer).decode("utf-8", "replace")
        finally:
            # Close may already have been called.  Retain the SWIG wrappers
            # until after extraction; their destructors own MuPDF references.
            del device, output, buffer


def _matrix(value):
    if not value:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    try:
        parts = tuple(float(part) for part in value.split())
        if len(parts) == 6 and all(math.isfinite(part) for part in parts):
            return parts
    except (AttributeError, TypeError, ValueError):
        pass
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _trace_text_events(xml, marker_names):
    """Return native text events with the enclosing synthetic marker path."""
    try:
        # MuPDF emits a sequence of top-level diagnostic elements, not one
        # document element.  Add a private wrapper for the XML parser.
        root = ElementTree.fromstring(f"<trace>{xml}</trace>")
    except ElementTree.ParseError:
        return []
    events = []

    def visit(element, conditions):
        if element.tag == "layer":
            marker = marker_names.get(element.get("name", ""))
            if marker is not None:
                conditions = conditions + (marker,)
        if element.tag in _TEXT_EVENTS:
            matrix = _matrix(element.get("transform"))
            text_parts = []
            points = []
            for span in element.iter("span"):
                for glyph in span.iter("g"):
                    unicode_text = glyph.get("unicode")
                    if unicode_text is not None:
                        text_parts.append(unicode_text)
                    try:
                        x, y = float(glyph.get("x")), float(glyph.get("y"))
                        a, b, c, d, e, f = matrix
                        points.append((a * x + c * y + e, b * x + d * y + f))
                    except (TypeError, ValueError):
                        pass
            text = "".join(text_parts)
            if text:
                events.append(_TraceText(text, conditions, tuple(points)))
            return
        for child in element:
            visit(child, conditions)

    visit(root, ())
    return events


def _coverage(points, bbox):
    if not points or not bbox or len(bbox) != 4:
        return 0.0
    x0, y0, x1, y1 = map(float, bbox)
    # Native trace glyph coordinates are baselines.  A small expansion handles
    # the font's side bearings while still rejecting nearby repeated text.
    pad = 3.0
    inside = sum(
        x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad for x, y in points
    )
    return inside / len(points)


def _match_node(node, events, item_id):
    target = _normalize(node.get("original", node.get("text", "")))
    bbox = node.get("bbox")
    if not target:
        return ()

    candidates = []
    # A single source line normally yields one event.  Joining adjacent events
    # supports font/color changes that split one line into several text calls.
    for start in range(len(events)):
        text = ""
        points = []
        paths = []
        for end in range(start, min(len(events), start + 80)):
            event = events[end]
            text += event.text
            points.extend(event.points)
            paths.append(event.conditions)
            normalized = _normalize(text)
            if normalized == target:
                path_values = set(paths)
                if len(path_values) != 1:
                    raise ValueError(
                        f"Retain source item {item_id!r} contains text under multiple "
                        "optional-content scopes; split it at the source-node boundary."
                    )
                candidates.append((_coverage(points, bbox), next(iter(path_values))))
                break
            if len(normalized) > len(target) or not target.startswith(normalized):
                break

    if not candidates:
        # A node with no exact text match in the scoped trace is ordinary
        # source text (or an unrelated overlapping trace event), not evidence
        # that the node belongs to an OCG.  Callers only pass spatially
        # intersecting scoped events here.
        return ()
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    best_coverage = candidates[0][0]
    best_paths = {path for score, path in candidates if score >= best_coverage - 0.05}
    if len(best_paths) != 1:
        raise ValueError(
            f"Retain source node {node.get('node_id')!r} for item {item_id!r} "
            "matches multiple optional-content scopes."
        )
    # Exact text is the primary match.  When repeated strings exist, require a
    # spatial match rather than silently choosing an unrelated occurrence.
    if len(candidates) > 1 and bbox and best_coverage < 0.5:
        raise ValueError(
            f"Repeated source text for item {item_id!r} could not be separated "
            "by its source-node geometry."
        )
    return next(iter(best_paths))


def source_layer_conditions(
    source_path, page_items
) -> dict[str, tuple[tuple[int, int], ...]]:
    """Map layered Retain items to ordered native condition references.

    Page indices in page_items are zero-based. When a translated item spans
    several conditions, its indivisible overlay requires all source conditions.
    """
    grouped = {int(page): items for page, items in page_items.items() if items}
    result = {}
    if not grouped:
        return result

    source_path = Path(source_path)
    with tempfile.TemporaryDirectory(prefix="pdf2zh-source-layers-") as temp_dir:
        scratch_path = Path(temp_dir) / "instrumented.pdf"
        marker_names = {}
        marker_counter = 0

        with pikepdf.open(source_path) as pdf:
            oc_properties = pdf.Root.get("/OCProperties")
            if not isinstance(oc_properties, pikepdf.Dictionary):
                return result
            catalog_groups = oc_properties.get("/OCGs")
            if not isinstance(catalog_groups, pikepdf.Array):
                return result
            marker_template = next(
                (
                    group
                    for group in catalog_groups
                    if _oc_type(group) and group.get("/Type") == pikepdf.Name.OCG
                ),
                None,
            )
            if marker_template is None:
                return result
            probe_key = _PROBE_KEY
            while any(probe_key in group for group in catalog_groups):
                probe_key += "_"

            # QPDF/MuPDF may coalesce structurally equal OCG dictionaries on
            # save.  Give every source group a private scratch identity first;
            # the original indirect references were captured before this edit.
            for group_index, group in enumerate(catalog_groups):
                if _oc_type(group) and group.get("/Type") == pikepdf.Name.OCG:
                    group[probe_key] = f"{group_index}-{_objgen(group)}"

            default_config = oc_properties.get("/D")
            if not isinstance(default_config, pikepdf.Dictionary):
                default_config = pikepdf.Dictionary(
                    {
                        "/BaseState": pikepdf.Name("/ON"),
                        "/ON": pikepdf.Array(),
                        "/OFF": pikepdf.Array(),
                    }
                )
                oc_properties["/D"] = default_config
            on_groups = list(default_config.get("/ON", pikepdf.Array()))

            def add_marker(condition):
                nonlocal marker_counter
                identity = _objgen(condition)
                if identity is None:
                    # PDF OCG and OCMD conditions are indirect objects.  A
                    # direct dictionary cannot be returned through this API.
                    return None
                marker_counter += 1
                name = f"__pdf2zh_source_scope_{marker_counter:08d}"
                # Use a complete, known-good OCG shell even when the source
                # condition itself is an OCMD.  The marker only carries its
                # unique trace name; the original BDC/Form keeps the condition.
                marker_dict = pikepdf.Dictionary(
                    {str(key): value for key, value in marker_template.items()}
                )
                marker_dict["/Name"] = name
                marker = pdf.make_indirect(marker_dict)
                catalog_groups.append(marker)
                on_groups.append(marker)
                marker_names[name] = identity
                return f"/__pdf2zh_source_scope_{marker_counter:08d}"

            def resolve_property(resources, operand):
                if isinstance(operand, pikepdf.Name):
                    properties = (
                        resources.get("/Properties")
                        if isinstance(resources, pikepdf.Dictionary)
                        else None
                    )
                    if isinstance(properties, pikepdf.Dictionary):
                        value = properties.get(str(operand))
                    else:
                        value = None
                else:
                    value = operand
                return value if _oc_type(value) else None

            visited_forms = set()

            def instrument_form(form, inherited_resources):
                identity = _objgen(form)
                if identity and identity in visited_forms:
                    return
                if identity:
                    visited_forms.add(identity)
                own_resources = form.get("/Resources")
                if not isinstance(own_resources, pikepdf.Dictionary):
                    own_resources = inherited_resources
                resources, properties = _copy_resources(own_resources)
                form["/Resources"] = resources
                instrument_stream_owner(form, resources, properties)

            def instrument_stream_owner(owner, resources, properties):
                streams, was_array = (
                    _contents(owner)
                    if not isinstance(owner, pikepdf.Stream)
                    else ([owner], False)
                )
                if not streams:
                    return
                # A BDC scope may cross adjacent page content streams, so keep
                # its marker stack across the full /Contents array.
                scope_stack = []
                updated = []
                for stream in streams:
                    instructions = pikepdf.parse_content_stream(stream)
                    output = []
                    for instruction in instructions:
                        op = str(instruction.operator)
                        operands = list(instruction.operands)
                        if op == "BMC":
                            output.append(instruction)
                            scope_stack.append(None)
                            continue
                        if op == "BDC":
                            marker_alias = None
                            if len(operands) >= 2 and str(operands[0]) == "/OC":
                                condition = resolve_property(resources, operands[1])
                                if condition is not None:
                                    marker_alias = add_marker(condition)
                                    if marker_alias:
                                        properties[marker_alias] = (
                                            pdf.Root.OCProperties.OCGs[-1]
                                        )
                                        output.append(_marker_instruction(marker_alias))
                            output.append(instruction)
                            scope_stack.append(marker_alias)
                            continue
                        if op == "EMC":
                            output.append(instruction)
                            marker_alias = scope_stack.pop() if scope_stack else None
                            if marker_alias:
                                output.append(_emc_instruction())
                            continue
                        if op == "Do" and operands:
                            xobjects = resources.get("/XObject")
                            xobject = (
                                xobjects.get(str(operands[0]))
                                if isinstance(xobjects, pikepdf.Dictionary)
                                else None
                            )
                            if (
                                isinstance(xobject, pikepdf.Stream)
                                and str(xobject.get("/Subtype", "")) == "/Form"
                            ):
                                form_condition = xobject.get("/OC")
                                marker_alias = None
                                if _oc_type(form_condition):
                                    marker_alias = add_marker(form_condition)
                                    if marker_alias:
                                        properties[marker_alias] = (
                                            pdf.Root.OCProperties.OCGs[-1]
                                        )
                                        output.append(_marker_instruction(marker_alias))
                                output.append(instruction)
                                if marker_alias:
                                    output.append(_emc_instruction())
                                instrument_form(xobject, resources)
                                continue
                        output.append(instruction)
                    updated.append(
                        pdf.make_stream(pikepdf.unparse_content_stream(output))
                    )
                if isinstance(owner, pikepdf.Stream):
                    owner.write(updated[0].read_bytes())
                else:
                    _set_contents(owner, updated, was_array)

            for page_index in sorted(grouped):
                if page_index < 0 or page_index >= len(pdf.pages):
                    continue
                page_obj = pdf.pages[page_index].obj
                inherited = _page_resource(page_obj)
                resources, properties = _copy_resources(inherited)
                page_obj["/Resources"] = resources
                instrument_stream_owner(page_obj, resources, properties)

            default_config["/ON"] = pikepdf.Array(on_groups)
            pdf.save(scratch_path, compress_streams=False)

        traces = {
            index: _trace_text_events(_trace_xml(scratch_path, index), marker_names)
            for index in grouped
        }
        for page_index, items in grouped.items():
            events = traces.get(page_index, ())
            scoped_events = [event for event in events if event.conditions]
            for item in items:
                item_id = str(item["item_id"])
                nodes = item.get("source_nodes") or (
                    {
                        "node_id": item_id,
                        "original": item.get("source_text", ""),
                        "bbox": item.get("bbox"),
                    },
                )
                node_paths = []
                for node in nodes:
                    # Most Retain items are unconditional.  Do not require an
                    # exact native text match for those: only inspect a node
                    # when scoped glyph baselines actually intersect its box.
                    nearby = [
                        event
                        for event in scoped_events
                        if _coverage(event.points, node.get("bbox")) >= 0.5
                    ]
                    if nearby:
                        node_paths.append(_match_node(node, nearby, item_id))
                # This API returns a conjunction for the indivisible rendered
                # item.  For mixed nodes keep the union of proven native
                # factors (conservative intersection visibility); the source
                # text remains independently visible in the final PDF.
                if node_paths:
                    result[item_id] = tuple(
                        dict.fromkeys(
                            condition for path in node_paths for condition in path
                        )
                    )
    return result
