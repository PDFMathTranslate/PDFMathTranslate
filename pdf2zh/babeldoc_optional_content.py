"""Protect safe optional-content scopes from BabelDOC's marker stripping.

BabelDOC translates content streams after dropping marked-content operators.
For an optional-content (``/OC``) sequence isolated by ``q``/``Q``, move the
sequence body into a Form XObject and put its OCG/OCMD on the form's ``/OC``
entry. The form remains native PDF content, so downstream text extraction can
still see and translate its text while PDF viewers retain the layer switch.

Only scopes with balanced text, path, graphics-state, and marked-content
boundaries are rewritten. Ambiguous or unsafe source content is left intact.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Set, Tuple

import fitz
import pikepdf

_PATH_CONSTRUCTORS = {"m", "l", "c", "v", "y", "h", "re"}
_PATH_TERMINATORS = {"S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "n"}
_Context = Tuple[bool, bool, fitz.Matrix | None, bool]
_INITIAL_CONTEXT: _Context = (False, False, fitz.Matrix(1, 0, 0, 1, 0, 0), True)


def _operator(instruction: Any) -> str:
    return str(instruction.operator)


def _copy_dictionary(value: Any) -> pikepdf.Dictionary:
    if value is None:
        return pikepdf.Dictionary()
    try:
        return pikepdf.Dictionary({key: item for key, item in value.items()})
    except (AttributeError, TypeError, ValueError):
        return pikepdf.Dictionary()


def _optional_content_group(operands: Sequence[Any], resources: Any) -> Any:
    if len(operands) < 2 or operands[0] != pikepdf.Name("/OC"):
        return None

    properties = resources.get("/Properties") if resources is not None else None
    property_spec = operands[1]
    if isinstance(property_spec, pikepdf.Name):
        if not isinstance(properties, pikepdf.Dictionary):
            return None
        property_spec = properties.get(property_spec)

    if property_spec is None or not hasattr(property_spec, "get"):
        return None
    if property_spec.get("/Type") not in (pikepdf.Name("/OCG"), pikepdf.Name("/OCMD")):
        return None
    return property_spec


def _marked_content_pairs(
    instructions: Sequence[Any], resources: Any
) -> Tuple[Dict[int, int], Dict[int, Any]]:
    stack: List[int] = []
    ends: Dict[int, int] = {}
    optional_groups: Dict[int, Any] = {}

    for index, instruction in enumerate(instructions):
        operator = _operator(instruction)
        if operator in ("BMC", "BDC"):
            stack.append(index)
            if operator == "BDC":
                group = _optional_content_group(instruction.operands, resources)
                if group is not None:
                    optional_groups[index] = group
        elif operator == "EMC" and stack:
            start = stack.pop()
            ends[start] = index

    return ends, optional_groups


def _balanced_form_body(instructions: Sequence[Any]) -> bool:
    """Return whether the body can safely execute in its own Form stream."""
    q_depth = 0
    in_text = False
    path_open = False

    for instruction in instructions:
        operator = _operator(instruction)
        if operator == "q":
            q_depth += 1
        elif operator == "Q":
            q_depth -= 1
            if q_depth < 0:
                return False
        elif operator == "BT":
            if in_text:
                return False
            in_text = True
        elif operator == "ET":
            if not in_text:
                return False
            in_text = False
        elif operator in _PATH_CONSTRUCTORS:
            path_open = True
        elif operator in _PATH_TERMINATORS:
            path_open = False

    return q_depth == 0 and not in_text and not path_open


def _stream_contexts(instructions: Sequence[Any], initial: _Context) -> List[_Context]:
    """Record text/path/CTM state before each operator in a content stream."""
    in_text, path_open, matrix, valid = initial
    graphics_stack: List[fitz.Matrix | None] = []
    contexts: List[_Context] = []

    for instruction in instructions:
        contexts.append((in_text, path_open, matrix, valid))
        operator = _operator(instruction)
        if operator == "q":
            graphics_stack.append(matrix)
        elif operator == "Q":
            if graphics_stack:
                matrix = graphics_stack.pop()
            else:
                valid = False
        elif operator == "cm" and matrix is not None:
            try:
                matrix = (
                    fitz.Matrix(*(float(value) for value in instruction.operands))
                    * matrix
                )
            except (ValueError, TypeError, OverflowError):
                matrix = None
        elif operator == "BT":
            if in_text:
                valid = False
            in_text = True
        elif operator == "ET":
            if not in_text:
                valid = False
            in_text = False
        elif operator in _PATH_CONSTRUCTORS:
            path_open = True
        elif operator in _PATH_TERMINATORS:
            path_open = False

    return contexts


def _form_bounds(bbox, matrix):
    if matrix is None:
        return None
    inverse = fitz.Matrix(matrix)
    if inverse.invert():
        return None
    try:
        bounds = fitz.Rect(tuple(float(value) for value in bbox)) * inverse
    except (ValueError, TypeError, OverflowError):
        return None
    if not bounds.is_valid or bounds.is_empty or bounds.is_infinite:
        return None
    return tuple(bounds)


def _resource_name(resources: Any, prefix: str) -> pikepdf.Name:
    xobjects = resources.get("/XObject") if resources is not None else None
    existing = {str(key) for key in xobjects.keys()} if xobjects is not None else set()
    number = 1
    while f"/{prefix}{number}" in existing:
        number += 1
    return pikepdf.Name(f"/{prefix}{number}")


def _make_layer_form(
    pdf: pikepdf.Pdf,
    resources: Any,
    bbox: Sequence[Any],
    group: Any,
    body: Sequence[Any],
) -> pikepdf.Name:
    name = _resource_name(resources, "BabelOC")
    raw = pikepdf.unparse_content_stream(body)
    # A form only needs XObjects it invokes. Other entries would retain
    # unrelated layers and could introduce a cycle through a parent resource.
    form_resources = _copy_dictionary(resources)
    available = _copy_dictionary(resources.get("/XObject"))
    invoked = {
        str(item.operands[0])
        for item in body
        if _operator(item) == "Do" and len(item.operands) == 1
    }
    form_resources["/XObject"] = pikepdf.Dictionary(
        {key: obj for key, obj in available.items() if key in invoked},
    )
    form = pdf.make_stream(raw)
    form["/Type"] = pikepdf.Name("/XObject")
    form["/Subtype"] = pikepdf.Name("/Form")
    form["/FormType"] = 1
    form["/BBox"] = pikepdf.Array(list(bbox))
    form["/Resources"] = form_resources
    form["/OC"] = group

    available[name] = form
    resources["/XObject"] = available
    return name


def _rewrite_instructions(
    pdf: pikepdf.Pdf,
    instructions: Sequence[Any],
    resources: pikepdf.Dictionary,
    bbox: Sequence[Any],
    initial_context: _Context = _INITIAL_CONTEXT,
) -> Tuple[List[Any], int]:
    ends, optional_groups = _marked_content_pairs(instructions, resources)
    contexts = _stream_contexts(instructions, initial_context)
    candidate_cache: Dict[int, bool] = {}

    def can_protect(start: int) -> bool:
        cached = candidate_cache.get(start)
        if cached is not None:
            return cached
        end = ends.get(start)
        if end is None or start == 0 or end + 1 >= len(instructions):
            candidate_cache[start] = False
            return False
        if (
            _operator(instructions[start - 1]) != "q"
            or _operator(instructions[end + 1]) != "Q"
        ):
            candidate_cache[start] = False
            return False
        in_text, path_open, matrix, context_valid = contexts[start]
        if (
            in_text
            or path_open
            or not context_valid
            or _form_bounds(bbox, matrix) is None
        ):
            candidate_cache[start] = False
            return False
        body = instructions[start + 1 : end]
        if not _balanced_form_body(body):
            candidate_cache[start] = False
            return False

        # An outer layer form must not swallow an optional nested layer that
        # cannot itself be represented as a form-level /OC entry.
        for nested_start in optional_groups:
            nested_end = ends.get(nested_start)
            if nested_end is None or not (start < nested_start < end):
                continue
            if not can_protect(nested_start):
                candidate_cache[start] = False
                return False

        candidate_cache[start] = True
        return True

    # Prime the cache for each well-formed optional-content sequence. Recursive
    # checks ensure nested OCG/OCMD scopes are safe before an enclosing form is
    # created.
    for start in optional_groups:
        can_protect(start)

    output: List[Any] = []
    count = 0
    index = 0
    while index < len(instructions):
        if index in optional_groups and can_protect(index):
            end = ends[index]
            group = optional_groups[index]
            form_bounds = _form_bounds(bbox, contexts[index][2])
            nested_body, nested_count = _rewrite_instructions(
                pdf,
                instructions[index + 1 : end],
                resources,
                form_bounds,
            )
            name = _make_layer_form(pdf, resources, form_bounds, group, nested_body)
            output.extend(
                [
                    pikepdf.ContentStreamInstruction([name], pikepdf.Operator("Do")),
                    instructions[end + 1],
                ]
            )
            count += nested_count + 1
            index = end + 2
            continue

        if index in optional_groups and index in ends:
            # Do not rewrite a nested scope inside an unsafe outer OCG/OCMD
            # scope: that would remove one side of the layer intersection.
            end = ends[index]
            output.extend(instructions[index : end + 1])
            index = end + 1
            continue

        instruction = instructions[index]
        operator = _operator(instruction)
        if operator in ("BMC", "BDC") and index in ends:
            end = ends[index]
            body, nested_count = _rewrite_instructions(
                pdf,
                instructions[index + 1 : end],
                resources,
                bbox,
                contexts[index],
            )
            output.append(instruction)
            output.extend(body)
            output.append(instructions[end])
            count += nested_count
            index = end + 1
            continue

        output.append(instruction)
        index += 1

    return output, count


def _object_key(obj: Any) -> Tuple[Any, ...]:
    try:
        objgen = tuple(obj.objgen)
        if objgen != (0, 0):
            return ("indirect",) + objgen
    except (AttributeError, TypeError):
        pass
    return ("direct", id(obj))


def _process_native_forms(
    pdf: pikepdf.Pdf,
    resources: Any,
    visited: Set[Tuple[Any, ...]],
    depth: int = 0,
) -> int:
    if resources is None or depth >= 50:
        return 0
    xobjects = resources.get("/XObject")
    if xobjects is None:
        return 0

    count = 0
    for xobject in list(xobjects.values()):
        if (
            xobject.get("/Subtype") != pikepdf.Name("/Form")
            or xobject.get("/BBox") is None
        ):
            continue
        key = _object_key(xobject)
        if key in visited:
            continue
        visited.add(key)

        form_resources = xobject.get("/Resources")
        inherited_resources = (
            form_resources if form_resources is not None else resources
        )
        count += _process_native_forms(pdf, inherited_resources, visited, depth + 1)

        working_resources = _copy_dictionary(inherited_resources)
        try:
            instructions = pikepdf.parse_content_stream(xobject)
        except (pikepdf.PdfError, TypeError, ValueError):
            continue
        rewritten, changed = _rewrite_instructions(
            pdf,
            instructions,
            working_resources,
            xobject.get("/BBox"),
        )
        if changed:
            xobject.write(pikepdf.unparse_content_stream(rewritten))
            xobject["/Resources"] = working_resources
            count += changed

    return count


def protect_babel_layer_scopes(pdf: pikepdf.Pdf) -> int:
    """Move safe authored ``/OC`` marked-content scopes to native Form XObjects.

    The PDF is modified in memory. The return value is the number of optional
    content scopes converted. Unsafe, unbalanced, unsupported, and non-OC
    marked-content sequences are left untouched.
    """
    converted = 0
    visited: Set[Tuple[Any, ...]] = set()

    for page in pdf.pages:
        resources = _copy_dictionary(page.Resources)
        converted += _process_native_forms(pdf, resources, visited)

        try:
            instructions = pikepdf.parse_content_stream(page)
        except (pikepdf.PdfError, TypeError, ValueError):
            continue

        bbox = page.MediaBox
        rewritten, changed = _rewrite_instructions(pdf, instructions, resources, bbox)
        if changed:
            page.obj["/Contents"] = pdf.make_stream(
                pikepdf.unparse_content_stream(rewritten)
            )
            page.obj["/Resources"] = resources
            converted += changed

    return converted
