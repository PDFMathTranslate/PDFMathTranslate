"""Bind RetainPDF's Typst artwork to the source optional-content conditions."""

from collections import defaultdict
import re

import pikepdf

from pdf2zh.pdf_optional_content import _distinguish_same_name_groups
from pdf2zh.pdf_optional_merge import merge_optional_content

_TAG = "pdf2zh-layer:"
_PLACE = re.compile(
    r"(\n[ \t]*place\(top \+ left, [^\n]+, )([\w-]+)(\)[ \t]*\n\}\s*)\Z"
)


def tag_typst_block(source_string, item_id):
    """Tag the pinned emitter's final placed body without changing alignment."""
    match = _PLACE.search(source_string)
    if match is None or not re.fullmatch(r"[A-Za-z0-9_.:-]+", item_id):
        raise ValueError("cannot mark the Typst block with its source item ID")
    body = match[2]
    figure = (
        "context { show figure: set align(left); "
        f'figure({body}, kind: "pdf2zh-layer", supplement: none, numbering: none, '
        f'alt: "{_TAG}{item_id}", caption: none) }}'
    )
    return f"{source_string[:match.start(2)]}{figure}{source_string[match.end(2):]}"


def _group_ids(properties):
    groups = (
        properties.get("/OCGs") if isinstance(properties, pikepdf.Dictionary) else None
    )
    return (
        {group.objgen for group in groups if group.is_indirect}
        if isinstance(groups, pikepdf.Array)
        else set()
    )


def _register_groups(target, source):
    properties = source.Root.get("/OCProperties")
    if not _group_ids(properties):
        raise ValueError("the source PDF has no registered optional-content groups")
    incoming = target.copy_foreign(source.make_indirect(properties))
    existing = target.Root.get("/OCProperties")
    original_ids = _group_ids(existing)
    if _group_ids(incoming) <= original_ids:
        return
    if not original_ids:
        target.Root.OCProperties = incoming
    else:
        merged = merge_optional_content([existing, incoming])
        _distinguish_same_name_groups(merged)
        target.Root.OCProperties = merged


def copy_visibility_conditions(target_pdf, source_pdf, references):
    """Copy the authored OCG and OCMD scopes in their enclosing order."""
    _register_groups(target_pdf, source_pdf)
    objects = [
        source_pdf.get_object(reference) for reference in dict.fromkeys(references)
    ]
    if not objects or any(
        not isinstance(obj, pikepdf.Dictionary)
        or not obj.is_indirect
        or obj.get("/Type") not in (pikepdf.Name.OCG, pikepdf.Name.OCMD)
        for obj in objects
    ):
        raise ValueError(
            "source visibility condition does not reference native PDF layers"
        )
    return tuple(target_pdf.copy_foreign(obj) for obj in objects)


def _marked_items(root):
    figures = {}
    scopes = defaultdict(dict)
    visited = set()

    def record(item_id, page, mcid):
        if page is None or not page.is_indirect or type(mcid) is not int:
            raise ValueError(
                f"translation item {item_id} has an invalid PDF content reference"
            )
        previous = scopes[page.objgen].setdefault(mcid, item_id)
        if previous != item_id:
            raise ValueError("translation items share a tagged drawing")

    def visit(value, page=None, item_id=None):
        if isinstance(value, pikepdf.Array):
            for child in value:
                visit(child, page, item_id)
            return
        if type(value) is int and item_id is not None:
            record(item_id, page, value)
            return
        if not isinstance(value, pikepdf.Dictionary):
            return
        if value.is_indirect:
            if value.objgen in visited:
                return
            visited.add(value.objgen)
        page = value.get("/Pg", page)
        alt = str(value.get("/Alt", ""))
        if value.get("/S") == pikepdf.Name.Figure and alt.startswith(_TAG):
            item_id = alt[len(_TAG) :]
            if not item_id or item_id in figures:
                raise ValueError("duplicate or empty translation item marker")
            figures[item_id] = value
        if "/MCID" in value and item_id is not None:
            if "/Stm" in value:
                raise ValueError(
                    "cannot bind a translation marker inside a Form content stream"
                )
            record(item_id, page, value["/MCID"])
        else:
            visit(value.get("/K"), page, item_id)

    if isinstance(root, pikepdf.Dictionary):
        visit(root.get("/K"))
    return figures, scopes


def _scope_content(pdf, page, scopes, conditions):
    resources = pikepdf.Dictionary(dict(page.Resources.items()))
    old_properties = resources.get("/Properties")
    properties = pikepdf.Dictionary(
        (
            dict(old_properties.items())
            if isinstance(old_properties, pikepdf.Dictionary)
            else {}
        ),
    )
    bindings = {}
    for item_id in dict.fromkeys(scopes.values()):
        names = []
        for condition in conditions[item_id]:
            number = len(properties)
            name = f"/Pdf2zhRetainLayer{number}"
            while name in properties:
                number += 1
                name = f"/Pdf2zhRetainLayer{number}"
            properties[name] = condition
            names.append(pikepdf.Name(name))
        bindings[item_id] = names

    result, stack, found = [], [], set()
    for instruction in pikepdf.parse_content_stream(page):
        operator = str(instruction.operator)
        if operator in {"BDC", "BMC"}:
            item_id = None
            if operator == "BDC":
                descriptor = instruction.operands[1]
                if isinstance(descriptor, pikepdf.Name):
                    descriptor = properties.get(str(descriptor))
                if isinstance(descriptor, pikepdf.Dictionary):
                    mcid = descriptor.get("/MCID")
                    if type(mcid) is int and mcid in scopes:
                        if mcid in found:
                            raise ValueError(
                                "translation overlay repeats a marked-content ID"
                            )
                        found.add(mcid)
                        item_id = scopes[mcid]
            enclosing = item_id is not None and item_id not in stack
            stack.append(item_id if enclosing else None)
            if enclosing:
                result.extend(
                    pikepdf.ContentStreamInstruction(
                        [pikepdf.Name.OC, name],
                        pikepdf.Operator("BDC"),
                    )
                    for name in bindings[item_id]
                )
        result.append(instruction)
        if operator == "EMC":
            if not stack:
                raise ValueError("translation overlay has unbalanced marked content")
            item_id = stack.pop()
            if item_id is not None:
                result.extend(
                    pikepdf.ContentStreamInstruction([], pikepdf.Operator("EMC"))
                    for _ in bindings[item_id]
                )

    if stack or found != scopes.keys():
        raise ValueError("translation overlay lost a tagged drawing")
    resources.Properties = properties
    page.obj.Resources = resources
    page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(result))


def bind_translation_scopes(path, source_path, conditions, output_path):
    """Wrap each compiled item's drawings in that item's source PDF layer."""
    with pikepdf.open(path) as overlay, pikepdf.open(source_path) as source:
        figures, scopes = _marked_items(overlay.Root.get("/StructTreeRoot"))
        anchored = {
            item_id
            for page_scopes in scopes.values()
            for item_id in page_scopes.values()
        }
        if anchored != figures.keys() or anchored != conditions.keys():
            raise ValueError(
                "compiled overlay does not contain exactly the expected layer markers"
            )
        bound = {
            item_id: copy_visibility_conditions(overlay, source, references)
            for item_id, references in conditions.items()
        }
        pages = {page.obj.objgen: page for page in overlay.pages}
        for reference, page_scopes in scopes.items():
            if reference not in pages:
                raise ValueError(
                    "translation layer is anchored to a missing overlay page"
                )
            _scope_content(overlay, pages[reference], page_scopes, bound)
        for figure in figures.values():
            del figure["/Alt"]
        overlay.save(output_path, compress_streams=False)
    return anchored
