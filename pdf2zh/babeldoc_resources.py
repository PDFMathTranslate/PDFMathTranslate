"""Bind source graphics resources when BabelDOC moves drawing commands to a page."""

from collections import defaultdict

import pikepdf

_OPERATOR_RESOURCES = {"gs": "/ExtGState", "cs": "/ColorSpace", "CS": "/ColorSpace"}
_BUILT_IN_COLOR_SPACES = {"/DeviceGray", "/DeviceRGB", "/DeviceCMYK", "/Pattern"}


def _resource_scopes(page):
    """Collect the resource dictionaries reachable through named Form XObjects."""
    root = page.obj.get("/Resources")
    if root is None:
        return {}
    scopes = {}
    pending = [((), root, frozenset())]
    while pending:
        path, resources, ancestors = pending.pop()
        scopes[path] = resources
        for name, form in resources.get("/XObject", {}).items():
            if not isinstance(form, pikepdf.Stream) or form.get("/Subtype") != "/Form":
                continue
            child = form.get("/Resources")
            if child is not None and form.objgen not in ancestors:
                pending.append(((*path, name), child, ancestors | {form.objgen}))
    return scopes


def _unique_definition(scopes, kind, name):
    definitions = [
        (path, group[name])
        for path, resources in scopes.items()
        if path and name in (group := resources.get(kind, {}))
    ]
    if len(definitions) == 1:
        return definitions[0]
    if definitions and all(value == definitions[0][1] for _, value in definitions[1:]):
        return definitions[0]
    return None


def _add_moved_resources(source_page, target_page):
    target_scopes = _resource_scopes(target_page)
    if len(target_scopes) < 2:
        return False
    target_root = target_scopes[()]
    missing = set()
    for instruction in pikepdf.parse_content_stream(target_page, "gs cs CS"):
        kind = _OPERATOR_RESOURCES.get(str(instruction.operator))
        if kind is None or not instruction.operands:
            continue
        name = str(instruction.operands[0])
        if name not in target_root.get(kind, {}) and (
            kind != "/ColorSpace" or name not in _BUILT_IN_COLOR_SPACES
        ):
            missing.add((kind, name))
    if not missing:
        return False

    source_scopes = _resource_scopes(source_page)
    additions = defaultdict(dict)
    for kind, name in sorted(missing):
        if name in source_scopes.get((), {}).get(kind, {}):
            continue
        source = _unique_definition(source_scopes, kind, name)
        target = _unique_definition(target_scopes, kind, name)
        if source is None or target is None:
            continue
        source_path, source_value = source
        _, target_value = target
        # Resolve the same named Form in both documents. A reused name in a
        # different branch is not evidence of the original graphics state.
        same_path = target_scopes.get(source_path, {}).get(kind, {})
        if (
            name in same_path
            and same_path[name] == target_value
            and source_value == target_value
        ):
            additions[kind][name] = target_value
    if not additions:
        return False

    # Resource dictionaries may be shared by several pages.
    resources = pikepdf.Dictionary(dict(target_root))
    for kind, entries in additions.items():
        resources[kind] = pikepdf.Dictionary(dict(target_root.get(kind, {})) | entries)
    target_page.obj.Resources = resources
    return True


def restore_moved_graphics_resources(source_path, target_path, pages):
    """Bind only missing, unambiguous resources for the selected rendered pages."""
    with (
        pikepdf.open(source_path) as source,
        pikepdf.open(target_path, allow_overwriting_input=True) as target,
    ):
        if len(source.pages) != len(target.pages):
            return False
        changed = False
        for index in pages:
            changed |= _add_moved_resources(source.pages[index], target.pages[index])
        if changed:
            target.save(target_path, compress_streams=False)
        return changed
