"""Bind direct Form resources and keep edits local to their output page."""

from collections import Counter

import pikepdf


def bound_text_forms(source_page, mono_page, source_ops):
    """Return Forms invoked once in the source root and copied intact to Mono."""
    source_resources = source_page.get("/Resources", pikepdf.Dictionary())
    mono_resources = mono_page.get("/Resources", pikepdf.Dictionary())
    source_forms = source_resources.get("/XObject", pikepdf.Dictionary())
    mono_forms = mono_resources.get("/XObject", pikepdf.Dictionary())
    calls = Counter(
        str(op.operands[0])
        for stream in source_ops
        for op in stream
        if str(getattr(op, "operator", "")) == "Do" and len(op.operands) == 1
    )
    result = {}
    for name, count in calls.items():
        if count != 1:
            continue
        original = source_forms.get(name)
        rendered = mono_forms.get(name)
        if (
            isinstance(original, pikepdf.Stream)
            and isinstance(rendered, pikepdf.Stream)
            and original.get("/Subtype")
            == rendered.get("/Subtype")
            == pikepdf.Name.Form
            and original.get("/Resources") is not None
            and original.read_bytes() == rendered.read_bytes()
        ):
            result[name] = original
    return result


def replace_text_forms(page, replacements):
    """Replace a Form alias on this page without mutating shared resources."""
    resources = pikepdf.Dictionary(page["/Resources"])
    forms = pikepdf.Dictionary(resources["/XObject"])
    for name, stream in replacements.items():
        forms[name] = stream
    resources["/XObject"] = forms
    page["/Resources"] = resources
