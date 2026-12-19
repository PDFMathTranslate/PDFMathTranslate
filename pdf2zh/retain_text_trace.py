"""Identify the decoded glyphs emitted by individual PDF text-show operators."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO

import fitz
import pikepdf

from pdf2zh.retain_text_forms import replace_text_forms


@dataclass(frozen=True)
class TaggedTextShow:
    text: str
    bbox: tuple[float, float, float, float]
    glyphs: tuple[tuple, ...]


def trace_root_text_shows(
    source_pdf, page_index, source_ops, source_page, glyph_key, *, form_ops=None
):
    """Trace source shows in a disposable page with one visible layer per show.

    The diagnostic colors and geometry must decode to the same glyph multiset
    as the untouched page. The disposable layers never enter the exported PDF.
    """
    if source_pdf.Root.get("/OCProperties") is not None:
        return {}

    tagged_ops = {}
    layers = pikepdf.Array()
    scratch_bytes = BytesIO()
    with pikepdf.Pdf.new() as scratch:
        scratch.pages.append(source_pdf.pages[page_index])
        page = scratch.pages[0]
        resources = pikepdf.Dictionary(page.get("/Resources", pikepdf.Dictionary()))

        def tag(scope, instructions, local_resources):
            properties = pikepdf.Dictionary(
                local_resources.get("/Properties", pikepdf.Dictionary())
            )
            tagged = []
            for index, instruction in enumerate(instructions):
                if str(getattr(instruction, "operator", "")) not in {"Tj", "TJ"}:
                    tagged.append(instruction)
                    continue
                label = f"PDF2ZHShow{len(tagged_ops)}"
                key = pikepdf.Name(f"/{label}")
                if key in properties:
                    raise ValueError("Diagnostic Form layer name already exists")
                group = scratch.make_indirect(
                    pikepdf.Dictionary(
                        Type=pikepdf.Name.OCG, Name=pikepdf.String(label)
                    )
                )
                layers.append(group)
                properties[key] = group
                tagged_ops[label] = (scope, index)
                tagged.extend(
                    (
                        pikepdf.ContentStreamInstruction(
                            [pikepdf.Name.OC, key], pikepdf.Operator("BDC")
                        ),
                        instruction,
                        pikepdf.ContentStreamInstruction([], pikepdf.Operator("EMC")),
                    )
                )
            local_resources["/Properties"] = properties
            return pikepdf.unparse_content_stream(tagged)

        streams = [
            scratch.make_stream(tag(i, instructions, resources))
            for i, instructions in enumerate(source_ops)
        ]
        page["/Resources"] = resources
        page["/Contents"] = pikepdf.Array(streams) if len(streams) > 1 else streams[0]
        if form_ops:
            replacements = {}
            for name, instructions in form_ops.items():
                form = resources["/XObject"][name]
                local = pikepdf.Dictionary(form["/Resources"])
                metadata = {
                    key: value
                    for key, value in form.items()
                    if str(key)
                    not in {"/Length", "/Filter", "/DecodeParms", "/Resources"}
                }
                replacements[name] = scratch.make_stream(
                    tag(name, instructions, local), d=pikepdf.Dictionary(metadata)
                )
                replacements[name]["/Resources"] = local
            replace_text_forms(page, replacements)
        if not tagged_ops:
            return {}
        scratch.Root["/OCProperties"] = pikepdf.Dictionary(
            OCGs=layers, D=pikepdf.Dictionary(BaseState=pikepdf.Name.ON)
        )
        scratch.save(scratch_bytes)

    with fitz.open(stream=scratch_bytes.getvalue()) as document:
        traced = document[0].get_texttrace()
    expected = Counter(
        glyph_key(trace, char)
        for trace in source_page.get_texttrace()
        for char in trace["chars"]
    )
    if (
        Counter(glyph_key(trace, char) for trace in traced for char in trace["chars"])
        != expected
    ):
        return {}

    by_operator = defaultdict(list)
    for trace in traced:
        operator = tagged_ops.get(trace.get("layer"))
        if operator is not None:
            by_operator[operator].extend((trace, char) for char in trace["chars"])

    result = {}
    for operator, glyphs in by_operator.items():
        if not glyphs:
            continue
        box = fitz.Rect()
        for _, char in glyphs:
            box |= fitz.Rect(char[3])
        if not box.is_empty:
            result[operator] = TaggedTextShow(
                "".join(chr(char[0]) for _, char in glyphs),
                tuple(box),
                tuple(glyph_key(trace, char) for trace, char in glyphs),
            )
    return result
