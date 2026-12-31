"""Carry PDF layer identity and visibility across document imports."""

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

import fitz
import pikepdf


@dataclass(frozen=True)
class LayerSource:
    original: Path
    working: Path
    key: str


def has_optional_content(document):
    return document.xref_get_key(document.pdf_catalog(), "OCProperties")[0] != "null"


def _groups(properties):
    groups = (
        properties.get("/OCGs") if isinstance(properties, pikepdf.Dictionary) else None
    )
    if not isinstance(groups, pikepdf.Array):
        return ()
    return [
        item
        for item in groups
        if isinstance(item, pikepdf.Dictionary)
        and item.is_indirect
        and item.get("/Type") == pikepdf.Name.OCG
    ]


def prepare_layer_source(path, working, *, protect_scopes=False):
    """Give each source group a private identity on the renderer's working copy."""
    path, working = Path(path), Path(working)
    if not path.is_file():
        return None
    with fitz.open(path) as source:
        if not has_optional_content(source):
            return None
    with pikepdf.open(path) as pdf:
        groups = _groups(pdf.Root.get("/OCProperties"))
        if not groups:
            return None
        key = f"/Pdf2zhLayer{uuid4().hex}"
        for index, group in enumerate(groups):
            group[key] = index
        if protect_scopes:
            from pdf2zh.babeldoc_optional_content import protect_babel_layer_scopes

            protect_babel_layer_scopes(pdf)
        pdf.save(working, compress_streams=False)
    return LayerSource(path, working, key)


def _marked_groups(pdf, key):
    return [
        obj
        for obj in pdf.objects
        if isinstance(obj, pikepdf.Dictionary)
        and obj.get("/Type") == pikepdf.Name.OCG
        and key in obj
    ]


def _distinguish_same_name_groups(properties):
    groups = _groups(properties)
    counts = Counter(str(group.get("/Name")) for group in groups)
    key = "/Pdf2zhOCGIdentity"
    while any(key in group for group in groups):
        key += "_"
    for index, group in enumerate(groups):
        if counts[str(group.get("/Name"))] > 1:
            # MuPDF can compare equal group dictionaries as the same layer.
            # Keep the visible name and make each dictionary distinct.
            group[key] = index


def _replace_references(container, replacements):
    """Change child references in a direct tree without following indirect objects."""
    if isinstance(container, (pikepdf.Dictionary, pikepdf.Stream)):
        items = list(container.items())
    elif isinstance(container, pikepdf.Array):
        items = enumerate(container)
    else:
        return
    for key, child in items:
        if isinstance(child, pikepdf.Object) and child.is_indirect:
            replacement = replacements.get(child.objgen)
            if replacement is not None:
                container[key] = replacement
        else:
            _replace_references(child, replacements)


def restore_mono_layers(path, plan, *, keep_markers=False):
    """Bind the source configuration to the layer objects used by rendered content."""
    if plan is None:
        return False
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".pdf", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        with pikepdf.open(path) as output, pikepdf.open(plan.working) as source:
            properties = source.Root.OCProperties
            copied = output.copy_foreign(source.make_indirect(properties))
            canonical = {}
            replacements = {}
            # Objects already used on target pages take precedence over copies
            # imported by the configuration dictionary.
            for group in _marked_groups(output, plan.key):
                identity = group[plan.key]
                existing = canonical.setdefault(identity, group)
                if existing.objgen != group.objgen:
                    replacements[group.objgen] = existing
            if replacements:
                for obj in output.objects:
                    _replace_references(obj, replacements)
            output.Root.OCProperties = copied
            if not keep_markers:
                for group in _marked_groups(output, plan.key):
                    del group[plan.key]
                _distinguish_same_name_groups(copied)
            output.save(staged, compress_streams=False)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return True


def bind_flattened_annotation_layers(pdf):
    """Keep annotation layer membership when QPDF paints an appearance as a form."""
    for page in pdf.pages:
        annots = page.obj.get("/Annots")
        if not isinstance(annots, pikepdf.Array):
            continue
        for annotation in annots:
            if not isinstance(annotation, pikepdf.Dictionary):
                continue
            layer = annotation.get("/OC")
            ap = annotation.get("/AP")
            if not isinstance(layer, pikepdf.Dictionary) or not isinstance(
                ap, pikepdf.Dictionary
            ):
                continue
            normal = ap.get("/N")
            state = annotation.get("/AS")
            stream = (
                normal.get(str(state))
                if isinstance(normal, pikepdf.Dictionary)
                else normal
            )
            if not isinstance(stream, pikepdf.Stream):
                continue
            try:
                artwork = stream.read_bytes()
            except pikepdf.PdfError:
                continue
            appearance = pdf.make_stream(b"")
            for key, value in stream.items():
                if key not in {"/Length", "/Filter", "/DecodeParms"}:
                    appearance[key] = value
            raw_resources = stream.get("/Resources")
            resources = pikepdf.Dictionary(
                (
                    dict(raw_resources.items())
                    if isinstance(raw_resources, pikepdf.Dictionary)
                    else {}
                ),
            )
            raw_properties = resources.get("/Properties")
            properties = pikepdf.Dictionary(
                (
                    dict(raw_properties.items())
                    if isinstance(raw_properties, pikepdf.Dictionary)
                    else {}
                ),
            )
            binding = "/Pdf2zhAnnotationLayer"
            while binding in properties:
                binding += "_"
            properties[binding] = layer
            resources.Properties = properties
            appearance.Resources = resources
            appearance.write(
                b"/OC " + binding.encode("ascii") + b" BDC\n" + artwork + b"\nEMC"
            )
            new_ap = pikepdf.Dictionary(dict(ap.items()))
            if isinstance(normal, pikepdf.Dictionary):
                new_normal = pikepdf.Dictionary(dict(normal.items()))
                new_normal[str(state)] = appearance
                new_ap.N = new_normal
            else:
                new_ap.N = appearance
            annotation.AP = new_ap


def _catalog(document):
    pdf = fitz.mupdf.pdf_document_from_fz_document(document)
    return fitz.mupdf.pdf_load_object(pdf, document.pdf_catalog())


def _graft_properties(source, target):
    if not has_optional_content(source):
        return None
    mapping = target.Graftmaps.get(source._graft_id)
    if mapping is None:
        return None
    properties = _catalog(source).pdf_dict_gets("OCProperties")
    return fitz.mupdf.pdf_graft_mapped_object(mapping.this, properties)


def copy_optional_content(source, target):
    """Reuse the page import's exact OCG references in its new catalog."""
    properties = _graft_properties(source, target)
    if properties is not None:
        _catalog(target).pdf_dict_puts("OCProperties", properties)


def merge_panel_layers(dual, *panels):
    """Register each panel's groups and combine their visibility configurations."""
    properties = [
        props
        for panel in panels
        if (props := _graft_properties(panel, dual)) is not None
    ]
    if not properties:
        return dual
    catalog = _catalog(dual)
    from pdf2zh.pdf_optional_merge import merge_optional_content

    pdf = fitz.mupdf.pdf_document_from_fz_document(dual)
    configs = fitz.mupdf.pdf_new_array(pdf, len(properties))
    for item in properties:
        configs.pdf_array_push(item)
    # This entry only exists in the intermediate serialization so pikepdf can
    # read the already-remapped groups without copying them a second time.
    key = "Pdf2zhPanelOCProperties"
    catalog.pdf_dict_puts(key, configs)
    try:
        with TemporaryDirectory(prefix="pdf2zh-layers-") as work:
            staged = Path(work) / "panels.pdf"
            final = Path(work) / "panels-with-layers.pdf"
            dual.save(staged, garbage=0, clean=False)
            with pikepdf.open(staged) as output:
                configs = output.Root[f"/{key}"]
                merged = merge_optional_content(configs)
                del output.Root[f"/{key}"]
                if merged is not None:
                    _distinguish_same_name_groups(merged)
                    output.Root.OCProperties = merged
                output.save(final, compress_streams=False)
            return fitz.open(stream=final.read_bytes(), filetype="pdf")
    finally:
        catalog.pdf_dict_dels(key)


def merge_imported_layers(destination, source):
    """Combine catalogs after QPDF imported the source page tree."""
    other = source.Root.get("/OCProperties")
    if not _groups(other):
        return
    from pdf2zh.pdf_optional_merge import merge_optional_content

    incoming = destination.copy_foreign(source.make_indirect(other))
    merged = merge_optional_content([destination.Root.get("/OCProperties"), incoming])
    if merged is not None:
        _distinguish_same_name_groups(merged)
        destination.Root.OCProperties = merged
