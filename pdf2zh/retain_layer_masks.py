"""Keep RetainPDF's source covers on the same layers as their translations."""

from collections import defaultdict
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import pikepdf


class ConditionalCovers:
    def __init__(self, conditions, key):
        self.conditions = conditions
        self.key = key
        self.references = {}
        self.count = 0

    def install(self):
        from services.rendering.typst import overlay_book, overlay_ops, page_ops

        original = page_ops.apply_source_page_overlay
        redact = page_ops.redact_translated_text_areas

        def apply(page, translated_items, **options):
            started = perf_counter()
            ordinary = []
            layered = defaultdict(list)
            for item in translated_items:
                references = self.conditions.get(item.get("item_id"))
                if references is None:
                    ordinary.append(item)
                else:
                    layered[references].append(item)
            diagnostics = original(page, ordinary, **options)
            if not layered:
                return diagnostics

            # Isolate newly appended cover streams from native page content.
            page.wrap_contents()
            for references, items in layered.items():
                cover_items = page_ops.redaction_items_from_render_blocks(
                    items,
                    page_width=page.rect.width,
                    page_height=page.rect.height,
                )
                before = page.get_contents()
                result = redact(
                    page, cover_items, cover_only=True, strategy="visual_only"
                )
                after = page.get_contents()
                if after[: len(before)] != before:
                    raise ValueError(
                        "source mask rendering rewrote existing page content"
                    )
                masks = after[len(before) :]
                if masks:
                    tag = len(self.references)
                    self.references[tag] = references
                    for xref in masks:
                        page.parent.xref_set_key(xref, self.key, str(tag))
                    self.count += len(masks)
                diagnostics["cover_rects"] = int(
                    diagnostics.get("cover_rects", 0)
                ) + int(
                    result.get("cover_rects", 0),
                )
                diagnostics["items"] = int(diagnostics.get("items", 0)) + int(
                    result.get("items", 0)
                )
            diagnostics["elapsed_seconds"] = perf_counter() - started
            return diagnostics

        for module in (page_ops, overlay_book, overlay_ops):
            module.apply_source_page_overlay = apply

    def bind(self, path, source_path):
        if not self.count:
            return
        from pdf2zh.retain_overlay_marks import copy_visibility_conditions

        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, suffix=".pdf", delete=False) as handle:
            staged = Path(handle.name)
        seen = 0
        key = f"/{self.key}"
        cache = {}
        try:
            with pikepdf.open(path) as pdf, pikepdf.open(source_path) as source:
                for page in pdf.pages:
                    contents = page.obj.get("/Contents")
                    streams = (
                        list(contents)
                        if isinstance(contents, pikepdf.Array)
                        else [contents]
                    )
                    masks = [
                        stream
                        for stream in streams
                        if isinstance(stream, pikepdf.Stream) and key in stream
                    ]
                    if not masks:
                        continue
                    # Resources can be inherited or shared. Make the new names page-local.
                    resources = pikepdf.Dictionary(dict(page.Resources.items()))
                    original = resources.get("/Properties")
                    properties = (
                        pikepdf.Dictionary(dict(original.items()))
                        if isinstance(
                            original,
                            pikepdf.Dictionary,
                        )
                        else pikepdf.Dictionary()
                    )
                    for mask in masks:
                        tag = int(mask[key])
                        references = self.references[tag]
                        conditions = cache.get(references)
                        if conditions is None:
                            conditions = copy_visibility_conditions(
                                pdf, source, references
                            )
                            cache[references] = conditions
                        markers = []
                        for index, condition in enumerate(conditions):
                            binding = f"/Pdf2zhCover{tag}_{index}"
                            while binding in properties:
                                binding += "_"
                            properties[binding] = condition
                            markers.append(
                                b"/OC " + binding.encode("ascii") + b" BDC\n"
                            )
                        artwork = mask.read_bytes()
                        mask.write(
                            b"".join(markers)
                            + artwork
                            + b"\n"
                            + b"EMC\n" * len(markers)
                        )
                        del mask[key]
                        seen += 1
                    resources.Properties = properties
                    page.obj.Resources = resources
                if seen != self.count:
                    raise ValueError(
                        "source cover layer markers were lost during export"
                    )
                pdf.save(staged, compress_streams=False)
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)
