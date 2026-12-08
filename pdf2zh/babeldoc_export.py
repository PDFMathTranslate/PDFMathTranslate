"""Preserve PDF appearance and link placement in BabelDOC exports."""

from contextlib import ExitStack
from contextvars import ContextVar
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import fitz
from pikepdf import PdfError

from pdf2zh.babeldoc_citation_links import restore_inline_citation_links
from pdf2zh.babeldoc_footnotes import restore_footnote_separators
from pdf2zh.babeldoc_regions import restore_native_regions
from pdf2zh.babeldoc_resources import restore_moved_graphics_resources
from pdf2zh.pdf_geometry import display_panel_with_forms
from pdf2zh.pdf_optional_content import (
    has_optional_content,
    merge_panel_layers,
    restore_mono_layers,
)
from pdf2zh.pdf_outline import copy_source_outline
from pdf2zh.pdf_page_boundaries import copy_side_by_side_page_boundaries
from pdf2zh.pdf_panel_annotations import restore_side_by_side_notes
from pdf2zh.pdf_panel_forms import restore_side_by_side_forms
from pdf2zh.retain_geometry import restore_rotation_work_output

_LOG = logging.getLogger(__name__)


def source_preserving_pdf_creator(original, *, rotation=None, layers=None):
    """Keep the upstream writer, with a source-preserving final save."""
    from pdf2zh.pdf_navigation import (
        copy_side_by_side_links,
        copy_source_page_labels,
        interleave_native_pages,
        restore_alternating_goto_positions,
    )

    active_write = ContextVar("babeldoc_export_write", default=None)

    def with_source_graphics(pdf, state, config):
        pages = sorted(
            {
                page.page_number
                for page in state.pages
                if pdf[page.page_number].get_xobjects()
            }
        )
        if not pages:
            return pdf
        directory = state.resources.enter_context(
            TemporaryDirectory(prefix="babeldoc-graphics-")
        )
        path = Path(directory) / "translated.pdf"
        pdf.save(path, garbage=0, clean=False)
        try:
            changed = restore_moved_graphics_resources(config.input_file, path, pages)
        except (PdfError, RuntimeError, ValueError) as error:
            _LOG.debug("Keeping BabelDOC's graphics resource scopes: %s", error)
            return pdf
        return state.resources.enter_context(fitz.open(path)) if changed else pdf

    def native_view(pdf, config):
        state = active_write.get()
        if state is None:
            return pdf
        if not state.checked:
            state.checked = True
            if state.pages and not getattr(config, "debug", False):
                candidate = with_source_graphics(pdf, state, config)
                state.restored = restore_native_regions(
                    config.input_file, candidate, state.pages
                )
                if state.restored is not None:
                    state.resources.enter_context(state.restored)
                elif candidate is not pdf:
                    state.restored = candidate
                base = state.restored if state.restored is not None else pdf
                separated = restore_footnote_separators(
                    config.input_file, base, state.pages
                )
                if separated is not None:
                    state.restored = state.resources.enter_context(separated)
                translated = state.restored if state.restored is not None else pdf
                try:
                    with fitz.open(config.input_file) as source_pdf:
                        restore_inline_citation_links(
                            source_pdf,
                            translated,
                            (page.page_number for page in state.pages),
                        )
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    fitz.mupdf.FzErrorBase,
                ) as error:
                    _LOG.debug("Keeping the original citation link geometry: %s", error)
            if rotation or layers:
                directory = state.resources.enter_context(
                    TemporaryDirectory(prefix="babeldoc-native-")
                )
                path = Path(directory) / "translated.pdf"
                candidate = state.restored if state.restored is not None else pdf
                candidate.save(path, garbage=0, deflate=False, clean=False)
                if rotation:
                    restore_rotation_work_output(
                        rotation.source,
                        path,
                        display_pages=rotation.pages,
                        work_source=rotation.input_file,
                        translated_pages=(page.page_number for page in state.pages),
                    )
                restore_mono_layers(path, layers)
                state.restored = state.resources.enter_context(fitz.open(path))
                if rotation:
                    with fitz.open(rotation.source) as source:
                        copy_source_page_labels(source, state.restored)
                        copy_source_outline(source, state.restored)
        return state.restored if state.restored is not None else pdf

    class SourcePreservingPDFCreator(original):
        def write(self, translation_config, *args, **kwargs):
            with ExitStack() as resources:
                state = SimpleNamespace(
                    pages=self.docs.page,
                    checked=False,
                    restored=None,
                    resources=resources,
                )
                token = active_write.set(state)
                try:
                    return super().write(translation_config, *args, **kwargs)
                finally:
                    active_write.reset(token)

        @staticmethod
        def save_pdf_with_timeout(
            pdf, output_path, translation_config, *args, **kwargs
        ):
            # PyMuPDF clean=True rewrites page content streams. Even pages
            # passed through unchanged can render different pixels afterwards.
            if kwargs.get("tag") in {"mono", "dual"}:
                kwargs["clean"] = False
            if kwargs.get("tag") == "mono":
                pdf = native_view(pdf, translation_config)
            if kwargs.get("garbage", 0) > 2 and has_optional_content(pdf):
                kwargs["garbage"] = 2
            return original.save_pdf_with_timeout(
                pdf, output_path, translation_config, *args, **kwargs
            )

        def create_side_by_side_dual_pdf(
            self, original_pdf, translated_pdf, dual_out_path, translation_config
        ):
            translated_pdf = native_view(translated_pdf, translation_config)
            # show_pdf_page does not reproduce the displayed orientation of
            # a source with /Rotate set. Normalize only the compositor views.
            with ExitStack() as resources:
                if rotation or layers:
                    original_path = rotation.source if rotation else layers.original
                    original_pdf = resources.enter_context(fitz.open(original_path))
                matching_panels = len(original_pdf) == len(translated_pdf)
                original_panel, original_notes, original_forms = (
                    display_panel_with_forms(
                        original_pdf,
                        resources,
                        native_notes=matching_panels,
                        native_forms=matching_panels,
                    )
                )
                translated_panel, translated_notes, translated_forms = (
                    display_panel_with_forms(
                        translated_pdf,
                        resources,
                        native_notes=matching_panels,
                        native_forms=matching_panels,
                    )
                )
                dual = super().create_side_by_side_dual_pdf(
                    original_panel,
                    translated_panel,
                    dual_out_path,
                    translation_config,
                )
                # show_pdf_page does not copy interactive link annotations.
                if len(original_pdf) == len(translated_pdf) == len(dual):
                    copy_side_by_side_page_boundaries(
                        original_pdf,
                        translated_pdf,
                        dual,
                        translated_first=translation_config.dual_translate_first,
                        center_vertically=True,
                    )
                    copy_side_by_side_links(
                        original_pdf,
                        translated_pdf,
                        dual,
                        translated_first=translation_config.dual_translate_first,
                        center_vertically=True,
                    )
                    copy_source_page_labels(original_pdf, dual)
                    copy_source_outline(
                        original_pdf,
                        dual,
                        layout="side_by_side",
                        translated_first=translation_config.dual_translate_first,
                        center_vertically=True,
                    )
                    layered = merge_panel_layers(dual, original_panel, translated_panel)
                    if layered is not dual:
                        dual.close()
                        dual = layered
                    restored = restore_side_by_side_notes(
                        original_pdf,
                        translated_pdf,
                        dual,
                        (original_notes, translated_notes),
                        translated_first=translation_config.dual_translate_first,
                        center_vertically=True,
                    )
                    if restored is not dual:
                        dual.close()
                        dual = restored
                    restored = restore_side_by_side_forms(
                        original_pdf,
                        translated_pdf,
                        dual,
                        (original_forms, translated_forms),
                        translated_first=translation_config.dual_translate_first,
                        center_vertically=True,
                    )
                    if restored is not dual:
                        dual.close()
                        dual = restored
            return dual

        def create_alternating_pages_dual_pdf(
            self, original_pdf_path, translated_pdf, translation_config
        ):
            translated_pdf = native_view(translated_pdf, translation_config)
            if rotation or layers:
                original_pdf_path = str(
                    rotation.source if rotation else layers.original
                )
            with fitz.open(original_pdf_path) as source:
                native_pairs = interleave_native_pages(
                    source,
                    translated_pdf,
                    translated_first=translation_config.dual_translate_first,
                )
                dual = (
                    native_pairs
                    if native_pairs is not None
                    else super().create_alternating_pages_dual_pdf(
                        original_pdf_path, translated_pdf, translation_config
                    )
                )
                if len(source) == len(translated_pdf) and len(dual) == 2 * len(source):
                    if native_pairs is None:
                        restore_alternating_goto_positions(
                            source,
                            translated_pdf,
                            dual,
                            translated_first=translation_config.dual_translate_first,
                        )
                    copy_source_page_labels(source, dual, alternating=True)
                    if rotation or native_pairs is not None:
                        copy_source_outline(
                            source,
                            dual,
                            layout="alternating",
                            translated_first=translation_config.dual_translate_first,
                        )
            return dual

    return SourcePreservingPDFCreator
