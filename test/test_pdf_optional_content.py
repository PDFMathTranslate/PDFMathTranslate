"""Keep authored optional-content identity and visibility across PDF renderers."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import fitz
import pikepdf

from pdf2zh.pdf_geometry import display_panel
from pdf2zh.pdf_navigation import interleave_native_pages
from pdf2zh.pdf_optional_content import (
    merge_panel_layers,
    prepare_layer_source,
    restore_mono_layers,
)
from pdf2zh.pdf_optional_merge import merge_optional_content

_BLUE = (0, 0, 255)
_RED = (255, 0, 0)


def _layered_pdf(path, *, red=False, rotation=0):
    with fitz.open() as pdf:
        page = pdf.new_page(width=160, height=120)
        first = pdf.add_ocg("Publication marks", on=not red)
        second = pdf.add_ocg("Publication marks", on=red)
        page.draw_rect((45, 35, 115, 85), color=None, fill=(0, 0, 1), oc=first)
        page.draw_rect((45, 35, 115, 85), color=None, fill=(1, 0, 0), oc=second)
        page.set_rotation(rotation)
        pdf.save(path)


class OptionalContentTests(unittest.TestCase):
    def test_babel_working_forms_retain_visibility_and_graphics_state(self):
        with TemporaryDirectory() as work:
            source = Path(work) / "layers.pdf"
            _layered_pdf(source)
            plan = prepare_layer_source(
                source, Path(work) / "babel.pdf", protect_scopes=True
            )
            with pikepdf.open(plan.working) as working:
                page = working.pages[0]
                operators = [
                    str(item.operator) for item in pikepdf.parse_content_stream(page)
                ]
                self.assertEqual(operators.count("q"), operators.count("Q"))
                forms = list(page.Resources.XObject.values())
                self.assertEqual(len(forms), 2)
                self.assertEqual(
                    {form.OC.objgen for form in forms},
                    {group.objgen for group in working.Root.OCProperties.OCGs},
                )
                for form in forms:
                    nested = form.Resources.get("/XObject", {})
                    self.assertNotIn(
                        form.objgen, {item.objgen for item in nested.values()}
                    )
            with fitz.open(source) as original, fitz.open(plan.working) as working:
                self.assertEqual(
                    original[0].get_pixmap().digest, working[0].get_pixmap().digest
                )

    def test_babel_form_bounds_follow_the_active_transform(self):
        with TemporaryDirectory() as work:
            source = Path(work) / "transformed.pdf"
            with pikepdf.Pdf.new() as doc:
                page = doc.add_blank_page(page_size=(160, 120))
                group = doc.make_indirect(
                    pikepdf.Dictionary(Type=pikepdf.Name.OCG, Name="Artwork")
                )
                doc.Root.OCProperties = pikepdf.Dictionary(
                    OCGs=pikepdf.Array([group]),
                    D=pikepdf.Dictionary(),
                )
                page.Resources = pikepdf.Dictionary(
                    Properties=pikepdf.Dictionary(Layer=group)
                )
                page.Contents = doc.make_stream(
                    b"q 2 0 0 2 -1000 0 cm q /OC /Layer BDC 530 20 20 20 re 0 0 1 rg f EMC Q Q",
                )
                doc.save(source)
            plan = prepare_layer_source(
                source, Path(work) / "babel.pdf", protect_scopes=True
            )
            with pikepdf.open(plan.working) as staged:
                (form,) = staged.pages[0].Resources.XObject.values()
                self.assertEqual(tuple(form.BBox), (500, 0, 580, 60))
            with fitz.open(source) as original, fitz.open(plan.working) as staged:
                self.assertEqual(staged[0].get_pixmap().pixel(80, 60), _BLUE)
                self.assertEqual(
                    original[0].get_pixmap().digest, staged[0].get_pixmap().digest
                )

    def test_flattened_note_keeps_layer_visibility(self):
        with TemporaryDirectory() as work, ExitStack() as resources:
            path = Path(work) / "annotation.pdf"
            with fitz.open() as author:
                page = author.new_page(width=160, height=120)
                page.insert_text((11, 110), "Original page")
                layer = author.add_ocg("Hidden comments", on=False)
                note = page.add_text_annot((70, 50), "Hidden comment")
                author.xref_set_key(note.xref, "OC", f"{layer} 0 R")
                author.save(path)
            source = resources.enter_context(fitz.open(path))
            panel, notes = display_panel(source, resources)
            self.assertIsNone(notes)
            dual = resources.enter_context(fitz.open())
            page = dual.new_page(width=160, height=120)
            page.show_pdf_page(page.rect, panel, 0)
            output = resources.enter_context(merge_panel_layers(dual, panel))
            self.assertEqual(
                output[0].get_pixmap().digest, source[0].get_pixmap().digest
            )
            groups = list(output.get_ocgs())
            self.assertEqual(len(groups), 1)
            output.set_layer(-1, on=groups, off=[])
            with fitz.open(stream=output.tobytes(), filetype="pdf") as visible:
                self.assertNotEqual(
                    visible[0].get_pixmap().digest, source[0].get_pixmap().digest
                )

    def test_combined_config_preserves_mixed_base_states_and_binds_alternates(self):
        with pikepdf.Pdf.new() as document:
            first, second, third, fourth = [
                document.make_indirect(
                    pikepdf.Dictionary(
                        Type=pikepdf.Name.OCG,
                        Name="Publication marks",
                    )
                )
                for _ in range(4)
            ]
            original = pikepdf.Dictionary(
                OCGs=pikepdf.Array([first, second]),
                D=pikepdf.Dictionary(
                    BaseState=pikepdf.Name.ON,
                    OFF=pikepdf.Array([second]),
                    Order=pikepdf.Array([first, second]),
                ),
                Configs=pikepdf.Array(
                    [
                        pikepdf.Dictionary(
                            Name="Alternative",
                            BaseState=pikepdf.Name.OFF,
                            ON=pikepdf.Array([second]),
                        )
                    ]
                ),
            )
            translation = pikepdf.Dictionary(
                OCGs=pikepdf.Array([third, fourth]),
                D=pikepdf.Dictionary(
                    BaseState=pikepdf.Name.OFF,
                    ON=pikepdf.Array([fourth]),
                    Order=pikepdf.Array([third, fourth]),
                ),
            )
            merged = merge_optional_content([original, translation])
            self.assertEqual(merged.D.BaseState, pikepdf.Name.ON)
            self.assertEqual(
                {group.objgen for group in merged.D.OFF}, {second.objgen, third.objgen}
            )
            self.assertEqual(
                [str(order[0]) for order in merged.D.Order], ["Original", "Translation"]
            )
            (alternate,) = merged.Configs
            self.assertEqual(alternate.BaseState, pikepdf.Name.Unchanged)
            self.assertEqual([group.objgen for group in alternate.ON], [second.objgen])
            self.assertEqual([group.objgen for group in alternate.OFF], [first.objgen])

    def test_renderer_gc_cannot_collapse_same_name_layers(self):
        with TemporaryDirectory() as work:
            source = Path(work) / "source.pdf"
            rendered = Path(work) / "rendered.pdf"
            _layered_pdf(source)
            plan = prepare_layer_source(source, Path(work) / "marked.pdf")
            with fitz.open(plan.working) as marked, fitz.open() as output:
                output.insert_pdf(marked)
                output.save(rendered, garbage=4)
            self.assertTrue(restore_mono_layers(rendered, plan))
            with pikepdf.open(rendered) as output:
                config = output.Root.OCProperties
                references = {
                    obj.objgen for obj in output.pages[0].Resources.Properties.values()
                }
                self.assertEqual(len(references), 2)
                self.assertEqual(references, {obj.objgen for obj in config.OCGs})
                self.assertTrue(all(plan.key not in obj for obj in config.OCGs))
            with fitz.open(rendered) as output:
                self.assertEqual(output[0].get_pixmap().pixel(80, 60), _BLUE)

    def test_side_by_side_keeps_independent_visibility_on_rotated_panels(self):
        with TemporaryDirectory() as work, ExitStack() as resources:
            original = Path(work) / "original.pdf"
            translation = Path(work) / "translation.pdf"
            _layered_pdf(original, rotation=90)
            _layered_pdf(translation, red=True, rotation=90)
            source = resources.enter_context(fitz.open(original))
            mono = resources.enter_context(fitz.open(translation))
            dual = resources.enter_context(fitz.open())
            left, _ = display_panel(source, resources)
            right, _ = display_panel(mono, resources)
            page = dual.new_page(width=240, height=160)
            page.show_pdf_page(fitz.Rect(0, 0, 120, 160), left, 0)
            page.show_pdf_page(fitz.Rect(120, 0, 240, 160), right, 0)
            output = merge_panel_layers(dual, left, right)
            if output is not dual:
                resources.enter_context(output)
            with fitz.open(
                stream=output.tobytes(garbage=2), filetype="pdf"
            ) as reopened:
                pixels = reopened[0].get_pixmap()
                self.assertEqual(pixels.pixel(60, 80), _BLUE)
                self.assertEqual(pixels.pixel(180, 80), _RED)
                self.assertEqual(len(reopened.get_ocgs()), 4)

    @unittest.skipUnless(
        hasattr(pikepdf.Pdf, "add_pages_from"), "requires QPDF page-tree import"
    )
    def test_alternating_layers_remain_independent_for_both_page_orders(self):
        with TemporaryDirectory() as work:
            original = Path(work) / "original.pdf"
            translation = Path(work) / "translation.pdf"
            _layered_pdf(original)
            _layered_pdf(translation, red=True)
            with fitz.open(original) as source, fitz.open(translation) as mono:
                for translated_first, expected in (
                    (False, [_BLUE, _RED]),
                    (True, [_RED, _BLUE]),
                ):
                    with interleave_native_pages(
                        source, mono, translated_first=translated_first
                    ) as output:
                        self.assertEqual(
                            [p.get_pixmap().pixel(80, 60) for p in output], expected
                        )
                        self.assertEqual(len(output.get_ocgs()), 4)
