"""RetainPDF binds translation artwork and masks to native PDF layers."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import fitz
import pikepdf

from pdf2zh.retain_layer_masks import ConditionalCovers
from pdf2zh.retain_overlay_marks import bind_translation_scopes


def _write_layer_source(path):
    with fitz.open() as pdf:
        page = pdf.new_page(width=160, height=120)
        first = pdf.add_ocg("Review layer", on=True)
        second = pdf.add_ocg("Review layer", on=True)
        page.insert_text((20, 32), "Layered text", oc=second)
        pdf.save(path)
    return first, second


class RetainLayeredTextTests(unittest.TestCase):
    def test_same_name_nested_layers_follow_native_membership(self):
        from pdf2zh.retain_source_layers import source_layer_conditions

        with TemporaryDirectory() as work:
            raw = Path(work) / "raw.pdf"
            layered = Path(work) / "layered.pdf"
            _write_layer_source(raw)
            with pikepdf.open(raw) as pdf:
                page = pdf.pages[0]
                original = pikepdf.unparse_content_stream(
                    pikepdf.parse_content_stream(page)
                )
                page.Resources.Properties.Outer = pdf.Root.OCProperties.OCGs[0]
                page.Contents = pdf.make_stream(
                    b"/OC /Outer BDC\n" + original + b"\nEMC"
                )
                pdf.save(layered)
            with fitz.open(layered) as pdf:
                bounds = list(pdf[0].search_for("Layered text")[0])
            with pikepdf.open(layered) as pdf:
                expected = {group.objgen for group in pdf.Root.OCProperties.OCGs}
            item = {
                "item_id": "p1-b0",
                "bbox": bounds,
                "source_text": "Layered text",
                "source_nodes": [{"original": "Layered text", "bbox": bounds}],
                "lines": [
                    {
                        "bbox": bounds,
                        "spans": [
                            {"type": "text", "content": "Layered text", "bbox": bounds}
                        ],
                    }
                ],
            }
            conditions = source_layer_conditions(layered, {0: [item]})
            self.assertEqual(set(conditions["p1-b0"]), expected)

    def test_identified_overlay_marked_content_uses_source_layer(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            source = root / "source.pdf"
            overlay = root / "overlay.pdf"
            result = root / "bound.pdf"
            first, second = _write_layer_source(source)
            with pikepdf.Pdf.new() as pdf:
                page = pdf.add_blank_page(page_size=(160, 120))
                page.Contents = pdf.make_stream(
                    b"/Span << /MCID 0 >> BDC q 0 0 1 rg 20 20 40 20 re f Q EMC",
                )
                figure = pdf.make_indirect(
                    pikepdf.Dictionary(
                        Type=pikepdf.Name.StructElem,
                        S=pikepdf.Name.Figure,
                        Alt="pdf2zh-layer:p1-b0",
                        Pg=page.obj,
                        K=0,
                    )
                )
                pdf.Root.StructTreeRoot = pdf.make_indirect(
                    pikepdf.Dictionary(
                        Type=pikepdf.Name.StructTreeRoot,
                        K=figure,
                    )
                )
                pdf.save(overlay)
            self.assertEqual(
                bind_translation_scopes(
                    overlay,
                    source,
                    {"p1-b0": ((first, 0),)},
                    result,
                ),
                {"p1-b0"},
            )
            self.assert_layer_scope(result)
            nested = root / "nested.pdf"
            bind_translation_scopes(
                overlay, source, {"p1-b0": ((first, 0), (second, 0))}, nested
            )
            with pikepdf.open(nested) as pdf:
                page = pdf.pages[0]
                scopes = [
                    item.operands[1]
                    for item in pikepdf.parse_content_stream(page)
                    if str(item.operator) == "BDC"
                    and item.operands[0] == pikepdf.Name.OC
                ]
                self.assertEqual(len(scopes), 2)
                references = {
                    page.Resources.Properties[str(name)].objgen for name in scopes
                }
                self.assertEqual(
                    references, {member.objgen for member in pdf.Root.OCProperties.OCGs}
                )

    def test_mask_content_is_rebound_without_adding_an_unconditional_cover(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            source = root / "source.pdf"
            rendered = root / "rendered.pdf"
            first, _ = _write_layer_source(source)
            with pikepdf.Pdf.new() as pdf:
                page = pdf.add_blank_page(page_size=(160, 120))
                page.Contents = pdf.make_stream(b"q 0 0 1 rg 20 20 40 20 re f Q")
                page.Contents.Pdf2zhMaskProbe = 0
                pdf.save(rendered)
            masks = ConditionalCovers({"p1-b0": ((first, 0),)}, "Pdf2zhMaskProbe")
            masks.references[0] = ((first, 0),)
            masks.count = 1
            masks.bind(rendered, source)
            self.assert_layer_scope(rendered)
            with pikepdf.open(rendered) as pdf:
                self.assertNotIn("/Pdf2zhMaskProbe", pdf.pages[0].Contents)

    def assert_layer_scope(self, path):
        with pikepdf.open(path) as pdf:
            page = pdf.pages[0]
            scopes = [
                item.operands[1]
                for item in pikepdf.parse_content_stream(page)
                if str(item.operator) == "BDC" and item.operands[0] == pikepdf.Name.OC
            ]
            self.assertEqual(len(scopes), 1)
            group = page.Resources.Properties[str(scopes[0])]
            self.assertEqual(group.Type, pikepdf.Name.OCG)
            self.assertIn(
                group.objgen, {member.objgen for member in pdf.Root.OCProperties.OCGs}
            )
