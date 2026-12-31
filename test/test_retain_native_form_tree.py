import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import fitz
import pikepdf

from pdf2zh.retain_geometry import (
    make_rotation_work_copy,
    restore_retain_form_page_tree,
    restore_rotation_work_output,
)


class RetainNativeFormTreeTests(unittest.TestCase):
    def _make_shared_parent_form_pdf(self, path, rotations=(0, 90, 180, 0)):
        with fitz.open() as document:
            for index, rotation in enumerate(rotations):
                page = document.new_page(width=400, height=500)
                page.insert_text((32, 42), f"Source page {index + 1}")
                widget = fitz.Widget()
                widget.field_name = f"status{index}"
                widget.field_value = "Verified"
                widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
                widget.rect = fitz.Rect(220, 180, 345, 204)
                page.add_widget(widget)
                page.set_rotation(rotation)
            document.save(path)

        staged = path.with_name(f".{path.name}.form-tree.tmp.pdf")
        with pikepdf.open(path) as pdf:
            form = pdf.Root.AcroForm
            widget_fields = [
                field for field in form.Fields if str(field.T).startswith("status")
            ]
            shared = pdf.make_indirect(
                pikepdf.Dictionary(
                    T=pikepdf.String("status"),
                    FT=pikepdf.Name.Tx,
                    V=pikepdf.String("Verified"),
                    Ff=0,
                    DA=widget_fields[0].DA,
                    Kids=pikepdf.Array(widget_fields),
                )
            )
            root = pdf.make_indirect(
                pikepdf.Dictionary(
                    T=pikepdf.String("review"),
                    Kids=pikepdf.Array([shared]),
                )
            )
            shared.Parent = root
            for index, widget in enumerate(widget_fields):
                widget.Parent = shared
                widget.P = pdf.pages[index].obj
                for key in ("/T", "/FT", "/V", "/Ff", "/DA"):
                    if key in widget:
                        del widget[key]
            form.Fields = pikepdf.Array([root])
            pdf.save(staged)
        os.replace(staged, path)

    def _make_renderer_output_without_fields(self, work, output):
        with pikepdf.open(work) as pdf:
            for page in pdf.pages:
                annotations = page.obj.get("/Annots", pikepdf.Array())
                kept = pikepdf.Array(
                    annotation
                    for annotation in annotations
                    if annotation.get("/Subtype") != pikepdf.Name.Widget
                )
                if kept:
                    page.obj["/Annots"] = kept
                elif "/Annots" in page.obj:
                    del page.obj["/Annots"]
            del pdf.Root["/AcroForm"]
            pdf.save(output)
        with fitz.open(output) as document:
            document[3].insert_text((32, 80), "Translated paragraph")
            document.saveIncr()

    def _assert_shared_form_tree(self, path):
        with pikepdf.open(path) as pdf:
            roots = pdf.Root.AcroForm.Fields
            self.assertEqual([str(field.T) for field in roots], ["review"])
            root = roots[0]
            self.assertEqual(len(root.Kids), 1)
            shared = root.Kids[0]
            self.assertEqual(str(shared.T), "status")
            self.assertEqual(shared.Parent.objgen, root.objgen)
            self.assertEqual(len(shared.Kids), 4)
            for index, page in enumerate(pdf.pages):
                widgets = [
                    annotation
                    for annotation in page.obj.get("/Annots", ())
                    if annotation.get("/Subtype") == pikepdf.Name.Widget
                ]
                self.assertEqual(len(widgets), 1)
                self.assertEqual(widgets[0].objgen, shared.Kids[index].objgen)
                self.assertEqual(widgets[0].Parent.objgen, shared.objgen)
                self.assertEqual(widgets[0].P.objgen, page.objgen)

    def test_rotation_restore_keeps_shared_parent_when_no_rotated_page_was_selected(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            work = Path(temporary) / "work.pdf"
            output = Path(temporary) / "rendered.pdf"
            self._make_shared_parent_form_pdf(source)
            original_hash = hashlib.sha256(source.read_bytes()).hexdigest()

            self.assertEqual(
                make_rotation_work_copy(source, work, display_pages=()), [0, 90, 180, 0]
            )
            self._make_renderer_output_without_fields(work, output)
            self.assertTrue(
                restore_rotation_work_output(
                    source,
                    output,
                    display_pages=(),
                    work_source=work,
                    translated_pages={3},
                )
            )

            self._assert_shared_form_tree(output)
            self.assertEqual(
                hashlib.sha256(source.read_bytes()).hexdigest(), original_hash
            )
            with fitz.open(source) as original, fitz.open(output) as restored:
                self.assertEqual([page.rotation for page in restored], [0, 90, 180, 0])
                for expected, actual in zip(original, restored, strict=True):
                    self.assertEqual(expected.mediabox, actual.mediabox)
                    self.assertEqual(expected.cropbox, actual.cropbox)
                self.assertIn("Translated paragraph", restored[3].get_text())
                for index in range(3):
                    self.assertIn(
                        f"Source page {index + 1}", restored[index].get_text()
                    )

    def test_native_form_restore_keeps_shared_parent_when_document_has_no_rotation(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            output = Path(temporary) / "rendered.pdf"
            self._make_shared_parent_form_pdf(source, rotations=(0, 0, 0, 0))
            self._make_renderer_output_without_fields(source, output)

            self.assertTrue(restore_retain_form_page_tree(source, output, pages={3}))

            self._assert_shared_form_tree(output)
            with fitz.open(source) as original, fitz.open(output) as restored:
                self.assertEqual([page.rotation for page in restored], [0, 0, 0, 0])
                for expected, actual in zip(original, restored, strict=True):
                    self.assertEqual(expected.mediabox, actual.mediabox)
                    self.assertEqual(expected.cropbox, actual.cropbox)
                self.assertIn("Translated paragraph", restored[3].get_text())
                for index in range(3):
                    self.assertIn(
                        f"Source page {index + 1}", restored[index].get_text()
                    )

    def test_native_form_restore_skips_catalogs_with_tagged_structure(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.pdf"
            output = Path(temporary) / "rendered.pdf"
            self._make_shared_parent_form_pdf(source)
            with pikepdf.open(source) as pdf:
                pdf.Root.StructTreeRoot = pikepdf.Dictionary(
                    Type=pikepdf.Name.StructTreeRoot
                )
                staged = Path(temporary) / "source-with-structure.pdf"
                pdf.save(staged)
            staged.replace(source)
            output.write_bytes(source.read_bytes())
            original_output_hash = hashlib.sha256(output.read_bytes()).hexdigest()

            self.assertFalse(restore_retain_form_page_tree(source, output, pages={3}))
            self.assertEqual(
                hashlib.sha256(output.read_bytes()).hexdigest(), original_output_hash
            )


if __name__ == "__main__":
    unittest.main()
