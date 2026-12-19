import tempfile
import unittest
from pathlib import Path

import fitz
import pikepdf

from pdf2zh.pdf_destinations import restore_destination_names
from pdf2zh.pdf_outline import copy_source_outline


class DestinationNameTests(unittest.TestCase):
    def test_restore_names_rebinds_target_pages_and_keeps_other_target_names(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pdf"
            output = Path(directory) / "output.pdf"
            with pikepdf.Pdf.new() as pdf:
                first = pdf.add_blank_page()
                second = pdf.add_blank_page()
                tree = pikepdf.NameTree.new(pdf)
                tree["focus area"] = pikepdf.Dictionary(
                    D=pikepdf.Array([second.obj, pikepdf.Name.XYZ, None, 140, None]),
                )
                pdf.Root.Names = pikepdf.Dictionary(Dests=tree.obj)
                pdf.Root.Dests = pikepdf.Dictionary(
                    legacy=pikepdf.Array(
                        [first.obj, pikepdf.Name.FitR, 20, 30, 100, 160]
                    ),
                )
                pdf.save(source)
            with pikepdf.Pdf.new() as pdf:
                first = pdf.add_blank_page()
                pdf.add_blank_page()
                tree = pikepdf.NameTree.new(pdf)
                tree["existing"] = pikepdf.Array([first.obj, pikepdf.Name.Fit])
                pdf.Root.Names = pikepdf.Dictionary(Dests=tree.obj)
                pdf.save(output)

            self.assertTrue(restore_destination_names(source, output))
            self.assertFalse(restore_destination_names(source, output))
            with pikepdf.open(output) as result:
                tree = pikepdf.NameTree(result.Root.Names.Dests)
                self.assertEqual(set(tree.keys()), {"focus area", "existing"})
                self.assertEqual(tree["existing"][0].objgen, result.pages[0].obj.objgen)
                self.assertEqual(
                    tree["focus area"][0].objgen, result.pages[1].obj.objgen
                )
                self.assertEqual(list(tree["focus area"])[2:], [None, 140, None])
                legacy = result.Root.Dests.legacy
                self.assertEqual(legacy[0].objgen, result.pages[0].obj.objgen)
                self.assertEqual(
                    list(legacy)[1:], [pikepdf.Name.FitR, 20, 30, 100, 160]
                )


def _document(sizes):
    document = fitz.open()
    for width, height in sizes:
        document.new_page(width=width, height=height)
    return document


def _set_destination(document, item_index, page_index, suffix):
    xref = document.get_outline_xrefs()[item_index]
    document.xref_set_key(
        xref,
        "Dest",
        f"[{document[page_index].xref} 0 R {suffix}]",
    )
    document.xref_set_key(xref, "A", "null")


def _destination(document, item_index):
    xref = document.get_outline_xrefs()[item_index]
    kind, value = document.xref_get_key(xref, "Dest")
    return kind, value


def _assert_native_destination(test, document, item_index, page_index, suffix):
    kind, raw = _destination(document, item_index)
    test.assertEqual(kind, "array")
    import re

    match = re.match(r"^\[\s*(\d+)\s+\d+\s+R\s*(/.*)\]$", raw)
    test.assertIsNotNone(match, raw)
    test.assertEqual(int(match.group(1)), document[page_index].xref)
    test.assertEqual(match.group(2), suffix)


class PDFOutlineCopyTests(unittest.TestCase):
    def test_mono_copies_fit_r_style_and_is_idempotent_after_reopen(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mono.pdf"
            source_path = Path(temp) / "source.pdf"
            with _document([(300, 400), (300, 400)]) as source:
                source.set_toc([[1, "Article", 1], [2, "Results", 2]], collapse=0)
                _set_destination(source, 0, 0, "/FitR 10 350 220 310")
                _set_destination(source, 1, 1, "/XYZ 24 300 1.25")
                source.xref_set_key(source.get_outline_xrefs()[0], "C", "[1 0 0]")
                source.xref_set_key(source.get_outline_xrefs()[0], "F", "2")
                source.save(source_path)

                with _document([(300, 400), (300, 400)]) as target:
                    self.assertTrue(copy_source_outline(source, target, layout="mono"))
                    target.save(path)

            with fitz.open(path) as output, fitz.open(source_path) as source:
                toc = output.get_toc(False)
                self.assertEqual(
                    [(item[0], item[1], item[2]) for item in toc],
                    [
                        (1, "Article", 1),
                        (2, "Results", 2),
                    ],
                )
                _assert_native_destination(self, output, 0, 0, "/FitR 10 350 220 310")
                _assert_native_destination(self, output, 1, 1, "/XYZ 24 300 1.25")
                self.assertEqual(toc[0][3]["color"], (1.0, 0.0, 0.0))
                self.assertTrue(toc[0][3]["bold"])
                self.assertFalse(copy_source_outline(source, output, layout="mono"))

    def test_alternating_maps_source_pages_to_one_based_odd_pages(self):
        with _document([(300, 400), (320, 410)]) as source:
            source.set_toc([[1, "Page one", 1], [1, "Page two", 2]])
            _set_destination(source, 0, 0, "/FitR 5 350 200 300")
            _set_destination(source, 1, 1, "/FitR 10 360 250 330")

            with _document([(300, 400), (300, 400), (320, 410), (320, 410)]) as target:
                self.assertTrue(
                    copy_source_outline(source, target, layout="alternating")
                )
                toc = target.get_toc(False)
                self.assertEqual([item[2] for item in toc], [1, 3])
                _assert_native_destination(self, target, 0, 0, "/FitR 5 350 200 300")
                _assert_native_destination(self, target, 1, 2, "/FitR 10 360 250 330")

    def test_side_by_side_maps_fit_r_and_xyz_through_cropped_centered_view(self):
        with _document([(300, 400)]) as source:
            source[0].set_cropbox(fitz.Rect(10, 20, 290, 380))
            source.set_toc([[1, "Rectangle", 1], [1, "Point", 1]])
            _set_destination(source, 0, 0, "/FitR 30 300 80 340")
            _set_destination(source, 1, 0, "/XYZ 20 320 1.25")

            with _document([(500, 500)]) as target:
                self.assertTrue(
                    copy_source_outline(
                        source,
                        target,
                        layout="side_by_side",
                        translated_first=True,
                        center_vertically=True,
                    )
                )
                _assert_native_destination(self, target, 0, 0, "/FitR 240 350 290 390")
                _assert_native_destination(self, target, 1, 0, "/XYZ 230 370 1.25")

    def test_rotated_cropped_xyz_uses_display_viewport_then_target_native_coords(self):
        with _document([(300, 400)]) as source:
            source[0].set_cropbox(fitz.Rect(10, 15, 290, 385))
            source[0].set_rotation(90)
            source.set_toc([[1, "Rotated section", 1]])
            _set_destination(source, 0, 0, "/XYZ 30 60 1.25")
            with _document([(570, 340)]) as target:
                self.assertTrue(
                    copy_source_outline(
                        source,
                        target,
                        layout="side_by_side",
                        translated_first=True,
                        center_vertically=True,
                    )
                )
                _assert_native_destination(self, target, 0, 0, "/XYZ 245 290 1.25")

    def test_named_fit_r_destination_is_resolved_and_written_as_local_page_array(self):
        with _document([(300, 400)]) as source:
            source.set_toc([[1, "Named section", 1]])
            destination_xref = source.get_new_xref()
            source.update_object(
                destination_xref,
                f"<< /Names [ {fitz.get_pdf_str('chapter')} "
                f"[{source[0].xref} 0 R /FitR 15 350 250 320] ] >>",
            )
            names_xref = source.get_new_xref()
            source.update_object(names_xref, f"<< /Dests {destination_xref} 0 R >>")
            source.xref_set_key(source.pdf_catalog(), "Names", f"{names_xref} 0 R")
            source.xref_set_key(
                source.get_outline_xrefs()[0], "Dest", fitz.get_pdf_str("chapter")
            )

            with _document([(300, 400)]) as target:
                self.assertTrue(copy_source_outline(source, target, layout="mono"))
                item = target.get_toc(False)[0]
                self.assertEqual((item[0], item[1], item[2]), (1, "Named section", 1))
                _assert_native_destination(self, target, 0, 0, "/FitR 15 350 250 320")

    def test_inactive_groups_and_unsupported_external_actions_stay_inert(self):
        with _document([(300, 400)]) as source:
            source.set_toc([[1, "Group", 1], [2, "External", 1]], collapse=0)
            xrefs = source.get_outline_xrefs()
            source.xref_set_key(xrefs[0], "Dest", "null")
            source.xref_set_key(xrefs[0], "A", "null")
            source.xref_set_key(xrefs[0], "Count", "-1")
            source.xref_set_key(xrefs[1], "Dest", "null")
            source.xref_set_key(
                xrefs[1],
                "A",
                "<< /S /URI /URI (https://example.test/outside) >>",
            )

            with _document([(300, 400)]) as target:
                self.assertTrue(copy_source_outline(source, target, layout="mono"))
                toc = target.get_toc(False)
                self.assertEqual([item[1] for item in toc], ["Group", "External"])
                self.assertTrue(toc[0][3]["collapse"])
                self.assertEqual(_destination(target, 0), ("null", "null"))
                self.assertEqual(_destination(target, 1), ("null", "null"))
                self.assertEqual(
                    target.xref_get_key(target.get_outline_xrefs()[1], "A"),
                    ("null", "null"),
                )


if __name__ == "__main__":
    unittest.main()
