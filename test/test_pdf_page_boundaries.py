"""Regression tests for side-by-side native PDF page boundaries."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import fitz
import pikepdf

from pdf2zh.pdf_page_boundaries import copy_side_by_side_page_boundaries


def _write_pdf(path, pages):
    """Write blank pages with explicit PDF-space boxes for geometry tests."""
    with pikepdf.Pdf.new() as pdf:
        for page_spec in pages:
            media = page_spec["media"]
            page = pdf.add_blank_page(
                page_size=(media[2] - media[0], media[3] - media[1])
            )
            page_obj = page.obj
            page_obj.MediaBox = pikepdf.Array(media)
            if "crop" in page_spec:
                page_obj.CropBox = pikepdf.Array(page_spec["crop"])
            if page_spec.get("rotate", 0):
                page_obj.Rotate = page_spec["rotate"]
            for name, values in page_spec.get("print_boxes", {}).items():
                page_obj[pikepdf.Name(name)] = pikepdf.Array(values)
        pdf.save(path)


def _write_inherited_crop_pdf(path, media, crop, print_boxes):
    _write_pdf(path, [{"media": media, "print_boxes": print_boxes}])
    inherited_path = path.with_suffix(".inherited.pdf")
    with pikepdf.open(path) as pdf:
        pages = pdf.Root.Pages
        pages.MediaBox = pikepdf.Array(media)
        pages.CropBox = pikepdf.Array(crop)
        page = pdf.pages[0].obj
        del page["/MediaBox"]
        pdf.save(inherited_path)
    inherited_path.replace(path)


def _raster(page):
    pixmap = page.get_pixmap(alpha=False)
    return pixmap.width, pixmap.height, pixmap.n, pixmap.samples


def _page_boxes(pdf_bytes, page_number):
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        page = pdf.pages[page_number].obj
        return {
            name: tuple(float(value) for value in page[name])
            for name in ("/TrimBox", "/BleedBox", "/ArtBox")
            if name in page
        }


class PageBoundaryTests(unittest.TestCase):
    def test_shared_projection_uses_inherited_crop_top_alignment_and_panel_defaults(
        self,
    ):
        with TemporaryDirectory() as temporary:
            source_path = Path(temporary) / "source.pdf"
            mono_path = Path(temporary) / "mono.pdf"
            _write_inherited_crop_pdf(
                source_path,
                (0, 0, 300, 400),
                (10, 20, 290, 350),
                {
                    "/TrimBox": (30, 60, 260, 320),
                    "/ArtBox": (40, 80, 250, 300),
                },
            )
            _write_inherited_crop_pdf(
                mono_path,
                (0, 0, 300, 400),
                (15, 40, 285, 340),
                {
                    "/BleedBox": (25, 70, 260, 320),
                    "/ArtBox": (35, 75, 260, 310),
                },
            )

            with fitz.open(source_path) as source, fitz.open(mono_path) as mono:
                self.assertEqual(
                    source.xref_get_key(source[0].xref, "CropBox")[0], "null"
                )
                self.assertEqual(mono.xref_get_key(mono[0].xref, "CropBox")[0], "null")
                self.assertEqual(tuple(source[0].rect), (0, 0, 280, 330))
                self.assertEqual(tuple(mono[0].rect), (0, 0, 270, 300))

                with fitz.open() as dual:
                    sheet = dual.new_page(width=550, height=330)
                    sheet.show_pdf_page(fitz.Rect(0, 0, 280, 330), source, 0)
                    # Retain's shared helper defaults to top alignment: the
                    # shorter right panel starts at y=0, leaving 30 pt below.
                    sheet.show_pdf_page(fitz.Rect(280, 0, 550, 300), mono, 0)
                    before = _raster(sheet)
                    source_before = _raster(source[0])
                    mono_before = _raster(mono[0])

                    copy_side_by_side_page_boundaries(source, mono, dual)

                    self.assertEqual(_raster(sheet), before)
                    self.assertEqual(_raster(source[0]), source_before)
                    self.assertEqual(_raster(mono[0]), mono_before)
                    # Independently derived from the inherited PDF CropBoxes:
                    # raw y maps as crop-top minus y, then the sheet's y axis
                    # is inverted when the display-space union is serialized.
                    # Trim: source [20,30,250,290], right crop fallback
                    # [280,0,550,300] -> display union [20,0,550,300].
                    # Bleed: left crop fallback [0,0,280,330], mono
                    # [290,20,525,270] -> display union [0,0,525,330].
                    # Art: source [30,50,240,270], mono [300,30,525,265]
                    # -> display union [30,30,525,270].
                    self.assertEqual(
                        _page_boxes(dual.tobytes(), 0),
                        {
                            "/TrimBox": (20, 30, 550, 330),
                            "/BleedBox": (0, 0, 525, 330),
                            "/ArtBox": (30, 60, 525, 300),
                        },
                    )

    def test_ordinary_pages_do_not_gain_unauthored_print_boxes(self):
        with fitz.open() as source, fitz.open() as mono, fitz.open() as dual:
            source.new_page(width=200, height=300)
            mono.new_page(width=240, height=280)
            dual.new_page(width=440, height=300)

            copy_side_by_side_page_boundaries(source, mono, dual)

            for name in ("TrimBox", "BleedBox", "ArtBox"):
                self.assertEqual(dual.xref_get_key(dual[0].xref, name)[0], "null")

    def test_babel_side_by_side_boxes_follow_cropped_rotated_leaf_pages_and_order(self):
        from babeldoc.document_il.backend.pdf_creater import PDFCreater

        from pdf2zh.babeldoc_export import source_preserving_pdf_creator

        with TemporaryDirectory() as temporary:
            source_path = Path(temporary) / "source.pdf"
            mono_path = Path(temporary) / "mono.pdf"
            _write_pdf(
                source_path,
                [
                    {
                        "media": (-40, -20, 260, 380),
                        "crop": (-30, 5, 240, 365),
                        "rotate": 90,
                        "print_boxes": {"/TrimBox": (-10, 25, 220, 345)},
                    },
                    {
                        "media": (10, 20, 410, 520),
                        "crop": (20, 40, 380, 470),
                        "print_boxes": {"/BleedBox": (50, 75, 350, 440)},
                    },
                ],
            )
            _write_pdf(
                mono_path,
                [
                    {"media": (0, 0, 280, 300), "crop": (20, 30, 260, 240)},
                    {"media": (0, 0, 250, 520), "crop": (10, 30, 240, 510)},
                ],
            )

            adapter = source_preserving_pdf_creator(PDFCreater)
            writer = object.__new__(adapter)
            for translated_first in (False, True):
                with self.subTest(translated_first=translated_first):
                    config = SimpleNamespace(
                        dual_translate_first=translated_first,
                        input_file=str(source_path),
                    )
                    with fitz.open(source_path) as source, fitz.open(mono_path) as mono:
                        source_before = tuple(_raster(page) for page in source)
                        mono_before = tuple(_raster(page) for page in mono)
                        with writer.create_side_by_side_dual_pdf(
                            source, mono, "unused.pdf", config
                        ) as dual:
                            self.assertEqual(
                                tuple(
                                    (dual[i].rect.width, dual[i].rect.height)
                                    for i in range(2)
                                ),
                                ((600, 270), (590, 480)),
                            )
                            # Source p0: raw TrimBox projected through the
                            # negative-origin crop and /Rotate 90 maps to
                            # [20,20,340,250] in its 360x270 display viewport.
                            # Mono p0's missing TrimBox falls back to its
                            # 240x210 crop, centered 30 pt vertically.
                            # Source p1: raw BleedBox through crop
                            # [20,40,380,470] maps to [30,30,330,395]; its
                            # 360x430 panel is centered in the 480-pt sheet.
                            expected = (
                                {
                                    "/TrimBox": (20, 20, 600, 250),
                                    "/BleedBox": (30, 0, 590, 480),
                                }
                                if not translated_first
                                else {
                                    "/TrimBox": (0, 20, 580, 250),
                                    "/BleedBox": (0, 0, 560, 480),
                                }
                            )
                            self.assertEqual(
                                _page_boxes(dual.tobytes(), 0),
                                {"/TrimBox": expected["/TrimBox"]},
                            )
                            self.assertEqual(
                                _page_boxes(dual.tobytes(), 1),
                                {"/BleedBox": expected["/BleedBox"]},
                            )
                        self.assertEqual(
                            tuple(_raster(page) for page in source), source_before
                        )
                        self.assertEqual(
                            tuple(_raster(page) for page in mono), mono_before
                        )


if __name__ == "__main__":
    unittest.main()
