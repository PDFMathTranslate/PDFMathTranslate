"""Safe link annotations survive bilingual page composition."""

import io
import tempfile
import unittest
from pathlib import Path

import fitz
import pikepdf

from pdf2zh.pdf_navigation import (
    _copy_panel_links,
    copy_side_by_side_links,
    copy_source_page_labels,
    insert_alternating_pdf_pages,
    interleave_native_pages,
    restore_alternating_goto_positions,
)


class AlternatingFormTests(unittest.TestCase):
    @unittest.skipUnless(
        hasattr(pikepdf.Pdf, "add_pages_from"), "requires form-aware page copying"
    )
    def test_widgets_on_different_pages_keep_one_parent_field_per_language(self):
        with tempfile.TemporaryDirectory() as directory:
            flat = Path(directory) / "flat.pdf"
            grouped = Path(directory) / "grouped.pdf"
            with fitz.open() as source:
                for index in range(2):
                    page = source.new_page()
                    field = fitz.Widget()
                    field.rect = fitz.Rect(20, 50, 120, 66)
                    field.field_name = f"pending_{index}"
                    field.field_type = fitz.PDF_WIDGET_TYPE_TEXT
                    field.field_value = "Pending"
                    page.add_widget(field)
                source.save(flat)
            with pikepdf.open(flat) as source:
                children = source.Root.AcroForm.Fields
                parent = source.make_indirect(
                    pikepdf.Dictionary(
                        T=pikepdf.String("review"),
                        FT=pikepdf.Name.Tx,
                        V=pikepdf.String("Pending"),
                        Kids=children,
                    )
                )
                for page, child in zip(source.pages, children, strict=True):
                    child.Parent = parent
                    child.P = page.obj
                    for key in ("/T", "/FT", "/V"):
                        del child[key]
                source.Root.AcroForm.Fields = pikepdf.Array([parent])
                source.Root.AcroForm.CO = pikepdf.Array([parent])
                source.save(grouped)

            with (
                fitz.open(grouped) as source,
                interleave_native_pages(source, source) as output,
            ):
                with pikepdf.open(io.BytesIO(output.tobytes())) as parsed:
                    original, translated = parsed.Root.AcroForm.Fields
                    self.assertEqual(
                        [field.objgen for field in parsed.Root.AcroForm.CO],
                        [original.objgen, translated.objgen],
                    )
                    self.assertEqual(str(original.T), "review")
                    self.assertNotEqual(original.T, translated.T)
                    for index, parent in enumerate((original, translated)):
                        self.assertEqual(len(parent.Kids), 2)
                        for page_index, widget in zip(
                            (index, index + 2), parent.Kids, strict=True
                        ):
                            page = parsed.pages[page_index].obj
                            self.assertEqual(widget.P.objgen, page.objgen)
                            self.assertEqual(widget.Parent.objgen, parent.objgen)
                            self.assertEqual(widget.objgen, page.Annots[0].objgen)

    @unittest.skipUnless(
        hasattr(pikepdf.Pdf, "add_pages_from"), "requires form-aware page copying"
    )
    def test_interleaved_fields_edit_independently_and_links_keep_targets(self):
        with fitz.open() as source:
            page = source.new_page(width=300, height=400)
            page.insert_text((25, 45), "Source form")
            field = fitz.Widget()
            field.rect = fitz.Rect(20, 120, 170, 150)
            field.field_type = fitz.PDF_WIDGET_TYPE_TEXT
            field.field_name = "status"
            field.field_value = "Pending"
            page.add_widget(field)
            target = source.new_page(width=400, height=500)
            target.set_cropbox(fitz.Rect(20, 30, 375, 465))
            target.set_rotation(90)
            source[0].insert_link(
                {
                    "kind": fitz.LINK_GOTO,
                    "page": 1,
                    "from": fitz.Rect(23, 30, 90, 48),
                    "to": fitz.Point(105, 190),
                    "zoom": 1.5,
                }
            )
            with fitz.open(stream=source.tobytes(), filetype="pdf") as mono:
                expected = mono[0].get_links()[0]
                for translated_first in (False, True):
                    with (
                        self.subTest(translated_first=translated_first),
                        interleave_native_pages(
                            source, mono, translated_first=translated_first
                        ) as dual,
                    ):
                        original_index = int(translated_first)
                        translated_index = 1 - original_index
                        self.assertEqual(len(dual), 4)
                        self.assertEqual(
                            dual[original_index].first_widget.field_name, "status"
                        )
                        translated_page = dual[translated_index]
                        translated_field = translated_page.first_widget
                        self.assertNotEqual(translated_field.field_name, "status")
                        translated_field.field_value = "Reviewed"
                        translated_field.update()
                        with fitz.open(
                            stream=dual.tobytes(), filetype="pdf"
                        ) as reopened:
                            self.assertEqual(
                                reopened[original_index].first_widget.field_value,
                                "Pending",
                            )
                            self.assertEqual(
                                reopened[translated_index].first_widget.field_value,
                                "Reviewed",
                            )
                            for index in (original_index, translated_index):
                                (link,) = reopened[index].get_links()
                                self.assertEqual(link["page"], index + 2)
                                self.assertEqual(link["to"], expected["to"])
                                self.assertEqual(link["zoom"], expected["zoom"])


def _compose(
    source, mono, dual_path, *, translated_first=False, center_vertically=False
):
    with fitz.open() as dual:
        for index in range(len(source)):
            source_rect = source[index].rect
            mono_rect = mono[index].rect
            height = max(source_rect.height, mono_rect.height)
            width = source_rect.width + mono_rect.width
            page = dual.new_page(width=width, height=height)
            if translated_first:
                source_x, mono_x = mono_rect.width, 0
            else:
                source_x, mono_x = 0, source_rect.width
            source_y = (
                max(0, (height - source_rect.height) / 2) if center_vertically else 0
            )
            mono_y = max(0, (height - mono_rect.height) / 2) if center_vertically else 0
            page.show_pdf_page(
                fitz.Rect(
                    source_x,
                    source_y,
                    source_x + source_rect.width,
                    source_y + source_rect.height,
                ),
                source,
                index,
            )
            page.show_pdf_page(
                fitz.Rect(
                    mono_x, mono_y, mono_x + mono_rect.width, mono_y + mono_rect.height
                ),
                mono,
                index,
            )
        copy_side_by_side_links(
            source,
            mono,
            dual,
            translated_first=translated_first,
            center_vertically=center_vertically,
        )
        # Running the copier twice should not duplicate exact annotations.
        copy_side_by_side_links(
            source,
            mono,
            dual,
            translated_first=translated_first,
            center_vertically=center_vertically,
        )
        dual.save(dual_path)


class SideBySideLinkTests(unittest.TestCase):
    def test_side_by_side_links_copy_appearance_fields_without_changing_targets(self):
        with fitz.open() as source, fitz.open() as dual:
            source.new_page(width=300, height=400)
            source.new_page(width=300, height=400)
            page = source[0]
            page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": fitz.Rect(20, 30, 110, 44),
                    "uri": "https://example.org/appearance",
                }
            )
            page.insert_link(
                {
                    "kind": fitz.LINK_GOTO,
                    "from": fitz.Rect(20, 60, 110, 74),
                    "page": 1,
                    "to": fitz.Point(35, 50),
                }
            )
            uri_xref, goto_xref = [xref for xref, *_ in page.annot_xrefs()]
            source.xref_set_key(uri_xref, "Border", "[0 0 1]")
            source.xref_set_key(uri_xref, "BS", "null")
            source.xref_set_key(uri_xref, "C", "[0 1 1]")
            source.xref_set_key(uri_xref, "H", "/I")
            source.xref_set_key(goto_xref, "Border", "null")
            source.xref_set_key(goto_xref, "BS", "<</Type/Border/S/D/W 2/D [3 1]>>")
            source.xref_set_key(goto_xref, "C", "[1 0 0]")
            source.xref_set_key(goto_xref, "H", "/O")

            for page in source:
                dual.new_page(width=600, height=400)
            copy_side_by_side_links(source, source, dual)
            copy_side_by_side_links(source, source, dual)

            with fitz.open(stream=dual.tobytes(), filetype="pdf") as result:
                links = result[0].get_links()
                self.assertEqual(len(links), 4)
                uri_links = [link for link in links if link["kind"] == fitz.LINK_URI]
                goto_links = [link for link in links if link["kind"] == fitz.LINK_GOTO]
                self.assertEqual(len(uri_links), 2)
                self.assertEqual(len(goto_links), 2)
                self.assertEqual(
                    {link["uri"] for link in uri_links},
                    {"https://example.org/appearance"},
                )
                self.assertEqual(
                    [
                        link["page"]
                        for link in sorted(goto_links, key=lambda link: link["from"].x0)
                    ],
                    [1, 1],
                )
                self.assertEqual(
                    [
                        round(link["to"].x)
                        for link in sorted(goto_links, key=lambda link: link["from"].x0)
                    ],
                    [35, 335],
                )

                for link in uri_links:
                    xref = link["xref"]
                    self.assertEqual(
                        result.xref_get_key(xref, "Border"), ("array", "[0 0 1]")
                    )
                    self.assertEqual(result.xref_get_key(xref, "BS"), ("null", "null"))
                    self.assertEqual(
                        result.xref_get_key(xref, "C"), ("array", "[0 1 1]")
                    )
                    self.assertEqual(result.xref_get_key(xref, "H"), ("name", "/I"))
                for link in goto_links:
                    xref = link["xref"]
                    self.assertEqual(
                        result.xref_get_key(xref, "Border"), ("null", "null")
                    )
                    self.assertEqual(
                        result.xref_get_key(xref, "BS"),
                        ("dict", "<</Type/Border/S/D/W 2/D[3 1]>>"),
                    )
                    self.assertEqual(
                        result.xref_get_key(xref, "C"), ("array", "[1 0 0]")
                    )
                    self.assertEqual(result.xref_get_key(xref, "H"), ("name", "/O"))

    def test_side_by_side_links_without_style_keep_style_fields_absent(self):
        with fitz.open() as source, fitz.open() as dual:
            page = source.new_page(width=200, height=300)
            page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": fitz.Rect(20, 30, 110, 44),
                    "uri": "https://example.org/no-style",
                }
            )
            ((xref, *_),) = page.annot_xrefs()
            for key in ("Border", "BS", "C", "H"):
                source.xref_set_key(xref, key, "null")
            dual.new_page(width=400, height=300)

            copy_side_by_side_links(source, source, dual)
            with fitz.open(stream=dual.tobytes(), filetype="pdf") as result:
                for link in result[0].get_links():
                    for key in ("Border", "BS", "C", "H"):
                        self.assertEqual(
                            result.xref_get_key(link["xref"], key), ("null", "null")
                        )

    def test_side_by_side_links_with_unsafe_style_keep_no_border_fallback(self):
        with fitz.open() as source, fitz.open() as dual:
            page = source.new_page(width=200, height=300)
            page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": fitz.Rect(20, 30, 110, 44),
                    "uri": "https://example.org/unsafe-style",
                }
            )
            ((xref, *_),) = page.annot_xrefs()
            source.xref_set_key(xref, "Border", "/UnsupportedBorderValue")
            dual.new_page(width=400, height=300)

            copy_side_by_side_links(source, source, dual)
            with fitz.open(stream=dual.tobytes(), filetype="pdf") as result:
                links = result[0].get_links()
                self.assertEqual(len(links), 2)
                for link in links:
                    self.assertEqual(
                        result.xref_get_key(link["xref"], "BS"), ("dict", "<</W 0>>")
                    )

    def test_quad_hotspots_follow_rotated_scaled_panel_and_crop(self):
        with pikepdf.Pdf.new() as author, fitz.open() as mono, fitz.open() as dual:
            page = author.add_blank_page(page_size=(100, 100))
            page.obj.CropBox = pikepdf.Array([10, 20, 90, 80])
            page.obj.Rotate = 90
            page.obj.UserUnit = 2
            shapes = (
                (
                    "lines",
                    [6, 32, 22, 32, 22, 40, 6, 40, 35, 60, 66.6, 60, 66.6, 69, 35, 69],
                ),
                ("lines", [35, 45, 52, 45, 52, 54, 35, 54]),
                ("hidden", [6, 50, 9, 50, 9, 55, 6, 55]),
                ("fallback", [15, 30, 25, 30, 25, 75, 15, 75]),
            )
            page.obj.Annots = pikepdf.Array(
                [
                    author.make_indirect(
                        pikepdf.Dictionary(
                            Type=pikepdf.Name.Annot,
                            Subtype=pikepdf.Name.Link,
                            Rect=pikepdf.Array([5, 30, 66.6, 70]),
                            QuadPoints=author.make_indirect(pikepdf.Array(points)),
                            A=pikepdf.Dictionary(
                                S=pikepdf.Name.URI, URI=f"https://example.org/{label}"
                            ),
                        )
                    )
                    for label, points in shapes
                ]
            )
            stream = io.BytesIO()
            author.save(stream)
            mono.new_page(width=220, height=200)
            dual.new_page(width=340, height=200)
            with fitz.open(stream=stream.getvalue(), filetype="pdf") as source:
                for _ in range(2):
                    copy_side_by_side_links(
                        source,
                        mono,
                        dual,
                        translated_first=True,
                        center_vertically=True,
                    )
            with pikepdf.open(io.BytesIO(dual.tobytes())) as parsed:
                annotations = parsed.pages[0].Annots
                self.assertEqual(
                    [str(link.A.URI).split("/")[-1] for link in annotations],
                    ["lines", "lines", "fallback"],
                )
                for link in annotations:
                    for actual, expected in zip(
                        link.Rect, (240, 66.8, 320, 180), strict=True
                    ):
                        self.assertAlmostEqual(float(actual), expected, places=4)
                for link, shape in zip(
                    annotations[:2],
                    (
                        [
                            244,
                            180,
                            244,
                            156,
                            260,
                            156,
                            260,
                            180,
                            300,
                            130,
                            300,
                            66.8,
                            318,
                            66.8,
                            318,
                            130,
                        ],
                        [270, 130, 270, 96, 288, 96, 288, 130],
                    ),
                    strict=True,
                ):
                    for actual, expected in zip(link.QuadPoints, shape, strict=True):
                        self.assertAlmostEqual(float(actual), expected, places=4)
                self.assertNotIn("/QuadPoints", annotations[2])

    def test_skewed_hotspot_crop_preserves_polygon_area(self):
        with fitz.open() as source, fitz.open() as dual:
            page = source.new_page(width=100, height=100)
            page.set_cropbox(fitz.Rect(20, 0, 100, 100))
            page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": fitz.Rect(0, 0, 70, 90),
                    "uri": "https://example.org/skewed",
                }
            )
            ((xref, *_),) = page.annot_xrefs()
            source.xref_set_key(xref, "Rect", "[5 5 85 85]")
            source.xref_set_key(xref, "QuadPoints", "[5 45 45 5 85 45 45 85]")
            page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": fitz.Rect(0, 0, 70, 90),
                    "uri": "https://example.org/concave",
                }
            )
            _, (concave, *_) = page.annot_xrefs()
            source.xref_set_key(concave, "Rect", "[5 5 85 85]")
            source.xref_set_key(concave, "QuadPoints", "[5 20 85 20 50 45 85 85]")
            dual.new_page(width=160, height=100)
            copy_side_by_side_links(source, source, dual)
            with pikepdf.open(io.BytesIO(dual.tobytes())) as parsed:
                left, left_concave, right, right_concave = parsed.pages[0].Annots
                self.assertEqual(len(left.QuadPoints), 40)
                self.assertEqual(len(right.QuadPoints), 40)
                for link, offset, expected_area in (
                    (left, 0, 2975),
                    (right, 80, 2975),
                    (left_concave, 0, 1371.09375),
                    (right_concave, 80, 1371.09375),
                ):
                    points = list(map(float, link.QuadPoints))
                    area = 0.0
                    for index in range(0, len(points), 8):
                        quad = list(
                            zip(
                                points[index : index + 8 : 2],
                                points[index + 1 : index + 8 : 2],
                            )
                        )
                        self.assertTrue(
                            all(
                                offset <= x <= offset + 65 and 5 <= y <= 85
                                for x, y in quad
                            )
                        )
                        area += (
                            sum(
                                x * ny - y * nx
                                for (x, y), (nx, ny) in zip(quad, quad[1:] + quad[:1])
                            )
                            / 2
                        )
                    self.assertAlmostEqual(area, expected_area, places=4)

    @unittest.skipUnless(
        hasattr(pikepdf.Pdf, "add_pages_from"), "requires native page copying"
    )
    def test_quadpoints_use_native_copy_for_interleaving(self):
        with fitz.open() as source:
            page = source.new_page(width=100, height=100)
            page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": fitz.Rect(20, 20, 80, 80),
                    "uri": "https://example.org/lines",
                }
            )
            ((xref, *_),) = page.annot_xrefs()
            points = [25, 40, 35, 40, 35, 45, 25, 45, 30, 50, 55, 50, 55, 65, 30, 65]
            source.xref_set_key(
                xref, "QuadPoints", "[" + " ".join(map(str, points)) + "]"
            )
            with interleave_native_pages(source, source) as paired:
                with pikepdf.open(io.BytesIO(paired.tobytes())) as parsed:
                    self.assertEqual(
                        [list(page.Annots[0].QuadPoints) for page in parsed.pages],
                        [points, points],
                    )

    def test_native_fit_and_named_targets_follow_the_rotated_scaled_page(self):
        from pdf2zh.pdf_destinations import LocalDestinations

        with fitz.open() as author:
            author.new_page(width=300, height=400)
            target = author.new_page(width=300, height=400)
            target.set_mediabox(fitz.Rect(-20, -10, 280, 390))
            target.set_cropbox(fitz.Rect(-10, 20, 260, 360))
            target.set_rotation(90)
            author.xref_set_key(target.xref, "UserUnit", "2")
            page = author[0]
            for index in range(6):
                page.insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "page": 1,
                        "to": fitz.Point(10, 30),
                        "from": fitz.Rect(22, 20 + index * 30, 120, 40 + index * 30),
                    }
                )
            references = [xref for xref, *_ in page.annot_xrefs()]
            target_xref = target.xref
            author.xref_set_key(
                author.pdf_catalog(),
                "Names",
                f"<< /Dests << /Names [(focus area) << /D [{target_xref} 0 R /XYZ null 125 null] >>] >> >>",
            )
            arrays = (
                "[TARGET /FitR 40 70 90 120]",
                "[TARGET /Fit]",
                "(focus area)",
                "[TARGET /FitH 115]",
            )
            for xref, array in zip(references[:4], arrays, strict=True):
                author.xref_set_key(xref, "A", "null")
                author.xref_set_key(
                    xref, "Dest", array.replace("TARGET", f"{target_xref} 0 R")
                )
            author.xref_set_key(references[4], "A", "<< /S /Named /N /NextPage >>")
            author.xref_set_key(references[5], "A", "<< /S /Named /N /Print >>")
            with (
                fitz.open(stream=author.tobytes(), filetype="pdf") as source,
                fitz.open() as dual,
            ):
                for page in source:
                    dual.new_page(width=2 * page.rect.width, height=page.rect.height)
                copy_side_by_side_links(source, source, dual)
                copy_side_by_side_links(source, source, dual)
                with fitz.open(stream=dual.tobytes(), filetype="pdf") as reopened:
                    destinations = LocalDestinations(reopened)
                    explicit = []
                    actions = []
                    for xref, *_ in reopened[0].annot_xrefs():
                        index, suffix = destinations.read(xref)
                        if suffix is None:
                            actions.append(destinations.link(xref)[2])
                        else:
                            self.assertEqual(index, 1)
                            explicit.append(suffix)
                    self.assertEqual(actions, ["NextPage", "NextPage"])
                    self.assertCountEqual(
                        explicit,
                        [
                            "/FitR 80 340 180 440",
                            "/FitR 760 340 860 440",
                            "/FitR 0 0 680 540",
                            "/FitR 680 0 1360 540",
                            "/XYZ 190 null null",
                            "/XYZ 870 null null",
                            "/FitV 170",
                            "/FitV 850",
                        ],
                    )

                with interleave_native_pages(
                    source, source, translated_first=True
                ) as alternating:
                    reader = LocalDestinations(alternating)
                    for panel in (0, 1):
                        actions = [
                            reader.link(xref)
                            for xref, *_ in alternating[panel].annot_xrefs()
                        ]
                        self.assertCountEqual(
                            [
                                (index, suffix)
                                for kind, index, suffix, _ in filter(None, actions)
                            ],
                            [
                                (panel + 2, suffix)
                                for suffix in (
                                    "/FitR 40 70 90 120",
                                    "/Fit",
                                    "/XYZ null 125 null",
                                    "/FitH 115",
                                    "/XYZ -10 30 null",
                                )
                            ],
                        )

    def test_page_labels_keep_nondefault_numbers_and_alternating_pairs(self):
        with fitz.open() as source, fitz.open() as mono, fitz.open() as dual:
            for _ in range(3):
                source.new_page()
                mono.new_page()
            for _ in range(6):
                dual.new_page()
            source.set_page_labels(
                [
                    {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 4},
                    {"startpage": 2, "prefix": "S-", "style": "D", "firstpagenum": 12},
                ]
            )

            self.assertTrue(copy_source_page_labels(source, mono))
            self.assertEqual(mono.get_page_labels(), source.get_page_labels())
            self.assertFalse(copy_source_page_labels(source, mono))
            self.assertTrue(copy_source_page_labels(source, dual, alternating=True))
            self.assertEqual(
                [page.get_label() for page in dual],
                ["iv", "iv", "v", "v", "S-12", "S-12"],
            )
            self.assertFalse(copy_source_page_labels(source, dual, alternating=True))

    def test_safe_links_clip_and_goto_targets_follow_unequal_panel_widths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "source.pdf"
            mono_path = root / "mono.pdf"
            dual_path = root / "dual.pdf"

            with fitz.open() as source:
                source.new_page(width=300, height=400)
                source.new_page(width=420, height=500)
                source.new_page(width=250, height=450)
                source[0].insert_text((20, 180), "source page zero")
                source[1].insert_text((20, 180), "source page one")
                source[2].insert_text((20, 180), "source rotated page")
                source[2].set_rotation(90)
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(280, 10, 320, 20),
                        "uri": "https://doi.org/10.1000/example",
                    }
                )
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(50, 10, 90, 20),
                        "uri": "mailto:contact@example.org?subject=paper",
                    }
                )
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(20, 30, 40, 40),
                        "page": 1,
                        "to": fitz.Point(30, 50),
                    }
                )
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(20, 150, 40, 160),
                        "page": 2,
                        "to": fitz.Point(30, 50),
                    }
                )
                source[2].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(20, 20, 50, 30),
                        "uri": "https://example.test/rotated-source",
                    }
                )
                for uri, y in (
                    ("file:///tmp/unsafe.pdf", 50),
                    ("http://[", 70),
                    ("javascript:alert(1)", 90),
                    ("mailto:not-an-address", 110),
                    ("mailto:person%0d%0abcc@example.org", 130),
                ):
                    source[0].insert_link(
                        {
                            "kind": fitz.LINK_URI,
                            "from": fitz.Rect(20, y, 40, y + 10),
                            "uri": uri,
                        }
                    )
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTOR,
                        "from": fitz.Rect(20, 170, 40, 180),
                        "file": "external.pdf",
                        "page": 0,
                    }
                )
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_LAUNCH,
                        "from": fitz.Rect(20, 190, 40, 200),
                        "file": "/tmp/external.pdf",
                    }
                )
                source.save(source_path)

            with fitz.open() as mono:
                mono.new_page(width=280, height=400)
                mono.new_page(width=380, height=500)
                mono.new_page(width=220, height=450)
                mono[0].insert_text((20, 180), "mono page zero")
                mono[1].insert_text((20, 180), "mono page one")
                mono[2].insert_text((20, 180), "mono rotated page")
                mono[2].set_rotation(90)
                mono[0].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(-5, 20, 30, 30),
                        "uri": "http://crossmark.crossref.org/dialog",
                    }
                )
                mono[0].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(70, 20, 120, 30),
                        "uri": "mailto:editor@example.org",
                    }
                )
                mono[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(50, 40, 70, 50),
                        "page": 1,
                        "to": fitz.Point(30, 60),
                    }
                )
                mono[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(80, 60, 100, 70),
                        "page": 2,
                        "to": fitz.Point(30, 60),
                    }
                )
                mono[2].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(20, 20, 50, 30),
                        "uri": "https://example.test/rotated-mono",
                    }
                )
                mono.save(mono_path)

            with fitz.open(source_path) as source, fitz.open(mono_path) as mono:
                source_links = source[0].get_links()
                source_rotated_links = source[2].get_links()
                mono_rotated_links = mono[2].get_links()
                _compose(source, mono, dual_path)

            with fitz.open(dual_path) as dual:
                self.assertEqual(len(dual), 3)
                links = dual[0].get_links()
                rotated_page_links = dual[2].get_links()

        self.assertEqual(len(source_links), 11)
        self.assertEqual(len(source_rotated_links), 1)
        self.assertEqual(len(mono_rotated_links), 1)
        self.assertEqual(len(links), 8)
        uris = {link["uri"]: link for link in links if link["kind"] == fitz.LINK_URI}
        self.assertEqual(
            set(uris),
            {
                "https://doi.org/10.1000/example",
                "mailto:contact@example.org?subject=paper",
                "http://crossmark.crossref.org/dialog",
                "mailto:editor@example.org",
            },
        )
        self.assertEqual(
            tuple(uris["https://doi.org/10.1000/example"]["from"]),
            (280.0, 10.0, 300.0, 20.0),
        )
        self.assertEqual(
            tuple(uris["http://crossmark.crossref.org/dialog"]["from"]),
            (300.0, 20.0, 330.0, 30.0),
        )

        gotos = sorted(
            (link for link in links if link["kind"] == fitz.LINK_GOTO),
            key=lambda link: link["from"].x0,
        )
        self.assertEqual(len(gotos), 4)
        self.assertEqual([link["page"] for link in gotos], [1, 2, 1, 2])
        self.assertEqual(
            [round(link["to"].x, 2) for link in gotos], [30.0, 400.0, 450.0, 840.0]
        )
        self.assertEqual(
            {link["uri"] for link in rotated_page_links},
            {
                "https://example.test/rotated-source",
                "https://example.test/rotated-mono",
            },
        )

    def test_crop_rotation_centering_and_translated_first_map_display_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "source.pdf"
            mono_path = root / "mono.pdf"
            dual_path = root / "dual.pdf"

            with fitz.open() as source:
                source.new_page(width=300, height=400)
                source.new_page(width=200, height=300)
                source[0].insert_text((40, 120), "cropped source page")
                source[1].insert_text((40, 120), "rotated source page")
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(30, 50, 80, 70),
                        "uri": "https://example.test/cropped",
                    }
                )
                source[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(30, 80, 45, 95),
                        "page": 1,
                        "to": fitz.Point(35, 45),
                    }
                )
                source[0].set_cropbox(fitz.Rect(10, 20, 290, 380))
                source[1].set_rotation(90)
                source[1].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(20, 20, 50, 30),
                        "uri": "https://example.test/rotated-source",
                    }
                )
                source.save(source_path)

            with fitz.open() as mono:
                mono.new_page(width=250, height=500)
                mono.new_page(width=350, height=260)
                mono[0].insert_text((40, 120), "tall translated page")
                mono[1].insert_text((40, 120), "short translated page")
                mono[0].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(15, 10, 30, 20),
                        "uri": "https://example.test/tall-translation",
                    }
                )
                mono[0].insert_link(
                    {
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(50, 40, 65, 55),
                        "page": 1,
                        "to": fitz.Point(75, 90),
                    }
                )
                mono[1].insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(20, 20, 50, 30),
                        "uri": "https://example.test/short-translation",
                    }
                )
                mono.save(mono_path)

            with fitz.open(source_path) as source, fitz.open(mono_path) as mono:
                cropped = source[0].get_links()
                rotated = source[1].get_links()
                source_goto = next(
                    link for link in cropped if link["kind"] == fitz.LINK_GOTO
                )
                mono_goto = next(
                    link
                    for link in mono[0].get_links()
                    if link["kind"] == fitz.LINK_GOTO
                )
                _compose(
                    source,
                    mono,
                    dual_path,
                    translated_first=True,
                    center_vertically=True,
                )

            with fitz.open(dual_path) as dual:
                page_zero_links = dual[0].get_links()
                page_one_links = dual[1].get_links()

        self.assertEqual(tuple(cropped[0]["from"]), (20.0, 30.0, 70.0, 50.0))
        # The source page's public link coordinates are already in rotated view space.
        self.assertNotEqual(tuple(rotated[0]["from"]), (20.0, 20.0, 50.0, 30.0))
        page_zero_uris = {
            link["uri"]: link["from"]
            for link in page_zero_links
            if link["kind"] == fitz.LINK_URI
        }
        self.assertEqual(
            tuple(page_zero_uris["https://example.test/cropped"]),
            (270.0, 100.0, 320.0, 120.0),
        )
        self.assertEqual(
            tuple(page_zero_uris["https://example.test/tall-translation"]),
            (15.0, 10.0, 30.0, 20.0),
        )
        goto_links = [
            link for link in page_zero_links if link["kind"] == fitz.LINK_GOTO
        ]
        self.assertEqual(len(goto_links), 2)
        by_panel = sorted(goto_links, key=lambda link: link["from"].x0)
        self.assertEqual(tuple(by_panel[0]["to"]), tuple(mono_goto["to"]))
        self.assertEqual(
            tuple(by_panel[1]["to"]),
            (source_goto["to"].x + 350, source_goto["to"].y + 30),
        )
        page_one_uris = {
            link["uri"]: link["from"]
            for link in page_one_links
            if link["kind"] == fitz.LINK_URI
        }
        self.assertEqual(
            set(page_one_uris),
            {
                "https://example.test/rotated-source",
                "https://example.test/short-translation",
            },
        )
        rotated_anchor = fitz.Rect(rotated[0]["from"]) + (350, 30, 350, 30)
        self.assertEqual(
            tuple(page_one_uris["https://example.test/rotated-source"]),
            tuple(rotated_anchor),
        )
        self.assertEqual(
            tuple(page_one_uris["https://example.test/short-translation"]),
            (20.0, 20.0, 50.0, 30.0),
        )

    def test_malformed_source_link_list_does_not_abort_export(self):
        class BrokenLinksPage:
            def get_links(self):
                raise RuntimeError("malformed page annotations")

        with fitz.open() as target_doc:
            target = target_doc.new_page(width=300, height=400)
            _copy_panel_links(
                BrokenLinksPage(),
                target,
                target.rect,
                0,
                0,
                [],
            )
            self.assertEqual(target.get_links(), [])

    def test_alternating_import_keeps_cross_page_gotos_and_existing_appearance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "source.pdf"
            mono_path = root / "mono.pdf"
            legacy_path = root / "legacy-per-page.pdf"
            interleaved_path = root / "interleaved.pdf"

            for path, prefix, point_offset in (
                (source_path, "source", 0),
                (mono_path, "translated", 10),
            ):
                with fitz.open() as doc:
                    for index in range(3):
                        doc.new_page(
                            width=300 + index * 20,
                            height=400 + index * 10,
                        )
                    for index, page in enumerate(doc):
                        page.insert_text((20, 30), f"{prefix} page {index}")
                        page.add_text_annot(
                            fitz.Point(60, 80), f"{prefix} note {index}"
                        )
                        if index == 1:
                            annotation = page.add_rect_annot(
                                fitz.Rect(100, 110, 160, 135)
                            )
                            annotation.set_colors(stroke=(1, 0, 0))
                            annotation.update()
                        target_index = (index + 2) % 3
                        page.insert_link(
                            {
                                "kind": fitz.LINK_GOTO,
                                "from": fitz.Rect(20, 50, 45, 65),
                                "page": target_index,
                                "to": fitz.Point(70 + point_offset, 100 + index),
                            }
                        )
                        if index == 0:
                            page.insert_link(
                                {
                                    "kind": fitz.LINK_URI,
                                    "from": fitz.Rect(50, 50, 80, 65),
                                    "uri": f"https://example.test/{prefix}",
                                }
                            )
                    doc.save(path)

            with (
                fitz.open(source_path) as source,
                fitz.open(mono_path) as mono,
                fitz.open() as legacy,
                fitz.open() as interleaved,
            ):
                for index in range(len(source)):
                    legacy.insert_pdf(source, from_page=index, to_page=index)
                    legacy.insert_pdf(mono, from_page=index, to_page=index)
                insert_alternating_pdf_pages(source, mono, interleaved)
                legacy.save(legacy_path)
                interleaved.save(interleaved_path)

            with (
                fitz.open(legacy_path) as legacy,
                fitz.open(interleaved_path) as interleaved,
            ):
                self.assertEqual(len(interleaved), 6)
                expected_text = [
                    "source page 0",
                    "translated page 0",
                    "source page 1",
                    "translated page 1",
                    "source page 2",
                    "translated page 2",
                ]
                self.assertEqual(
                    [page.get_text().strip() for page in interleaved],
                    expected_text,
                )

                expected_targets = [4, 5, 0, 1, 2, 3]
                actual_targets = []
                for index, page in enumerate(interleaved):
                    links = page.get_links()
                    goto = [link for link in links if link["kind"] == fitz.LINK_GOTO]
                    self.assertEqual(len(goto), 1)
                    actual_targets.append(goto[0]["page"])
                    self.assertEqual(
                        tuple(goto[0]["to"]),
                        (70 + (10 if index % 2 else 0), 100 + index // 2),
                    )
                self.assertEqual(actual_targets, expected_targets)
                self.assertEqual(
                    {
                        link["uri"]
                        for link in interleaved[0].get_links()
                        if link["kind"] == fitz.LINK_URI
                    },
                    {"https://example.test/source"},
                )
                self.assertEqual(
                    {
                        link["uri"]
                        for link in interleaved[1].get_links()
                        if link["kind"] == fitz.LINK_URI
                    },
                    {"https://example.test/translated"},
                )

                for index, (old_page, new_page) in enumerate(zip(legacy, interleaved)):
                    self.assertEqual(tuple(old_page.rect), tuple(new_page.rect))
                    old_pixmap = old_page.get_pixmap(
                        matrix=fitz.Matrix(1.5, 1.5), alpha=False
                    )
                    new_pixmap = new_page.get_pixmap(
                        matrix=fitz.Matrix(1.5, 1.5), alpha=False
                    )
                    self.assertEqual(
                        (
                            old_pixmap.width,
                            old_pixmap.height,
                            old_pixmap.n,
                            old_pixmap.samples,
                        ),
                        (
                            new_pixmap.width,
                            new_pixmap.height,
                            new_pixmap.n,
                            new_pixmap.samples,
                        ),
                        f"page {index + 1} pixels differ",
                    )
                    old_annotations = [
                        (
                            annot.type[0],
                            tuple(round(x, 2) for x in annot.rect),
                            annot.info.get("content", ""),
                        )
                        for annot in (old_page.annots() or ())
                        if annot.type[0] != fitz.PDF_ANNOT_LINK
                    ]
                    new_annotations = [
                        (
                            annot.type[0],
                            tuple(round(x, 2) for x in annot.rect),
                            annot.info.get("content", ""),
                        )
                        for annot in (new_page.annots() or ())
                        if annot.type[0] != fitz.PDF_ANNOT_LINK
                    ]
                    self.assertEqual(
                        old_annotations,
                        new_annotations,
                        f"page {index + 1} annotations differ",
                    )

    def test_alternating_import_restores_rotated_native_link_geometry_and_destinations(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path, mono_path = root / "source.pdf", root / "mono.pdf"
            for path, rotations, named_destination in (
                (source_path, (90, 180), 0),
                (mono_path, (270, 0), 1),
            ):
                with fitz.open() as document:
                    for index, rotation in enumerate(rotations):
                        page = document.new_page(
                            width=320 + index * 40, height=420 + index * 30
                        )
                        page.set_cropbox(
                            fitz.Rect(
                                15 + index * 5,
                                20 + index * 5,
                                page.mediabox.width - 15 - index * 5,
                                page.mediabox.height - 25 - index * 5,
                            )
                        )
                        page.set_rotation(rotation)
                    for index, page in enumerate(document):
                        page.insert_link(
                            {
                                "kind": fitz.LINK_GOTO,
                                "from": fitz.Rect(
                                    40 + index * 5, 70, 65 + index * 5, 86
                                ),
                                "page": 1 - index,
                                "to": fitz.Point(95 + index * 7, 130 + index * 9),
                                "zoom": 1.25,
                            }
                        )
                        page.insert_link(
                            {
                                "kind": fitz.LINK_URI,
                                "from": fitz.Rect(
                                    100 + index * 5, 100, 130 + index * 5, 118
                                ),
                                "uri": f"https://example.test/{path.stem}/{index}",
                            }
                        )
                    document.save(path)
                with fitz.open(path) as document:
                    link = document[named_destination].get_links()[0]
                    _, raw_destination = document.xref_get_key(link["xref"], "A/D")
                    document.xref_set_key(link["xref"], "A", "null")
                    document.xref_set_key(link["xref"], "Dest", raw_destination)
                    destination_path = root / f"{path.stem}-dest.pdf"
                    document.save(destination_path)
                destination_path.replace(path)

            with (
                fitz.open(source_path) as source,
                fitz.open(mono_path) as mono,
                fitz.open() as uncorrected,
                fitz.open() as interleaved,
            ):
                uncorrected.insert_pdf(source, links=True, annots=True)
                uncorrected.insert_pdf(mono, links=True, annots=True)
                for index in range(len(source)):
                    uncorrected.move_page(len(source) + index, to=2 * index + 1)
                insert_alternating_pdf_pages(source, mono, interleaved)

                # This reproduces the importer's source-annotation drift before
                # the repair, including on both supported PyMuPDF versions.
                source_link = source[1].get_links()[1]
                imported_link = uncorrected[2].get_links()[1]
                source_rect = source.xref_get_key(source_link["xref"], "Rect")[1]
                imported_rect = uncorrected.xref_get_key(imported_link["xref"], "Rect")[
                    1
                ]
                self.assertNotEqual(source_rect, imported_rect)
                source_goto = source[0].get_links()[0]
                imported_goto = uncorrected[0].get_links()[0]
                source_destination = source.xref_get_key(source_goto["xref"], "A/D")[1]
                imported_destination = uncorrected.xref_get_key(
                    imported_goto["xref"], "A/D"
                )[1]
                expected_destination = source_destination.replace(
                    f"{source[source_goto['page']].xref} 0 R",
                    f"{uncorrected[2 * source_goto['page']].xref} 0 R",
                    1,
                )
                self.assertNotEqual(imported_destination, expected_destination)

                with fitz.open(
                    stream=uncorrected.tobytes(), filetype="pdf"
                ) as mismatched:
                    mismatched[0].set_cropbox(fitz.Rect(16, 20, 305, 395))
                    before = {
                        (page_index, link["kind"]): (
                            mismatched.xref_get_key(link["xref"], "Rect"),
                            mismatched.xref_get_key(link["xref"], "A/D"),
                            mismatched.xref_get_key(link["xref"], "Dest"),
                        )
                        for page_index in (0, 2)
                        for link in mismatched[page_index].get_links()
                        if page_index == 0 or link["kind"] == fitz.LINK_GOTO
                    }
                    restore_alternating_goto_positions(source, mono, mismatched)
                    for page_index in (0, 2):
                        for link in mismatched[page_index].get_links():
                            if page_index == 2 and link["kind"] != fitz.LINK_GOTO:
                                continue
                            self.assertEqual(
                                (
                                    mismatched.xref_get_key(link["xref"], "Rect"),
                                    mismatched.xref_get_key(link["xref"], "A/D"),
                                    mismatched.xref_get_key(link["xref"], "Dest"),
                                ),
                                before[(page_index, link["kind"])],
                            )

                for panel, document in enumerate((source, mono)):
                    for page_index, source_page in enumerate(document):
                        expected_links = source_page.get_links()
                        actual_links = interleaved[2 * page_index + panel].get_links()
                        self.assertEqual(len(actual_links), len(expected_links))
                        self.assertEqual(
                            [link["kind"] for link in actual_links],
                            [link["kind"] for link in expected_links],
                        )
                        for expected, actual in zip(expected_links, actual_links):
                            self.assertEqual(
                                tuple(actual["from"]), tuple(expected["from"])
                            )
                            self.assertEqual(
                                interleaved.xref_get_key(actual["xref"], "Rect"),
                                document.xref_get_key(expected["xref"], "Rect"),
                            )
                            if expected["kind"] == fitz.LINK_URI:
                                self.assertEqual(actual["uri"], expected["uri"])
                                continue

                            target_index = expected["page"]
                            target_page = 2 * target_index + panel
                            self.assertEqual(actual["page"], target_page)
                            self.assertEqual(tuple(actual["to"]), tuple(expected["to"]))
                            action_kind, action_name = document.xref_get_key(
                                expected["xref"], "A/S"
                            )
                            destination_key = (
                                "A/D"
                                if action_kind == "name" and action_name == "/GoTo"
                                else "Dest"
                            )
                            raw_destination = document.xref_get_key(
                                expected["xref"], destination_key
                            )[1]
                            source_target_xref = document[target_index].xref
                            output_target_xref = interleaved[target_page].xref
                            expected_destination = raw_destination.replace(
                                f"{source_target_xref} 0 R",
                                f"{output_target_xref} 0 R",
                                1,
                            )
                            self.assertEqual(
                                interleaved.xref_get_key(
                                    actual["xref"], destination_key
                                ),
                                ("array", expected_destination),
                            )


if __name__ == "__main__":
    unittest.main()
