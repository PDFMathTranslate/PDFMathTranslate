"""Bind non-ASCII PDF text operators to their original glyph coordinates."""

from io import BytesIO

import fitz
import pikepdf

from pdf2zh.retain_text_cleanup import _glyph_key
from pdf2zh.retain_text_trace import trace_root_text_shows


def test_repeated_cid_text_has_a_distinct_trace_for_each_operator():
    with fitz.open() as source:
        page = source.new_page()
        page.insert_text((40, 70), "地枫皮", fontname="china-s", fontsize=12)
        page.insert_text((40, 95), "地枫皮", fontname="china-s", fontsize=12)
        with pikepdf.open(BytesIO(source.tobytes())) as pdf:
            operations = [
                list(pikepdf.parse_content_stream(stream))
                for stream in pdf.pages[0].Contents
            ]
            shows = trace_root_text_shows(pdf, 0, operations, page, _glyph_key)

        assert len(shows) == 2
        first, second = shows.values()
        assert first.text == second.text == "地枫皮"
        assert first.bbox[1] + 25 == second.bbox[1]
        assert first.glyphs != second.glyphs


def test_binds_text_inside_a_once_invoked_direct_form():
    from pdf2zh.retain_text_forms import bound_text_forms

    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page()
        font = pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
        )
        form = pdf.make_stream(
            b"BT /F0 12 Tf 1 0 0 1 40 100 Tm (Native caption) Tj ET",
            d=pikepdf.Dictionary(
                Type=pikepdf.Name.XObject,
                Subtype=pikepdf.Name.Form,
                BBox=pikepdf.Array([0, 0, 200, 200]),
                Resources=pikepdf.Dictionary(Font=pikepdf.Dictionary(F0=font)),
            ),
        )
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Caption=form))
        page.Contents = pdf.make_stream(b"q /Caption Do Q")
        buffer = BytesIO()
        pdf.save(buffer)

        operations = [list(pikepdf.parse_content_stream(page.Contents))]
        forms = bound_text_forms(page, page, operations)
        assert list(forms) == ["/Caption"]
        form_ops = {
            name: list(pikepdf.parse_content_stream(stream))
            for name, stream in forms.items()
        }
        with fitz.open(stream=buffer.getvalue()) as source:
            shows = trace_root_text_shows(
                pdf, 0, operations, source[0], _glyph_key, form_ops=form_ops
            )

        assert list(shows) == [("/Caption", 3)]
        assert shows["/Caption", 3].text == "Native caption"

        repeated = pdf.make_stream(b"/Caption Do /Caption Do")
        assert not bound_text_forms(
            page, page, [list(pikepdf.parse_content_stream(repeated))]
        )
