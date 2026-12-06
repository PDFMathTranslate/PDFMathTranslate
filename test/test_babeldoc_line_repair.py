import unittest
from types import SimpleNamespace

from babeldoc.document_il import Box, PdfCharacter, VisualBbox
from babeldoc.document_il.il_version_1 import PdfLine, PdfParagraphComposition

from pdf2zh.babeldoc_line_repair import merge_adjacent_uppercase_word_fragments


class BabelDocLineRepairTests(unittest.TestCase):
    @staticmethod
    def _paragraph(text, *, x=0, y=10, font_id="bold", layout="title", xobj_id=0):
        style = SimpleNamespace(
            font_id=font_id,
            font_size=9,
            graphic_state=SimpleNamespace(fill_color="black"),
        )
        characters = []
        for index, character in enumerate(text):
            width = 1 if character == " " else 2
            left = x
            right = left + width
            box = Box(left, y, right, y + 8)
            characters.append(
                PdfCharacter(
                    char_unicode=character,
                    box=box,
                    visual_bbox=VisualBbox(box=box),
                    pdf_style=style,
                    xobj_id=xobj_id,
                )
            )
            x = right
        line = PdfLine(
            box=Box(0, y, x, y + 8),
            pdf_character=characters,
        )
        return SimpleNamespace(
            pdf_paragraph_composition=[PdfParagraphComposition(pdf_line=line)],
            layout_label=layout,
            vertical=False,
            xobj_id=xobj_id,
            box=line.box,
            unicode=text,
            first_line_indent=False,
        )

    def _repair(self, left, right, *, right_x=None, **right_options):
        left_paragraph = self._paragraph(left)
        if right_x is None:
            right_x = left_paragraph.box.x2
        right_paragraph = self._paragraph(right, x=right_x, **right_options)
        return merge_adjacent_uppercase_word_fragments(
            [left_paragraph, right_paragraph]
        )

    def test_merges_title_word_split_at_touching_glyphs(self):
        paragraphs = self._repair("THE CASE OF PARP INHIBITO", "RS (PARPI)")

        self.assertEqual(len(paragraphs), 1)
        merged = paragraphs[0]
        self.assertEqual(merged.unicode, "THE CASE OF PARP INHIBITORS (PARPI)")
        self.assertEqual(len(merged.pdf_paragraph_composition), 1)

    def test_specific_finder_repairs_paragraphs_after_native_processing(self):
        from pdf2zh.local_backends import _specific_layout_finder

        left = self._paragraph("THE CASE OF PARP INHIBITO")
        right = self._paragraph("RS (PARPI)", x=left.box.x2)

        class Finder:
            def process_page(self, page):
                page.pdf_paragraph = [left, right]
                return "processed"

            def get_layout(self, char, page):
                return None

        page = SimpleNamespace()
        result = _specific_layout_finder(Finder)().process_page(page)

        self.assertEqual(result, "processed")
        self.assertEqual(len(page.pdf_paragraph), 1)
        self.assertEqual(
            page.pdf_paragraph[0].unicode, "THE CASE OF PARP INHIBITORS (PARPI)"
        )

    def test_does_not_merge_a_real_word_gap(self):
        paragraphs = self._repair("THE CASE OF PARP INHIBITO", "RS (PARPI)", right_x=52)

        self.assertEqual(len(paragraphs), 2)

    def test_does_not_merge_different_style_or_baseline(self):
        styled = self._repair(
            "THE CASE OF PARP INHIBITO", "RS (PARPI)", font_id="regular"
        )
        raised = self._repair("THE CASE OF PARP INHIBITO", "RS (PARPI)", y=11)

        self.assertEqual(len(styled), 2)
        self.assertEqual(len(raised), 2)

    def test_does_not_merge_different_layout_or_xobject(self):
        different_layout = self._repair(
            "THE CASE OF PARP INHIBITO", "RS (PARPI)", layout="plain text"
        )
        different_xobject = self._repair(
            "THE CASE OF PARP INHIBITO", "RS (PARPI)", xobj_id=1
        )

        self.assertEqual(len(different_layout), 2)
        self.assertEqual(len(different_xobject), 2)

    def test_plain_text_to_title_role_merges_only_when_glyphs_touch(self):
        left = self._paragraph("THE CASE OF PARP INHIBITO", layout="plain text")
        right = self._paragraph("RS (PARPI)", x=left.box.x2, layout="title")
        touching = merge_adjacent_uppercase_word_fragments([left, right])

        self.assertEqual(len(touching), 1)
        self.assertEqual(touching[0].layout_label, "title")
        self.assertEqual(touching[0].unicode, "THE CASE OF PARP INHIBITORS (PARPI)")

        left = self._paragraph("THE CASE OF PARP INHIBITO", layout="plain text")
        right = self._paragraph("RS (PARPI)", x=left.box.x2 + 0.051, layout="title")
        almost_touching = merge_adjacent_uppercase_word_fragments([left, right])
        self.assertEqual(len(almost_touching), 2)

        left = self._paragraph("THE CASE OF PARP INHIBITO", layout="title")
        right = self._paragraph("RS (PARPI)", x=left.box.x2, layout="plain text")
        reversed_roles = merge_adjacent_uppercase_word_fragments([left, right])
        self.assertEqual(len(reversed_roles), 2)

    def test_does_not_merge_mixed_case_prose_or_multiline_paragraph(self):
        prose = self._repair("The CASE OF PARP INHIBITO", "RS (PARPI)")
        multiline = self._paragraph("THE CASE OF PARP INHIBITO")
        multiline.pdf_paragraph_composition.append(
            PdfParagraphComposition(
                pdf_line=PdfLine(box=Box(0, 20, 10, 28), pdf_character=[])
            )
        )
        suffix = self._paragraph("RS (PARPI)", x=multiline.box.x2)

        self.assertEqual(len(prose), 2)
        self.assertEqual(
            len(merge_adjacent_uppercase_word_fragments([multiline, suffix])), 2
        )


if __name__ == "__main__":
    unittest.main()
