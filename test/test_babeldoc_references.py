import unittest
from types import SimpleNamespace

from babeldoc.document_il import Box

from pdf2zh.babeldoc_references import (
    ReferenceEntry,
    _segments,
    _layout_entry,
    _unchanged_entry,
    _source_type,
    reference_entries,
    typeset_references,
)


class ReferenceEntriesTest(unittest.TestCase):
    @staticmethod
    def units(text):
        return [SimpleNamespace(unicode=c, try_get_unicode=lambda c=c: c) for c in text]

    def test_source_requires_consecutive_labels_and_hanging_indent(self):
        def line(parts, y):
            chars = [
                SimpleNamespace(
                    char_unicode=c, box=Box(x + i, y, x + i + 1, y + 8), vertical=False
                )
                for x, text in parts
                for i, c in enumerate(text)
            ]
            return SimpleNamespace(pdf_line=SimpleNamespace(pdf_character=chars))

        rows = [
            line([(10, "1"), (20, "A. First")], 90),
            line([(20, "Journal")], 80),
            line([(10, "2"), (20, "B. Second")], 70),
            line([(10, "3"), (20, "C. Third")], 60),
        ]
        paragraph = SimpleNamespace(pdf_paragraph_composition=rows)
        entries = reference_entries(paragraph)
        self.assertEqual([e.number for e in entries], ["1", "2", "3"])
        self.assertEqual(entries[0].baselines, [90, 80])
        rows[-1] = line([(10, "4"), (20, "C. Third")], 60)
        self.assertIsNone(reference_entries(paragraph))
        rows[-1] = line([(10, "3"), (20, "C. Third")], 60)
        rows[1] = line([(10, "Journal")], 80)
        self.assertIsNone(reference_entries(paragraph))

    def test_missing_label_requires_unique_verified_author_at_boundary(self):
        entries = [
            ReferenceEntry("1", "A", [], 20),
            ReferenceEntry("2", "B", [], 20, "BSecondLongsurna"),
        ]
        self.assertIsNotNone(
            _segments(entries, self.units("1 A. First. B. Second Longsurname."))
        )
        for text in (
            "1 A. First B. Second Longsurname.",
            "1 A. First. B. Another.",
            "1 A. First. B. Second Longsurname. B. Second Longsurname.",
        ):
            self.assertIsNone(_segments(entries, self.units(text)))

    def test_out_of_order_or_repeated_label_leaves_paragraph_untouched(self):
        entries = [ReferenceEntry("1", "A", [], 20), ReferenceEntry("2", "B", [], 20)]
        paragraph = SimpleNamespace(pdf_paragraph_composition=["original"])
        for text in (
            "2 B. Second. 1 A. First.",
            "1 A. First. 2 B. Second. 2 B. Duplicate.",
        ):
            self.assertFalse(
                typeset_references(None, paragraph, None, self.units(text), entries)
            )
            self.assertEqual(paragraph.pdf_paragraph_composition, ["original"])

    def test_native_entry_respects_word_boundaries_and_pdf_font_resources(self):
        style = SimpleNamespace(font_size=8)
        row = [
            SimpleNamespace(
                char_unicode=c,
                box=Box(i, 20, i + 1, 28),
                pdf_character_id=i,
                pdf_style=style,
                xobj_id=0,
            )
            for i, c in enumerate("A. New Town")
        ]
        entry = ReferenceEntry("1", "A", [], 0, source_rows=[row], baselines=[20])

        def units(text, resource=0):
            return [SimpleNamespace(unicode=c, xobj_id=resource) for c in text]

        glyphs = _unchanged_entry(entry, units("A.New Town"))
        self.assertEqual("".join(g.char_unicode for g in glyphs), "A.NewTown")
        self.assertIsNone(_unchanged_entry(entry, units("A. NewTown")))
        self.assertIsNone(_unchanged_entry(entry, units("A. New Town", 1)))
        row[-1].pdf_character_id = None
        self.assertIsNone(_unchanged_entry(entry, units("A. New Town")))

    def test_shared_glyphs_must_match_scope_and_native_baseline(self):
        style = SimpleNamespace(font_size=8)
        row = [
            SimpleNamespace(
                char_unicode=c,
                box=Box(i, 20, i + 1, 28),
                pdf_character_id=i,
                pdf_style=style,
                xobj_id=0,
            )
            for i, c in enumerate("Journal")
        ]
        row[-1].box.y += 3
        entry = ReferenceEntry("1", "J", [], 0, source_rows=[row], baselines=[20])
        units = [
            SimpleNamespace(unicode=c, is_space=False, xobj_id=int(i == 1))
            for i, c in enumerate("Journal译")
        ]
        mapped = _source_type(entry, units)
        self.assertIs(mapped[0].char, row[0])
        for index in (1, 6, 7):
            self.assertIs(mapped[index], units[index])

    def test_narrow_word_space_keeps_visible_font_size_and_leaves_input_intact(self):
        calls = []

        def layout(units, box, scale, leading, para, **kwargs):
            calls.append(([u.font_size for u in units], scale))
            if units[1].font_size > 7.3 or scale != 1:
                return [], False
            result = []
            for u in units:
                char = SimpleNamespace(box=Box(0, 10, 1, 18), size=u.font_size)
                result.append(
                    SimpleNamespace(box=char.box, y=10, render=lambda c=char: [c])
                )
            return result, True

        engine = SimpleNamespace(_layout_typesetting_units=layout)
        units = [
            SimpleNamespace(unicode=c, is_space=c == " ", font_size=8) for c in "A B"
        ]
        ret = _layout_entry(
            engine,
            SimpleNamespace(box=Box(0, 0, 10, 30)),
            ReferenceEntry("1", "A", [], 0, baselines=[20]),
            units,
        )
        self.assertEqual([c.size for c in ret], [8, 7.2, 8])
        self.assertEqual([c.box.y for c in ret], [20, 20, 20])
        self.assertEqual([u.font_size for u in units], [8, 8, 8])
        self.assertEqual(calls[0], ([8, 8, 8], 1))
