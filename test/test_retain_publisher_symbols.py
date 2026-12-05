import unittest
from unittest.mock import patch

from pdf2zh.retain_publisher_symbols import attested_symbol_fonts, translation_block


class _Page:
    def __init__(self, resources):
        self.resources = resources

    def get_fonts(self, *, full):
        assert full is True
        return self.resources


class _Document:
    def __init__(
        self,
        pages,
        *,
        encoding=("name", "/WinAnsiEncoding"),
        to_unicode=("null", "null"),
    ):
        self.pages = pages
        self.encoding = encoding
        self.to_unicode = to_unicode

    @property
    def page_count(self):
        return len(self.pages)

    def __getitem__(self, page_index):
        return _Page(self.pages[page_index])

    def extract_font(self, xref):
        assert xref == 2
        return "OIJLMC+AdvPi1", "cff", "Type1", b"publisher-font-program"

    def xref_get_key(self, xref, key):
        assert xref == 2
        return self.encoding if key == "Encoding" else self.to_unicode


class RetainPublisherSymbolsTests(unittest.TestCase):
    def setUp(self):
        self.resource = (
            2,
            "cff",
            "Type1",
            "OIJLMC+AdvPi1",
            "T1_0",
            "WinAnsiEncoding",
            0,
        )

    def _document(
        self,
        pages=None,
        *,
        encoding=("name", "/WinAnsiEncoding"),
        to_unicode=("null", "null"),
    ):
        return _Document(
            pages if pages is not None else [[self.resource]],
            encoding=encoding,
            to_unicode=to_unicode,
        )

    def _with_matching_font_digest(self):
        return patch(
            "pdf2zh.retain_publisher_symbols._embedded_font_digest",
            return_value="0b595388b15bcd1e3237b34887069d9848e4f5b63b56bee5442dcea61b6ebac4",
        )

    def test_verified_symbol_font_maps_only_its_translation_spans(self):
        span = {"font": "AdvPi1", "text": "mabp4", "bbox": [1, 2, 3, 4]}
        ordinary_span = {"font": "AdvOT-Regular", "text": "mabp4"}
        block = {"lines": [{"spans": [span, ordinary_span]}], "bbox": [0, 0, 8, 8]}

        with self._with_matching_font_digest():
            fonts = attested_symbol_fonts(self._document())
        translated = translation_block(block, fonts)

        self.assertEqual(translated["lines"][0]["spans"][0]["text"], "μαβπ>")
        self.assertEqual(translated["lines"][0]["spans"][1], ordinary_span)
        self.assertEqual(block["lines"][0]["spans"][0], span)
        self.assertIsNot(translated, block)

    def test_font_name_alone_does_not_authorize_repair(self):
        with self._with_matching_font_digest():
            other_program = (
                3,
                "cff",
                "Type1",
                "ABCDEF+AdvPi1",
                "T1_1",
                "WinAnsiEncoding",
                0,
            )
            ambiguous = self._document([[self.resource, other_program]])
            self.assertEqual(attested_symbol_fonts(ambiguous), {})

        with self.subTest(condition="wrong embedded digest"):
            with patch(
                "pdf2zh.retain_publisher_symbols._embedded_font_digest",
                return_value="0" * 64,
            ):
                self.assertEqual(attested_symbol_fonts(self._document()), {})
        with self.subTest(condition="wrong PDF encoding"):
            with self._with_matching_font_digest():
                self.assertEqual(
                    attested_symbol_fonts(
                        self._document(encoding=("name", "/StandardEncoding"))
                    ),
                    {},
                )
        with self.subTest(condition="ToUnicode present"):
            with self._with_matching_font_digest():
                self.assertEqual(
                    attested_symbol_fonts(self._document(to_unicode=("xref", "5 0 R"))),
                    {},
                )

    def test_multiple_same_name_font_programs_disable_mapping(self):
        second = (3, "cff", "Type1", "ABCDEF+AdvPi1", "T1_1", "WinAnsiEncoding", 0)
        with self._with_matching_font_digest():
            self.assertEqual(
                attested_symbol_fonts(self._document([[self.resource], [second]])), {}
            )

    def test_unverified_block_is_returned_without_copy(self):
        block = {"lines": [{"spans": [{"font": "AdvPi1", "text": "m"}]}]}
        self.assertIs(translation_block(block, {}), block)


if __name__ == "__main__":
    unittest.main()
