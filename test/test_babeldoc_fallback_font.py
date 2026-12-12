import unittest
from types import SimpleNamespace

from pdf2zh.local_backends import (
    _centered_caption_typesetting,
    _coverage_aware_font_lookup,
)


class FallbackFontTest(unittest.TestCase):
    def test_only_registered_fallback_with_matching_weight_and_glyph(self):
        regular = SimpleNamespace(
            is_bold=False, has_glyph=lambda code: code == ord("Ł")
        )
        bold = SimpleNamespace(is_bold=True, has_glyph=lambda code: code == ord("ı"))
        primary = object()
        mapper = SimpleNamespace(
            map_in_type=lambda *args: primary if args[4] == "K" else None,
            type2font={"fallback": [regular, bold]},
        )
        recovered = set()
        lookup = _coverage_aware_font_lookup(mapper, recovered)
        self.assertIs(lookup(False, False, False, True, "K", "normal"), primary)
        self.assertIsNone(lookup(False, False, False, True, "Ł", "normal"))
        self.assertIs(lookup(False, False, False, True, "Ł", "fallback"), regular)
        self.assertIs(lookup(True, False, False, True, "ı", "fallback"), bold)
        self.assertIsNone(lookup(False, False, False, True, "ı", "fallback"))
        self.assertIsNone(lookup(False, False, False, True, "Ω", "fallback"))
        self.assertEqual(recovered, {("Ł", id(regular)), ("ı", id(bold))})

    def test_long_restored_column_uses_largest_leading_that_still_fits(self):
        class Engine:
            def _layout_typesetting_units(self, units, box, scale, spacing, para):
                unit = SimpleNamespace(height=10, box=SimpleNamespace(y=18))
                return [
                    unit,
                    SimpleNamespace(box=SimpleNamespace(y=18), spacing=spacing),
                ], spacing <= 1.455

        engine = _centered_caption_typesetting(Engine)()
        bounds = SimpleNamespace(y=0, y2=600)
        paragraph = SimpleNamespace(_pdfmath_recovered_glyph=True)
        placed, fits = engine._layout_typesetting_units([], bounds, 1, 1.4, paragraph)
        self.assertTrue(fits)
        self.assertAlmostEqual(placed[-1].spacing, 1.455, delta=0.004)
        paragraph._pdfmath_recovered_glyph = False
        placed, _ = engine._layout_typesetting_units([], bounds, 1, 1.4, paragraph)
        self.assertEqual(placed[-1].spacing, 1.4)
