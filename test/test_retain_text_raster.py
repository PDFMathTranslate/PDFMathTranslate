import unittest

import fitz

from pdf2zh.retain_text_raster import _white_mask_edge_only


def _pixmap(gray):
    samples = bytes(channel for value in gray for channel in (value,) * 3)
    return fitz.Pixmap(fitz.csRGB, 3, 3, samples, False)


class TestRetainTextRaster(unittest.TestCase):
    def test_only_whitening_from_near_white_at_a_mask_edge_is_allowed(self):
        white = _pixmap([255] * 9)
        faded = _pixmap([255, 249, 255, 255, 255, 255, 255, 255, 255])
        dark = _pixmap([255, 248, 255, 255, 255, 255, 255, 255, 255])
        on_edge = [fitz.Rect(0, 0.25, 3, 3)]
        off_edge = [fitz.Rect(0, 1.25, 3, 3)]

        self.assertTrue(_white_mask_edge_only(faded, white, on_edge))
        self.assertFalse(_white_mask_edge_only(faded, white, off_edge))
        self.assertFalse(_white_mask_edge_only(dark, white, on_edge))
        self.assertFalse(_white_mask_edge_only(white, faded, on_edge))

    def test_composited_foreground_on_mask_edge_scales_allowed_whitening(self):
        on_edge = [fitz.Rect(0, 0.25, 3, 3)]
        off_edge = [fitz.Rect(0, 1.25, 3, 3)]

        before_valid = _pixmap([255, 134, 174, 233, 255, 255, 255, 255, 255])
        after_valid = _pixmap([255, 135, 175, 235, 255, 255, 255, 255, 255])
        self.assertTrue(_white_mask_edge_only(before_valid, after_valid, on_edge))

        # Off-edge should be rejected even for small delta
        before_off = _pixmap([255, 134, 255, 255, 255, 255, 255, 255, 255])
        after_off = _pixmap([255, 135, 255, 255, 255, 255, 255, 255, 255])
        self.assertFalse(_white_mask_edge_only(before_off, after_off, off_edge))

        # (130 -> 135): delta 5 > ceil(6 * 135 / 255) = 4 -> rejected
        too_much_mid = _pixmap([255, 130, 255, 255, 255, 255, 255, 255, 255])
        target_mid = _pixmap([255, 135, 255, 255, 255, 255, 255, 255, 255])
        self.assertFalse(_white_mask_edge_only(too_much_mid, target_mid, on_edge))

        # (38 -> 40): delta 2 > ceil(6 * 40 / 255) = 1 -> rejected
        too_much_dark = _pixmap([255, 38, 255, 255, 255, 255, 255, 255, 255])
        target_dark = _pixmap([255, 40, 255, 255, 255, 255, 255, 255, 255])
        self.assertFalse(_white_mask_edge_only(too_much_dark, target_dark, on_edge))

        # Darkening (135 -> 134) -> rejected
        self.assertFalse(_white_mask_edge_only(after_off, before_off, on_edge))


if __name__ == "__main__":
    unittest.main()
