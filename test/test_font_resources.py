from unittest.mock import Mock, patch

import pymupdf
import pytest

from pdf2zh.doclayout import YoloResult
from pdf2zh.high_level import translate_stream


@pytest.mark.parametrize("names", [("noto", "tiro"), ("noto", "noto_", "tiro", "Times-Roman")])
def test_existing_font_names_do_not_corrupt_translated_text(tmp_path, names):
    source = pymupdf.open()
    page = source.new_page()
    for name in names:
        page.insert_font(fontname=name, fontbuffer=pymupdf.Font("helv").buffer)
    page.insert_text((40, 60), "Original text", fontname="noto")
    font_path = tmp_path / "chinese.ttf"
    font_path.write_bytes(pymupdf.Font("china-s").buffer)
    model = Mock()
    model.predict.return_value = [YoloResult([], {})]
    with (
        patch("pdf2zh.high_level.download_remote_fonts", return_value=str(font_path)),
        patch("pdf2zh.translator.GoogleTranslator.translate", return_value="中文 ABC"),
    ):
        translated, _ = translate_stream(
            source.tobytes(),
            lang_in="en",
            lang_out="zh-cn",
            service="google",
            thread=1,
            model=model,
        )
    with pymupdf.open(stream=translated, filetype="pdf") as result:
        assert " ".join(result[0].get_text().split()) == "中文 ABC"
