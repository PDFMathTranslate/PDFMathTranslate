from pathlib import Path
from types import SimpleNamespace
from threading import Event, Timer
import asyncio
from contextlib import nullcontext
import unittest
from unittest.mock import patch, MagicMock
from babeldoc.document_il import Box

from pdf2zh.babeldoc_formula import equation_spans
from pdf2zh.local_backends import (
    _page_graphics_state_creator,
    _publication_identifier_rectangles,
    _orcid_byline_rectangles,
    _orcid_from_uri,
    babeldoc_no_watermark_options,
    babeldoc_layout_compatibility,
    _install_hy_mt2_babeldoc_sentence_chunking,
    _specific_layout_finder,
    _unicode_space_parser,
    translate_babeldoc,
)
from pdf2zh.babeldoc_running_header import (
    RunningHeaderSlot,
    capture_repeated_header_characters,
    expand_repeated_header_lines,
    repeated_running_header_slots,
)


class BabelDOCCompatibilityTests(unittest.TestCase):
    def test_glyph_color_space_survives_page_stream_boundaries(self):
        from babeldoc.document_il.frontend.il_creater import ILCreater

        creator = _page_graphics_state_creator(ILCreater)(
            SimpleNamespace(doc_layout_model=None)
        )
        creator.on_page_start()
        creator.on_passthrough_per_char("cs", ["/CS1"])
        creator.on_new_stream()
        creator.on_passthrough_per_char("scn", [0, 0, 0])
        page_style = [("cs", "/CS1"), ("scn", "0 0 0")]
        self.assertEqual(creator.passthrough_per_char_instruction, page_style)

        form_id = creator.on_xobj_begin((0, 0, 50, 50), 5)
        creator.on_new_stream()
        self.assertEqual(creator.passthrough_per_char_instruction, [])
        creator.on_passthrough_per_char("g", [1])
        creator.on_xobj_end(form_id, "")
        self.assertEqual(creator.passthrough_per_char_instruction, page_style)
        creator.on_page_start()
        self.assertEqual(creator.passthrough_per_char_instruction, [])

    def test_compact_equation_protection_keeps_variables_and_adjacent_superscript(self):
        def glyphs(text, raised=None):
            return [
                SimpleNamespace(
                    char_unicode=value,
                    vertical=False,
                    xobj_id=0,
                    pdf_style=SimpleNamespace(
                        font_id="TextFont", font_size=6.5 if i == raised else 10
                    ),
                    box=Box(i * 5, 3.5 if i == raised else 0, i * 5 + 4, 10),
                )
                for i, value in enumerate(text)
            ]

        text = "The relation f(x) = x 2 describes the result."
        letters = glyphs(text, text.index("2"))
        start, end = next(equation_spans(letters))
        self.assertEqual(text[start:end], "f(x) = x 2")
        self.assertEqual(text[:start], "The relation ")
        self.assertEqual(text[end:], " describes the result.")
        for other in ("x = 2", "f(x)", "of(x) = x", "f(x) = x2", "f(x) = x + y"):
            with self.subTest(other=other):
                self.assertEqual(list(equation_spans(glyphs(other))), [])

    def test_rotation_work_keeps_scan_detection_on_hidden_ocr(self):
        import tempfile

        import fitz

        from pdf2zh.babeldoc_rotation import (
            babeldoc_rotation_work,
            rotation_scanned_page_detector,
        )

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rotated.pdf"
            with fitz.open() as document:
                for render_mode in (0, 3):
                    page = document.new_page(width=420, height=620)
                    page.set_rotation(90)
                    point = fitz.Point(35, 65) * page.derotation_matrix
                    page.set_rotation(0)
                    page.insert_text(
                        point,
                        "This is a long upright line for page direction detection.",
                        rotate=90,
                        render_mode=render_mode,
                    )
                    page.set_rotation(90)
                document.save(source)

            class OriginalDetector:
                @staticmethod
                def detect_page_is_scanned(page, pdf):
                    return True

            with babeldoc_rotation_work(source) as rotation:
                self.assertEqual(rotation.pages, {0})
                with fitz.open(rotation.input_file) as working:
                    self.assertEqual([page.rotation for page in working], [0, 90])
                    detector = rotation_scanned_page_detector(
                        OriginalDetector, rotation.pages
                    )
                    self.assertFalse(
                        detector.detect_page_is_scanned(
                            SimpleNamespace(page_number=0), working
                        )
                    )
                    self.assertTrue(
                        detector.detect_page_is_scanned(
                            SimpleNamespace(page_number=1), working
                        )
                    )
                path = rotation.input_file
            self.assertFalse(path.exists())
            with babeldoc_rotation_work(source, pages=[1]) as rotation:
                self.assertIsNone(rotation)

    def _chunked_hy_mt2_translator(self, library=None):
        import re
        from pdf2zh.term_library import (
            Term,
            TermLibrary,
            builtin_library,
            configure_translator,
        )

        class Translator:
            def __init__(self):
                self.model = "hymt2:test"
                self.cache = {}
                self.requests = []
                self.model_calls = []
                self.fail_marker = True
                self.fail_whole_marker = False
                self.fail_runtime = False
                self.cache_parameters = []

            def add_cache_impact_parameters(self, key, value):
                self.cache_parameters.append((key, value))

            def do_translate(self, text):
                self.model_calls.append(text)
                if self.fail_runtime and "NETWORK_FAILURE" in text:
                    raise RuntimeError("provider unavailable")
                if self.fail_whole_marker and len(text) > 650:
                    return "片段翻译"
                if self.fail_marker and "DROP_MARKER" in text:
                    return "片段翻译"
                return "片段翻译 " + " ".join(re.findall(r"\{v\d+\}", text))

            def translate(self, text, ignore_cache=False):
                self.requests.append((text, ignore_cache))
                if not ignore_cache and text in self.cache:
                    return self.cache[text]
                result = self.do_translate(text)
                if not ignore_cache:
                    self.cache[text] = result
                return result

        translator = Translator()
        library = library or TermLibrary((Term("gene expression", "基因表达"),))
        configure_translator(translator, library, "en", "zh")
        _install_hy_mt2_babeldoc_sentence_chunking(translator)
        return translator

    @staticmethod
    def _long_marker_paragraph():
        sentences = []
        for index in range(20):
            lead = "DROP_MARKER " if index == 10 else ""
            sentences.append(
                f"{lead}Sentence {index} discusses gene expression in cells and preserves "
                f"the scientific context with additional words for safe chunking {{v{index + 1}}}."
            )
        return " ".join(sentences)

    def _specific_finder(self, protected_links=None, protected_author_lines=None):
        from babeldoc.document_il.midend.paragraph_finder import ParagraphFinder

        return _specific_layout_finder(
            ParagraphFinder,
            protected_links,
            protected_author_lines=protected_author_lines,
        )(None)

    def _options(self, model):
        seen = {}

        def config(**kwargs):
            seen.update(kwargs)
            return SimpleNamespace()

        async def events(_):
            yield {
                "type": "finish",
                "translate_result": SimpleNamespace(
                    mono_pdf_path=Path("mono.pdf"), dual_pdf_path=Path("dual.pdf")
                ),
            }

        translator = MagicMock(
            return_value=SimpleNamespace(
                model=model,
                add_cache_impact_parameters=lambda *a: None,
                do_translate=lambda text: text,
                translate=lambda text, ignore_cache=False: text,
            )
        )
        with (
            patch(
                "pdf2zh.local_backends._publication_identifier_rectangles",
                return_value={},
            ),
            patch(
                "pdf2zh.babeldoc_rotation.babeldoc_rotation_work",
                return_value=nullcontext(None),
            ),
            patch("pdf2zh.local_backends._orcid_byline_rectangles", return_value={}),
            patch(
                "pdf2zh.local_backends.repeated_running_header_slots", return_value={}
            ),
            patch("babeldoc.high_level.init"),
            patch("babeldoc.high_level.async_translate", events),
            patch("babeldoc.translation_config.TranslationConfig", config),
            patch("babeldoc.docvision.doclayout.OnnxModel.load_available"),
        ):
            translate_babeldoc(
                "source.pdf", "out", translator, envs={}, lang_in="en", lang_out="zh"
            )
        return seen

    def test_hy_mt2_alias_uses_plain_paragraphs_to_avoid_tag_corruption(self):
        self.assertTrue(
            self._options("pdfmathtranslate-hymt2-fast:latest")[
                "disable_rich_text_translate"
            ]
        )

    def test_other_models_keep_rich_text_support(self):
        self.assertFalse(self._options("other-model")["disable_rich_text_translate"])

    def test_babeldoc_uses_supported_no_watermark_mode(self):
        from babeldoc.translation_config import WatermarkOutputMode

        self.assertEqual(
            self._options("other-model")["watermark_output_mode"],
            WatermarkOutputMode.NoWatermark,
        )

    def test_legacy_babeldoc_without_watermark_mode_keeps_default_options(self):
        import builtins

        original_import = builtins.__import__

        def import_without_watermark_mode(
            name, globals=None, locals=None, fromlist=(), level=0
        ):
            if (
                name == "babeldoc.translation_config"
                and "WatermarkOutputMode" in fromlist
            ):
                raise ImportError("legacy BabelDOC")
            return original_import(name, globals, locals, fromlist, level)

        with patch("builtins.__import__", side_effect=import_without_watermark_mode):
            self.assertEqual(babeldoc_no_watermark_options(), {})

    def test_long_hy_mt2_paragraph_fallback_is_local_and_uncached(self):
        import re
        from collections import Counter
        from pdf2zh.retain_quality import sentence_chunks

        translator = self._chunked_hy_mt2_translator()
        source = self._long_marker_paragraph()
        chunks = sentence_chunks(source, limit=420, hard_limit=650)
        failed_chunk = next(chunk for chunk in chunks if "DROP_MARKER" in chunk)
        translated = translator.translate(source)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(
            Counter(re.findall(r"\{v\d+\}", source)),
            Counter(re.findall(r"\{v\d+\}", translated)),
        )
        self.assertIn(failed_chunk, translated)
        self.assertEqual(translated.count("片段翻译"), len(chunks) - 1)
        self.assertNotIn(failed_chunk, translator.cache)
        self.assertEqual(set(translator.cache), set(chunks) - {failed_chunk})
        self.assertIn(
            ("babeldoc_sentence_chunking", "v4:inline-codes-and-citation-boundaries"),
            translator.cache_parameters,
        )

        translator.fail_marker = False
        retried = translator.translate(source)
        self.assertNotIn(failed_chunk, retried)
        self.assertIn(failed_chunk, translator.cache)
        self.assertEqual(len(translator.model_calls), len(chunks) + 2)

    def test_medium_caption_retries_protected_markers_in_sentence_chunks(self):
        from collections import Counter
        from pdf2zh.retain_quality import sentence_chunks
        from pdf2zh.term_library import TOKEN, builtin_library

        translator = self._chunked_hy_mt2_translator(library=builtin_library())
        translator.fail_marker = False
        translator.fail_whole_marker = True
        source = (
            "Fig. 1 {v37} A fictional display of drug resistance measurements. "
            "The horizontal axis shows one sample label per group, and the vertical axis shows a "
            "normalized reading calculated from a made-up dataset stored by the test harness. "
            "The solid bars describe the morning measurements, whereas the open bars describe the "
            "afternoon measurements for an intentionally different distribution of sample values. "
            "Each narrow marker points to a group whose response is used to compare the position of "
            "labels after the chart is exported, and every legend entry uses the same line height. "
            "The notes under the chart explain the plotting convention and are long enough to need "
            "several translation requests when the first attempt drops the original marker."
        )
        chunks = sentence_chunks(source, limit=420, hard_limit=650)
        self.assertGreater(len(source), 650)
        self.assertLessEqual(len(source), 900)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(Counter(TOKEN.findall(source)), Counter({"{v37}": 1}))

        translated = translator.translate(source)

        self.assertEqual(
            Counter(TOKEN.findall(source)), Counter(TOKEN.findall(translated))
        )
        self.assertIn("耐药性", translated)
        self.assertEqual(
            Counter(TOKEN.findall(translator.model_calls[0])),
            Counter({"{v1}": 1, "{v37}": 1}),
        )
        self.assertEqual(translator.requests[0], (source, False))
        self.assertEqual([request for request, _ in translator.requests[1:]], chunks)
        self.assertNotIn(source, translator.cache)
        self.assertEqual(set(translator.cache), set(chunks))
        self.assertEqual(len(translator.model_calls), len(chunks) + 1)
        for chunk in chunks:
            with self.subTest(chunk_length=len(chunk)):
                self.assertEqual(
                    Counter(TOKEN.findall(chunk)),
                    Counter(TOKEN.findall(translator.cache[chunk])),
                )

    def test_marker_joined_to_word_retries_with_attested_numbers(self):
        from pdf2zh.retain_quality import check_translation
        from pdf2zh.term_library import ProtectedTokenError

        source = (
            "We trained a 4-layer model with {v1}on {v2}about 40K training sentences."
        )
        good = "我们在 {v2} 使用 {v1} 训练了四层模型，约有4万条训练句子。"
        for target, valid in [
            (good, True),
            (good.replace("4万", "40万"), False),
            (good.replace("{v2}", "{v1}"), False),
        ]:
            with self.subTest(target=target):
                translator = SimpleNamespace(
                    lang_out="zh",
                    add_cache_impact_parameters=lambda *_: None,
                    do_translate=lambda text: (
                        target if "{v1} on" in text else "缺少标记"
                    ),
                )
                translator.translate = (
                    lambda text, ignore_cache=False: translator.do_translate(text)
                )
                _install_hy_mt2_babeldoc_sentence_chunking(translator)
                if valid:
                    self.assertEqual(translator.translate(source), good)
                else:
                    with self.assertRaises(ProtectedTokenError):
                        translator.translate(source)
        self.assertTrue(
            check_translation("Samples were cooled to 40K.", "样品冷却到4万。")[0]
        )
        self.assertFalse(check_translation("17M tokens", "1700万词元")[0])

    def test_marked_name_retry_requires_exact_terms_and_numbers(self):
        from pdf2zh.term_library import ProtectedTokenError, Term, TermLibrary

        source = "The Mu{v2}ller method measures energy transfer in 3 units."
        good = "使用 [890001] 方法测量能量转移，共3个单位。"
        for target in (
            good,
            good.replace("能量转移", "能量变化"),
            good.replace("3个", "6个"),
            good.replace("能量转移", "能量转移和能量转移"),
        ):
            with self.subTest(target=target):
                translator = SimpleNamespace(
                    lang_in="en",
                    lang_out="zh",
                    add_cache_impact_parameters=lambda *_: None,
                    term_library=TermLibrary((Term("energy transfer", "能量转移"),)),
                    do_translate=lambda _: "缺少标记",
                )
                translator.translate = (
                    lambda text, ignore_cache=False: translator.do_translate(text)
                )

                def raw_translate(text):
                    self.assertEqual(text, source.replace("Mu{v2}ller", "[890001]"))
                    return target

                _install_hy_mt2_babeldoc_sentence_chunking(
                    translator, literal_translate=raw_translate
                )
                if target == good:
                    self.assertEqual(
                        translator.translate(source),
                        good.replace("[890001]", "Mu{v2}ller"),
                    )
                else:
                    with self.assertRaises(ProtectedTokenError):
                        translator.translate(source)

    def test_inline_code_retry_rejects_changed_scientific_literal(self):
        from pdf2zh.term_library import ProtectedTokenError

        class Translator:
            lang_out = "zh"

            def __init__(self):
                self.calls = []

            def add_cache_impact_parameters(self, *_):
                pass

            def do_translate(self, text):
                self.calls.append(text)
                if "[890001]" in text:
                    return "测得21 μM [890001]"
                return "测得21 μM"

            def translate(self, text, ignore_cache=False):
                return self.do_translate(text)

        translator = Translator()
        _install_hy_mt2_babeldoc_sentence_chunking(translator)
        source = "The measured concentration was 20 μM {v3}."

        with self.assertRaises(ProtectedTokenError):
            translator.translate(source)

        self.assertEqual(len(translator.calls), 2)
        self.assertEqual(translator.calls[0], source)
        self.assertIn("[890001]", translator.calls[1])
        self.assertIn("20 μM", translator.calls[1])

    def test_short_hy_mt2_paragraph_keeps_single_request_when_markers_survive(self):
        from collections import Counter
        from pdf2zh.term_library import TOKEN

        translator = self._chunked_hy_mt2_translator()
        translator.fail_marker = False
        source = "Short paragraph about gene expression {v6}."

        translated = translator.translate(source)

        self.assertEqual(
            Counter(TOKEN.findall(source)), Counter(TOKEN.findall(translated))
        )
        self.assertEqual(translator.requests, [(source, False)])
        self.assertEqual(len(translator.model_calls), 1)
        self.assertEqual(set(translator.cache), {source})

    def test_only_marker_spellings_are_normalized(self):
        from pdf2zh.term_library import normalize_protected_tokens

        self.assertEqual(
            normalize_protected_tokens("Ａ；｛ Ｖ １２ ｝；{ v2 }"),
            "Ａ；{v12}；{v2}",
        )

    def test_short_failed_request_recovers_other_complete_sentences(self):
        translator = self._chunked_hy_mt2_translator()
        first = "We measured the value {v1}."
        second = "DROP_MARKER occurred in the last formula {v2}."
        result = translator.translate(first + " " + second)
        self.assertIn("{v1}", result)
        self.assertNotIn(first, result)
        self.assertIn(second, result)
        self.assertIn(first, translator.cache)
        self.assertNotIn(second, translator.cache)

    def test_short_paragraph_marker_loss_keeps_existing_whole_paragraph_error(self):
        from pdf2zh.term_library import ProtectedTokenError

        translator = self._chunked_hy_mt2_translator()
        source = "DROP_MARKER short formula-only paragraph {v1}."

        with self.assertRaises(ProtectedTokenError):
            translator.translate(source)

        self.assertEqual(translator.requests, [(source, False)])
        self.assertEqual(translator.cache, {})

    def test_long_hy_mt2_chunking_does_not_swallow_provider_errors(self):
        translator = self._chunked_hy_mt2_translator()
        translator.fail_marker = False
        translator.fail_runtime = True
        source = self._long_marker_paragraph().replace(
            "Sentence 10", "NETWORK_FAILURE sentence 10", 1
        )

        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            translator.translate(source)

    def test_unicode_space_is_normalized_before_formula_parsing(self):
        class Parser:
            def process_page(self, page):
                return (
                    page.pdf_paragraph[0]
                    .pdf_paragraph_composition[0]
                    .pdf_line.pdf_character
                )

            def is_formulas_start_char(self, char):
                return char in {"α", "\u00a0"}

        chars = [SimpleNamespace(char_unicode=value) for value in ["A", "\u00a0", "α"]]
        page = SimpleNamespace(
            pdf_paragraph=[
                SimpleNamespace(
                    pdf_paragraph_composition=[
                        SimpleNamespace(pdf_line=SimpleNamespace(pdf_character=chars))
                    ]
                )
            ]
        )
        parser = _unicode_space_parser(Parser)()
        result = parser.process_page(page)
        self.assertEqual([x.char_unicode for x in result], ["A", " ", "α"])
        self.assertFalse(parser.is_formulas_start_char("\u00a0"))
        self.assertTrue(parser.is_formulas_start_char("α"))

    def test_specific_same_role_layout_beats_duplicate_column_box(self):
        char = SimpleNamespace(visual_bbox=SimpleNamespace(box=Box(10, 10, 20, 20)))
        page = SimpleNamespace(
            page_layout=[
                SimpleNamespace(
                    id=1,
                    class_name="plain text",
                    box=Box(0, 0, 100, 100),
                ),
                SimpleNamespace(
                    id=2,
                    class_name="plain text",
                    box=Box(9, 9, 21, 21),
                ),
            ]
        )

        self.assertEqual(self._specific_finder().get_layout(char, page).id, 2)

    def test_specific_box_keeps_babeldoc_role_priority(self):
        char = SimpleNamespace(visual_bbox=SimpleNamespace(box=Box(10, 10, 20, 20)))
        page = SimpleNamespace(
            page_layout=[
                SimpleNamespace(
                    id=1,
                    class_name="plain text",
                    box=Box(0, 0, 100, 100),
                ),
                SimpleNamespace(
                    id=2,
                    class_name="formula_caption",
                    box=Box(9, 9, 21, 21),
                ),
            ]
        )

        self.assertEqual(self._specific_finder().get_layout(char, page).id, 2)

    def test_specific_box_cannot_pull_character_from_outside_original_box(self):
        char = SimpleNamespace(visual_bbox=SimpleNamespace(box=Box(0, 0, 10, 10)))
        page = SimpleNamespace(
            page_layout=[
                SimpleNamespace(
                    id=1,
                    class_name="plain text",
                    box=Box(0, 0, 11, 10),
                ),
                SimpleNamespace(
                    id=2,
                    class_name="plain text",
                    box=Box(-1, 0, 6, 10),
                ),
            ]
        )

        self.assertEqual(self._specific_finder().get_layout(char, page).id, 1)

    def test_low_coverage_layout_falls_back_to_largest_character_overlap(self):
        char = SimpleNamespace(visual_bbox=SimpleNamespace(box=Box(0, 0, 10, 10)))
        page = SimpleNamespace(
            page_layout=[
                SimpleNamespace(
                    id=1,
                    class_name="plain text",
                    box=Box(0, 0, 20, 2),
                ),
                SimpleNamespace(
                    id=2,
                    class_name="plain text",
                    box=Box(0, 0, 10, 1),
                ),
            ]
        )

        self.assertEqual(self._specific_finder().get_layout(char, page).id, 1)

    def test_legacy_layout_signature_and_character_box_are_delegated(self):
        class LegacyFinder:
            def get_layout(self, char, page, xy_mode="middle"):
                return SimpleNamespace(id=7, name=xy_mode)

        finder = _specific_layout_finder(LegacyFinder)()
        char = SimpleNamespace(box=Box(0, 0, 10, 10))

        selected = finder.get_layout(char, object(), "topleft")

        self.assertEqual((selected.id, selected.name), (7, "topleft"))

    def test_only_exact_doi_link_labels_are_preserved(self):
        import fitz
        from tempfile import TemporaryDirectory

        doi = "10.1234/example-1"
        with TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "doi-links.pdf"
            document = fitz.open()
            page = document.new_page(width=500, height=300)
            labels = [
                (doi, 40),
                ("read the full paper", 80),
                ("Comparative genomic analysis", 120),
                ("[25]", 160),
            ]
            for label, baseline in labels:
                page.insert_text((30, baseline), label, fontsize=10)
                label_rect = page.search_for(label)[0]
                page.insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": label_rect,
                        "uri": f"https://doi.org/{doi}",
                    }
                )
            page.set_cropbox(fitz.Rect(10, 10, 490, 290))
            coordinates = fitz.Matrix(1, 0, 0, -1, 0, page.rect.height)
            rectangles = {
                label: page.search_for(label)[0] * coordinates for label, _ in labels
            }

            rotated_page = document.new_page(width=500, height=300)
            rotated_page.insert_text((30, 40), doi, fontsize=10)
            rotated_rect = rotated_page.search_for(doi)[0]
            rotated_page.insert_link(
                {
                    "kind": fitz.LINK_URI,
                    "from": rotated_rect,
                    "uri": f"https://doi.org/{doi}",
                }
            )
            rotated_page.set_rotation(90)
            document.save(source)
            document.close()

            protected_links = _publication_identifier_rectangles(source)

        self.assertEqual(set(protected_links), {0})
        self.assertEqual(len(protected_links[0]), 1)

        doi_box = protected_links[0][0]
        expected_doi_box = rectangles[doi]
        for actual, expected in zip(
            doi_box,
            (
                expected_doi_box.x0,
                expected_doi_box.y0,
                expected_doi_box.x1,
                expected_doi_box.y1,
            ),
        ):
            self.assertAlmostEqual(actual, expected, delta=0.1)

        doi_char = SimpleNamespace(visual_bbox=SimpleNamespace(box=Box(*doi_box)))
        prose_box = rectangles["read the full paper"]
        prose_char = SimpleNamespace(
            visual_bbox=SimpleNamespace(
                box=Box(prose_box.x0, prose_box.y0, prose_box.x1, prose_box.y1)
            )
        )
        page = SimpleNamespace(
            page_number=0,
            page_layout=[
                SimpleNamespace(
                    id=1,
                    class_name="plain text",
                    box=Box(0, 0, 500, 300),
                )
            ],
        )
        finder = self._specific_finder(protected_links)

        self.assertIsNone(finder.get_layout(doi_char, page))
        self.assertEqual(finder.get_layout(prose_char, page).name, "plain text")

    def test_standalone_dois_without_annotations_are_preserved(self):
        import fitz
        from tempfile import TemporaryDirectory

        doi = "10.1234/synthetic-geometry.2026"
        with TemporaryDirectory() as directory:
            source = Path(directory) / "doi.pdf"
            with fitz.open() as document:
                page = document.new_page()
                page.insert_text((40, 30), f"https://doi.org/{doi}")
                page.insert_text((40, 60), doi)
                page.insert_text((40, 90), f"See https://doi.org/{doi} for details.")
                page.insert_text((40, 120), "https://example.org/10.1234/example")
                page.set_cropbox(
                    fitz.Rect(10, 10, page.rect.width - 10, page.rect.height - 10)
                )
                words = page.get_text("words", sort=True)
                crop_coordinates = fitz.Matrix(1, 0, 0, -1, 0, page.rect.height)
                expected = tuple(
                    tuple(fitz.Rect(word[:4]) * crop_coordinates) for word in words[:2]
                )
                document.save(source)

            self.assertEqual(_publication_identifier_rectangles(source), {0: expected})

    def test_running_citation_footer_keeps_consecutive_printed_pages(self):
        import fitz
        from tempfile import TemporaryDirectory

        citation = "J. Example Methods, 2026, 14, 1684-1698"
        with TemporaryDirectory() as directory:
            source = Path(directory) / "citation-footer.pdf"
            expected = {}
            with fitz.open() as document:
                for index in range(4):
                    page = document.new_page(width=595, height=780)
                    printed = 1684 + index
                    page.insert_text((42, 120), f"{printed} | {citation}", fontsize=9)
                    footer = (
                        f"{printed} | {citation}"
                        if index % 2 == 0
                        else f"{citation} | {printed}"
                    )
                    if index == 3:
                        footer = f"{citation} | 1700"
                    page.insert_text(
                        (42 if index % 2 == 0 else 380, 750), footer, fontsize=9
                    )
                    if index < 3:
                        rect = page.search_for(
                            footer, clip=fitz.Rect(0, 720, 595, 780)
                        )[0]
                        expected[index] = (tuple(rect * ~page.transformation_matrix),)
                document.save(source)

            actual = _publication_identifier_rectangles(source)
            self.assertEqual(actual, expected)

    def test_two_linked_authors_on_one_row_keep_their_source_text(self):
        import fitz
        from tempfile import TemporaryDirectory
        from pdf2zh.retain_backend import metadata_reason

        with TemporaryDirectory() as directory, fitz.open() as document:
            path = Path(directory) / "two-authors.pdf"
            page = document.new_page()
            text = "Avery P. van Brook and Morgan M. Elder *"
            page.insert_text((50, 100), text)
            box = page.search_for(text)[0]
            for surname, identifier in (
                ("Brook", "0000-0060-0000-0001"),
                ("Elder", "0000-0060-0000-0002"),
            ):
                end = page.search_for(surname)[0].x1
                page.insert_link(
                    {
                        "kind": fitz.LINK_URI,
                        "from": fitz.Rect(end, 89, end + 10, 99),
                        "uri": "https://orcid.org/" + identifier,
                    }
                )
            page = document.reload_page(page)
            links = page.get_links()
            self.assertEqual(
                metadata_reason(text, box, page.rect, links=links), "author_names"
            )
            self.assertFalse(metadata_reason(text, box, page.rect, links=links[:1]))
            self.assertFalse(
                metadata_reason("We compared two profiles", box, page.rect, links=links)
            )
            document.save(path)
            self.assertEqual(len(_orcid_byline_rectangles(path)[0]), 1)

    def test_orcid_byline_rows_are_preserved_but_body_references_are_not(self):
        import fitz
        from tempfile import TemporaryDirectory

        author_ids = (
            "0000-0001-0000-0001",
            "0000-0002-0000-0002",
            "0000-0003-0000-0003",
            "0000-0004-0000-0004",
        )
        body_ids = (
            "0000-0005-0000-0005",
            "0000-0006-0000-0006",
            "0000-0007-0000-0007",
            "0000-0008-0000-0008",
        )
        self.assertEqual(
            _orcid_from_uri(f"http://orcid.org/{author_ids[0]}"), author_ids[0]
        )
        self.assertIsNone(_orcid_from_uri(f"https://example.org/{author_ids[0]}"))
        self.assertIsNone(_orcid_from_uri("https://orcid.org/not-an-orcid"))

        with TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "orcid-byline.pdf"
            document = fitz.open()
            page = document.new_page(width=500, height=800)
            page.insert_text(
                (40, 80), "A publisher independent article title", fontsize=16
            )
            source_transform = page.transformation_matrix

            def add_linked_line(baseline, text, links):
                page.insert_text((40, baseline), text, fontsize=10)
                for label, identifier in links:
                    label_box = page.search_for(label)[0]
                    page.insert_link(
                        {
                            "kind": fitz.LINK_URI,
                            "from": label_box,
                            "uri": f"https://orcid.org/{identifier}",
                        }
                    )
                return page.search_for(text)[0]

            author_line_1 = add_linked_line(
                145,
                "A. Author ID01  B. Scholar ID02",
                (("ID01", author_ids[0]), ("ID02", author_ids[1])),
            )
            author_line_2 = add_linked_line(
                160,
                "C. Researcher ID03  D. Scientist ID04",
                (("ID03", author_ids[2]), ("ID04", author_ids[3])),
            )
            body_urls_1 = tuple(
                f"https://orcid.org/{identifier}" for identifier in body_ids[:2]
            )
            body_urls_2 = tuple(
                f"https://orcid.org/{identifier}" for identifier in body_ids[2:]
            )
            body_line = add_linked_line(
                300,
                "; ".join(body_urls_1),
                tuple(zip(body_urls_1, body_ids[:2])),
            )
            other_body_line = add_linked_line(
                315,
                "; ".join(body_urls_2),
                tuple(zip(body_urls_2, body_ids[2:])),
            )
            add_linked_line(
                330,
                "See ORCID profiles ID05 and ID06 for details.",
                (("ID05", body_ids[0]), ("ID06", body_ids[1])),
            )
            add_linked_line(
                345,
                "Another ordinary body mention ID01.",
                (("ID01", author_ids[0]),),
            )
            document.save(source)
            document.close()

            protected = _orcid_byline_rectangles(source)

        self.assertEqual(set(protected), {0})
        self.assertEqual(len(protected[0]), 2)
        protected_boxes = [fitz.Rect(box) * source_transform for box in protected[0]]
        self.assertTrue(any(box.intersects(author_line_1) for box in protected_boxes))
        self.assertTrue(any(box.intersects(author_line_2) for box in protected_boxes))
        self.assertFalse(
            any(
                box.intersects(body_line) or box.intersects(other_body_line)
                for box in protected_boxes
            )
        )

        def babel_box(page_box):
            rect = fitz.Rect(page_box) * ~source_transform
            return Box(rect.x0, rect.y0, rect.x1, rect.y1)

        page = SimpleNamespace(
            page_number=0,
            page_layout=[
                SimpleNamespace(
                    id=1,
                    class_name="plain text",
                    box=Box(0, 0, 500, 800),
                )
            ],
        )
        finder = self._specific_finder(protected_author_lines=protected)
        self.assertIsNone(
            finder.get_layout(
                SimpleNamespace(
                    visual_bbox=SimpleNamespace(box=babel_box(author_line_1))
                ),
                page,
            )
        )
        self.assertEqual(
            finder.get_layout(
                SimpleNamespace(visual_bbox=SimpleNamespace(box=babel_box(body_line))),
                page,
            ).name,
            "plain text",
        )

    def test_babeldoc_layout_compatibility_restores_global_classes_on_error(self):
        import babeldoc.high_level as high_level

        original_styles = high_level.StylesAndFormulas
        original_finder = high_level.ParagraphFinder
        original_typesetting = high_level.Typesetting
        with (
            patch(
                "pdf2zh.local_backends._publication_identifier_rectangles",
                return_value={},
            ),
            patch("pdf2zh.local_backends._orcid_byline_rectangles", return_value={}),
            patch(
                "pdf2zh.local_backends.repeated_running_header_slots", return_value={}
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed translation"):
                with babeldoc_layout_compatibility("source.pdf"):
                    self.assertIsNot(high_level.StylesAndFormulas, original_styles)
                    self.assertIsNot(high_level.ParagraphFinder, original_finder)
                    raise RuntimeError("failed translation")

        self.assertIs(high_level.StylesAndFormulas, original_styles)
        self.assertIs(high_level.ParagraphFinder, original_finder)
        self.assertIs(high_level.Typesetting, original_typesetting)

    def test_repeated_running_headers_use_only_repeated_top_lines_with_clear_rules(
        self,
    ):
        import fitz
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            source = Path(directory) / "running-header.pdf"
            with fitz.open() as document:
                for page_number in range(3):
                    page = document.new_page(width=595, height=790)
                    page.draw_line((40, 38), (560, 38), width=0.35)
                    title = "Article" if page_number else "Unique title"
                    page.insert_text((40, 32), title, fontsize=10)
                    page.insert_text((397, 32), "Journal DOI", fontsize=8)
                    if page_number == 1:
                        # This text starts lower than the header baseline but
                        # still overlaps its vertical band.
                        page.insert_text((150, 27), "Offset peer", fontsize=8)
                    if page_number == 2:
                        # A vector logo must bound the available blank slot.
                        page.draw_rect(fitz.Rect(180, 26, 220, 34), color=(0, 0, 0))
                document.save(source)

            slots = repeated_running_header_slots(source)

        self.assertEqual(set(slots), {1, 2})
        self.assertEqual(len(slots[1]), 1)
        self.assertEqual(len(slots[2]), 1)
        offset_peer_slot = slots[1][0]
        logo_slot = slots[2][0]
        self.assertAlmostEqual(offset_peer_slot.x0, 40, delta=0.1)
        self.assertGreater(offset_peer_slot.right, 120)
        self.assertLess(offset_peer_slot.right, 150)
        self.assertAlmostEqual(logo_slot.x0, 40, delta=0.1)
        self.assertGreater(logo_slot.right, 170)
        self.assertLess(logo_slot.right, 180)

    def test_running_header_uses_widened_slot_or_restores_captured_source_glyphs(self):
        source_characters = [
            SimpleNamespace(
                char_unicode=letter,
                visual_bbox=SimpleNamespace(
                    box=Box(40 + index * 4, 759.4, 43 + index * 4, 769.4)
                ),
            )
            for index, letter in enumerate("Article")
        ]

        slot = RunningHeaderSlot(40, 757.38, 767.35, 394, 38, "Article", 71)

        def paragraph(mark_slot=False):
            result = SimpleNamespace(
                box=Box(40, 757, 71, 767),
                pdf_paragraph_composition=[],
            )
            if mark_slot:
                result._pdfmath_running_header_slot = slot
            return result

        fitted = paragraph(mark_slot=True)
        fitted.box = Box(40, 759.4, 71, 769.4)
        fit_page = SimpleNamespace(pdf_paragraph=[fitted], pdf_character=[])
        self.assertEqual(
            expand_repeated_header_lines(fit_page, [slot], lambda *_: True), 1
        )
        self.assertAlmostEqual(fitted.box.x2, 394)
        self.assertEqual(fit_page.pdf_character, [])

        source_copy = paragraph(mark_slot=True)
        source_copy._pdfmath_source_characters = [SimpleNamespace(char_unicode="A")]
        source_page = SimpleNamespace(pdf_paragraph=[source_copy], pdf_character=[])
        self.assertEqual(
            expand_repeated_header_lines(source_page, [slot], lambda *_: False), 1
        )
        self.assertEqual(source_page.pdf_paragraph, [])
        self.assertEqual(source_page.pdf_character[0].char_unicode, "A")

        unsafe = paragraph()
        unsafe_page = SimpleNamespace(pdf_paragraph=[unsafe], pdf_character=[])
        self.assertEqual(
            expand_repeated_header_lines(unsafe_page, [slot], lambda *_: False), 0
        )
        self.assertEqual(unsafe_page.pdf_paragraph, [unsafe])

        line = SimpleNamespace(pdf_character=source_characters)
        composition = SimpleNamespace(
            pdf_formula=None,
            pdf_line=line,
            pdf_character=None,
            pdf_same_style_characters=None,
        )
        captured_paragraph = SimpleNamespace(
            box=Box(40, 759.4, 71, 769.4),
            pdf_paragraph_composition=[composition],
            unicode="Article",
        )

        class Finder:
            def __init__(self, _config):
                pass

            def process_page(self, page):
                page.pdf_paragraph = [captured_paragraph]
                return page

        page = SimpleNamespace(
            page_number=2, pdf_character=source_characters, pdf_paragraph=[]
        )
        capturing_finder = capture_repeated_header_characters(Finder, {2: (slot,)})
        capturing_finder(None).process_page(page)
        saved = captured_paragraph._pdfmath_source_characters
        self.assertEqual(len(saved), len(source_characters))
        self.assertIsNot(saved[0], source_characters[0])
        self.assertEqual(captured_paragraph._pdfmath_running_header_slot, slot)

    def test_cancel_interrupts_a_stalled_async_translation_stream(self):
        cancelled = []
        event = Event()
        config = SimpleNamespace(cancel_translation=lambda: cancelled.append(True))

        async def stalled(_config):
            await asyncio.sleep(10)
            if False:
                yield {}

        translator = MagicMock(
            return_value=SimpleNamespace(
                model="other-model",
                add_cache_impact_parameters=lambda *a: None,
                do_translate=lambda text: text,
            )
        )
        timer = Timer(0.05, event.set)
        timer.daemon = True
        timer.start()
        try:
            with (
                patch(
                    "pdf2zh.local_backends._publication_identifier_rectangles",
                    return_value={},
                ),
                patch(
                    "pdf2zh.babeldoc_rotation.babeldoc_rotation_work",
                    return_value=nullcontext(None),
                ),
                patch(
                    "pdf2zh.local_backends._orcid_byline_rectangles", return_value={}
                ),
                patch(
                    "pdf2zh.local_backends.repeated_running_header_slots",
                    return_value={},
                ),
                patch("babeldoc.high_level.init"),
                patch("babeldoc.high_level.async_translate", stalled),
                patch(
                    "babeldoc.translation_config.TranslationConfig", return_value=config
                ),
                patch("babeldoc.docvision.doclayout.OnnxModel.load_available"),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    translate_babeldoc(
                        "source.pdf",
                        "out",
                        translator,
                        envs={},
                        lang_in="en",
                        lang_out="zh",
                        cancel_event=event,
                    )
        finally:
            timer.cancel()
        self.assertEqual(cancelled, [True])


if __name__ == "__main__":
    unittest.main()
