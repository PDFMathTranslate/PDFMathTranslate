from pathlib import Path
import json
import re
import tempfile
import unittest
from unittest.mock import patch

import fitz

from pdf2zh.retain_direct import read_direct_export, write_direct_export
from pdf2zh.retain_quality import (
    digest,
    prepare_translation_source,
    sentence_chunks,
    translate_direct,
)
from pdf2zh.retain_backend import _run_renderer

from test.retain_test_helpers import fake_renderer_paths


class DirectTranslationTests(unittest.TestCase):
    def test_unchecked_numeric_difference_is_delivered_and_protection_is_restored(self):
        source = "The measured concentration was 2.5 μM, and the formula was H2O."
        prepared, mapping, _, _ = prepare_translation_source(source)
        changed_quantity = next(
            token
            for token, value in mapping.items()
            if "2.5" in value and "μM" in value
        )
        formula = next(token for token, value in mapping.items() if value == "H2O")

        class Translator:
            def do_translate(self, text):
                return text.replace(changed_quantity, "500 μM")

        with patch(
            "pdf2zh.retain_quality.check_translation",
            side_effect=AssertionError("quality checks must not run"),
        ):
            translated, _ = translate_direct(source, Translator())

        self.assertIn("500 μM", translated)
        self.assertIn("H2O", translated)
        self.assertNotIn("{v", translated)
        self.assertTrue(prepared)
        self.assertTrue(formula)

    def test_direct_chunk_cache_is_separate_and_reuses_nonempty_output(self):
        with tempfile.TemporaryDirectory() as temp:

            class Translator:
                direct_chunk_checkpoint = Path(temp)

                def do_translate(self, text):
                    return "direct result"

            first, _ = translate_direct(
                "An experiment was conducted.", Translator(), chunk_cache=Path(temp)
            )
            self.assertEqual(first, "direct result")

            class MustUseCache:
                direct_chunk_checkpoint = Path(temp)

                def do_translate(self, text):
                    raise AssertionError("a valid direct cache entry should be reused")

            second, _ = translate_direct(
                "An experiment was conducted.", MustUseCache(), chunk_cache=Path(temp)
            )
            self.assertEqual(second, first)

    def test_missing_model_output_is_a_translation_error(self):
        class Translator:
            def do_translate(self, text):
                return None

        with self.assertRaisesRegex(ValueError, "空译文"):
            translate_direct("An experiment was conducted.", Translator())

    def test_dropped_native_code_retries_as_bracket_and_reuses_valid_cache(self):
        token = "{v701}"
        source = f"A source fragment contains {token}."
        with tempfile.TemporaryDirectory() as temp:
            calls = []

            class Translator:
                def do_translate(self, text):
                    calls.append(text)
                    if token in text:
                        return "已翻译源片段。"
                    match = re.search(r"\[(\d+)\]", text)
                    return (
                        f"已翻译源片段 [{match.group(1)}]。" if match else "标记丢失。"
                    )

            first, info = translate_direct(source, Translator(), chunk_cache=Path(temp))
            self.assertEqual(first, f"已翻译源片段 {token}。")
            self.assertEqual(info["requests"], 2)
            self.assertEqual(info["inline_code_retries"], 1)
            self.assertEqual(info["source_fragments_preserved"], 0)
            self.assertEqual(len(calls), 2)
            self.assertNotIn(token, calls[1])
            self.assertRegex(calls[1], r"\[\d+\]")

            class CacheOnly:
                def do_translate(self, text):
                    raise AssertionError(
                        "a valid repaired cache entry should be reused"
                    )

            replay, replay_info = translate_direct(
                source, CacheOnly(), chunk_cache=Path(temp)
            )
            self.assertEqual(replay, first)
            self.assertEqual(replay_info["requests"], 0)

    def test_unrecoverable_native_code_keeps_source_fragment_without_caching(self):
        token = "{v702}"
        source = f"Keep this source fragment with {token}."
        with tempfile.TemporaryDirectory() as temp:
            calls = []

            class Translator:
                def do_translate(self, text):
                    calls.append(text)
                    return "译文未保留编码。"

            translated, info = translate_direct(
                source, Translator(), chunk_cache=Path(temp)
            )

            self.assertEqual(translated, source)
            self.assertEqual(info["requests"], 2)
            self.assertEqual(info["inline_code_retries"], 1)
            self.assertEqual(info["source_fragments_preserved"], 1)
            self.assertEqual(len(calls), 2)
            self.assertEqual(list(Path(temp).glob("*.json")), [])

    def test_hash_valid_cache_with_wrong_native_code_multiplicity_is_rejected(self):
        token = "{v703}"
        source = f"The source includes {token}."
        prepared, terms, _, _ = prepare_translation_source(source, "zh")
        chunks = sentence_chunks(prepared)
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        chunk_key = digest([chunk, terms, "zh", "retain-direct-chunk-v1"])
        stale = f"过期译文 {token} {token}。"
        with tempfile.TemporaryDirectory() as temp:
            cache_path = Path(temp) / f"{chunk_key}.json"
            cache_path.write_text(
                json.dumps(
                    {
                        "key": chunk_key,
                        "source": chunk,
                        "target": stale,
                        "integrity": digest([chunk_key, stale]),
                    },
                    ensure_ascii=False,
                )
            )
            calls = []

            class Translator:
                def do_translate(self, text):
                    calls.append(text)
                    return f"新译文 {token}。"

            translated, info = translate_direct(
                source, Translator(), chunk_cache=Path(temp)
            )

            self.assertIn("新译文", translated)
            self.assertNotIn("过期译文", translated)
            self.assertEqual(translated.count(token), 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(info["requests"], 1)
            refreshed = json.loads(cache_path.read_text())
            self.assertEqual(refreshed["target"].count(token), 1)


class DirectExportRecordTests(unittest.TestCase):
    def test_failed_new_attempt_cannot_advertise_previous_pdfs(self):
        from pdf2zh.retain_backend import translate_retain
        from pdf2zh.retain_resources import ResourcePolicy

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mono, dual = root / "mono.pdf", root / "dual.pdf"
            mono.write_bytes(b"previous mono")
            dual.write_bytes(b"previous dual")
            write_direct_export(
                {"delivery_mode": "direct", "mono": str(mono), "dual": str(dual)}, root
            )
            self.assertIsNotNone(read_direct_export(root))
            with (
                patch(
                    "pdf2zh.retain_resources.ResourcePolicy.for_runtime",
                    return_value=ResourcePolicy(),
                ),
                patch("pdf2zh.retain_backend._selected_page_count", return_value=1),
                patch(
                    "pdf2zh.retain_backend._translate_retain_impl",
                    side_effect=ValueError("translation failed"),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "translation failed"):
                    translate_retain(
                        root / "source.pdf",
                        root,
                        type("Translator", (), {"manages_phase": True}),
                        envs={},
                        lang_in="en",
                        lang_out="zh",
                    )
            self.assertIsNone(read_direct_export(root))
            self.assertEqual(mono.read_bytes(), b"previous mono")
            self.assertEqual(dual.read_bytes(), b"previous dual")

    def test_record_binds_spec_and_pdfs_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mono = root / "mono.pdf"
            dual = root / "dual.pdf"
            mono.write_bytes(b"mono bytes")
            dual.write_bytes(b"dual bytes")
            spec = {
                "delivery_mode": "direct",
                "mono": str(mono),
                "dual": str(dual),
                "selected_pages": [0],
            }
            result = write_direct_export(spec, root)
            self.assertEqual(result["export_status"], "unverified")
            self.assertEqual(Path(result["mono"]), mono.resolve())
            self.assertEqual(Path(result["dual"]), dual.resolve())
            self.assertIsNotNone(read_direct_export(root))
            mono.write_bytes(b"changed bytes")
            self.assertIsNone(read_direct_export(root))

    def test_record_rejects_paths_outside_output_directory(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            tempfile.TemporaryDirectory() as outside,
        ):
            root, outside_root = Path(temp), Path(outside)
            mono = root / "mono.pdf"
            dual = outside_root / "dual.pdf"
            mono.write_bytes(b"mono")
            dual.write_bytes(b"dual")
            spec = {"delivery_mode": "direct", "mono": str(mono), "dual": str(dual)}
            with self.assertRaisesRegex(ValueError, "inside its output directory"):
                write_direct_export(spec, root)


class DirectRendererTests(unittest.TestCase):
    def test_direct_render_skips_quality_report_and_uses_separate_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work = root / "work"
            repo, python, typst = fake_renderer_paths(work)
            source = root / "source.pdf"
            with fitz.open() as document:
                document.new_page().insert_text((50, 50), "source")
                document.save(source)
            mono, dual = root / "one" / "mono.pdf", root / "one" / "dual.pdf"
            mono.parent.mkdir()
            spec = {
                "delivery_mode": "direct",
                "source": str(source),
                "mono": str(mono),
                "dual": str(dual),
                "pages": {},
                "selected_pages": [0],
            }

            def render(current_spec, output, cancel):
                Path(output).mkdir(parents=True, exist_ok=True)
                for name in ("mono", "dual"):
                    with fitz.open() as document:
                        document.new_page().insert_text((50, 50), name)
                        document.save(current_spec[name])

            with (
                patch(
                    "pdf2zh.retain_backend.runtime_paths",
                    return_value=(repo, python, typst),
                ),
                patch("pdf2zh.retain_backend.cache_root", return_value=work / "cache"),
                patch(
                    "pdf2zh.retain_backend._run_renderer_uncached", side_effect=render
                ) as uncached,
            ):
                cache_hit = _run_renderer(spec, mono.parent, None)
                self.assertFalse(cache_hit)
                self.assertFalse((mono.parent / "quality-report.json").exists())
                write_direct_export(spec, mono.parent)

                next_root = root / "two"
                next_root.mkdir()
                second_spec = {
                    **spec,
                    "mono": str(next_root / "mono.pdf"),
                    "dual": str(next_root / "dual.pdf"),
                }
                cache_hit = _run_renderer(second_spec, next_root, None)
                self.assertTrue(cache_hit)
                self.assertFalse((next_root / "quality-report.json").exists())
                self.assertEqual(uncached.call_count, 1)


if __name__ == "__main__":
    unittest.main()
