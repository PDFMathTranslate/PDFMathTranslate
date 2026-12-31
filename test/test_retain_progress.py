import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fitz

from pdf2zh.retain_backend import translate_retain
from pdf2zh.retain_resources import ResourcePolicy


class ProgressCollector:
    def __init__(self):
        self.events = []
        self.values = []

    def __call__(self, value):
        self.values.append(value)

    def detail(self, **kwargs):
        self.events.append(kwargs)


class RetainProgressTests(unittest.TestCase):
    def _runtime(self, root):
        repo = root / "retain-pdf-en"
        render_stage = repo / "backend/scripts/runtime/pipeline/render_stage.py"
        render_stage.parent.mkdir(parents=True)
        render_stage.write_text("# mock renderer dependency\n")
        python = root / "retain-python"
        typst = root / "retain-typst"
        python.touch()
        typst.touch()
        return repo, python, typst

    def _render(self, spec, output, _cancel):
        output = Path(output)
        for kind in ("mono", "dual"):
            with fitz.open() as document:
                document.new_page().insert_text((40, 40), "Rendered test PDF")
                document.save(spec[kind])

    def _translator(self, calls):
        class Translator:
            manages_phase = True

            def __init__(self, lang_in, lang_out, model, envs, **kwargs):
                self.model = "mock-progress-model"
                self.options = {"temperature": 0}

            def add_cache_impact_parameters(self, *args):
                pass

            def translate(self, text):
                calls.append(text)
                from pdf2zh.retain_quality import TOKEN

                return "细胞在" + TOKEN.findall(text)[0] + "后仍然存活。"

        return Translator

    def test_stage_events_report_real_paragraph_page_cache_and_keep_float_callback(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "paper.pdf"
            with fitz.open() as document:
                document.new_page().insert_text(
                    (45, 75), "The cells survived after 24 hours."
                )
                document.save(source)
            runtime = self._runtime(root)
            calls = []
            translator = self._translator(calls)
            args = {
                "envs": {"MODEL": "mock-progress-model"},
                "lang_in": "en",
                "lang_out": "zh",
                "threads": 1,
            }

            with (
                patch("pdf2zh.retain_backend.runtime_paths", return_value=runtime),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch("pdf2zh.retain_backend._run_renderer", side_effect=self._render),
                patch(
                    "pdf2zh.retain_audit.bounded_repair",
                    side_effect=lambda report, spec, round: (spec, []),
                ),
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
            ):
                first = ProgressCollector()
                translate_retain(
                    source, root / "first", translator, progress=first, **args
                )
                second = ProgressCollector()
                translate_retain(
                    source, root / "second", translator, progress=second, **args
                )

            expected_fields = {
                "stage",
                "completed",
                "total",
                "page",
                "pages",
                "message",
                "cache_hits",
                "paragraph_id",
                "pages_completed",
                "failed_blocks",
            }
            for collector in (first, second):
                self.assertTrue(collector.events)
                self.assertEqual(len(collector.values), len(collector.events))
                self.assertTrue(
                    all(isinstance(value, float) for value in collector.values)
                )
                self.assertTrue(
                    all(expected_fields <= event.keys() for event in collector.events)
                )
                self.assertEqual(collector.events[0]["stage"], "parse")
                self.assertEqual(
                    (collector.events[0]["completed"], collector.events[0]["total"]),
                    (0, 1),
                )
                self.assertIn("render", [event["stage"] for event in collector.events])
                self.assertNotIn(
                    "quality", [event["stage"] for event in collector.events]
                )
                self.assertNotIn(
                    "repair", [event["stage"] for event in collector.events]
                )
                self.assertIn("export", [event["stage"] for event in collector.events])
                self.assertEqual(collector.events[-1]["stage"], "complete")
                self.assertEqual(collector.values[-1], 1.0)

            translation = [
                event
                for event in first.events
                if event["stage"] == "translate" and event["paragraph_id"]
            ]
            self.assertEqual(len(translation), 1)
            self.assertEqual(translation[0]["page"], 1)
            self.assertEqual(translation[0]["pages"], 1)
            self.assertEqual(translation[0]["pages_completed"], 1)
            self.assertEqual(translation[0]["completed"], 1)
            self.assertEqual(translation[0]["total"], 1)
            self.assertEqual(translation[0]["cache_hits"], 0)

            cached_translation = [
                event
                for event in second.events
                if event["stage"] == "translate" and event["paragraph_id"]
            ]
            self.assertEqual(cached_translation[0]["cache_hits"], 1)
            self.assertTrue(cached_translation[0]["cache_hit"])
            self.assertEqual(
                len(calls), 1, "the cached second run must not call the translator"
            )
            parse_completion = [
                event
                for event in second.events
                if event["stage"] == "parse" and event.get("layout_cache_hit")
            ]
            self.assertTrue(parse_completion)

    def test_direct_cache_is_isolated_from_legacy_review_and_confirmed_text(self):
        from copy import deepcopy
        from pdf2zh.retain_quality import atomic_json, digest
        from pdf2zh.retain_backend import (
            file_digest,
            PARSER_VERSION,
            QUALITY_VERSION,
            translation_inference,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "paper.pdf"
            with fitz.open() as document:
                document.new_page().insert_text(
                    (45, 75), "The cells survived after 24 hours."
                )
                document.save(source)
            runtime = self._runtime(root)
            calls = []
            translator = self._translator(calls)
            args = {
                "envs": {"MODEL": "mock-progress-model"},
                "lang_in": "en",
                "lang_out": "zh",
                "threads": 1,
            }

            def render(spec, output, cancel):
                atomic_json(Path(output) / "retain-spec.json", spec)
                self._render(spec, output, cancel)

            with (
                patch("pdf2zh.retain_backend.runtime_paths", return_value=runtime),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch("pdf2zh.retain_backend._run_renderer", side_effect=render),
                patch(
                    "pdf2zh.retain_audit.bounded_repair",
                    side_effect=lambda report, spec, round: (spec, []),
                ),
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
            ):
                translate_retain(source, root / "first", translator, **args)
                spec = json.loads((root / "first/retain-spec.json").read_text())
                item = next(i for page in spec["pages"].values() for i in page)
                for path in (root / "cache/translations").glob("*/*.json"):
                    record = json.loads(path.read_text())
                    record["quality"]["warnings"] = ["negation_requires_review"]
                    record["integrity"] = digest(
                        [record["translated_text"], record["quality"]]
                    )
                    atomic_json(path, record)
                instance = translator("en", "zh", "", args["envs"])
                scope = {
                    "source": file_digest(source),
                    "text": item["source_text"],
                    "math": item.get("inline_math", []),
                    "parser": PARSER_VERSION,
                    "quality": QUALITY_VERSION,
                    "inference": translation_inference(
                        translator,
                        instance,
                        args["envs"],
                        "",
                        "en",
                        "zh",
                        model_identity=instance.model,
                    ),
                }
                bad = {
                    "status": "accepted",
                    "source": item["source_text"],
                    "source_sha256": file_digest(source),
                    "candidate": "细胞在48 hours后仍然存活。",
                    "quality": deepcopy(item["quality"]),
                }
                atomic_json(
                    root / "cache/confirmed-translations" / f"{digest(scope)}.json",
                    {
                        "scope": scope,
                        "candidate": bad,
                        "integrity": digest([scope, bad]),
                    },
                )
                translate_retain(source, root / "second", translator, **args)
            second = json.loads((root / "second/retain-spec.json").read_text())
            restored = next(i for page in second["pages"].values() for i in page)
            self.assertEqual(restored["translated_text"], item["translated_text"])
            self.assertEqual(restored["quality"], {})
            self.assertFalse(restored.get("human_confirmed", False))
            self.assertEqual(
                len(calls), 1, "valid paragraph cache should still avoid inference"
            )

    def test_quality_checks_are_not_invoked_and_both_pages_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "two-pages.pdf"
            with fitz.open() as document:
                document.new_page().insert_text(
                    (45, 75), "FAIL_SENTINEL cells survived after 24 hours."
                )
                document.new_page().insert_text(
                    (45, 75), "The second cells survived after 24 hours."
                )
                document.save(source)
            runtime = self._runtime(root)
            progress = ProgressCollector()

            def checked_translation(
                text, _translator, *, lang_out="zh", cancel=None, term_library=None
            ):
                if "FAIL_SENTINEL" in text:
                    raise ValueError("mock translation validation failure")
                return "第二页细胞在24小时后仍然存活。", {"warnings": []}

            with (
                patch("pdf2zh.retain_backend.runtime_paths", return_value=runtime),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch("pdf2zh.retain_backend._run_renderer", side_effect=self._render),
                patch(
                    "pdf2zh.retain_audit.bounded_repair",
                    side_effect=lambda report, spec, round: (spec, []),
                ),
                patch(
                    "pdf2zh.retain_backend.translate_checked",
                    side_effect=checked_translation,
                ) as checker,
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
            ):
                translate_retain(
                    source,
                    root / "output",
                    self._translator([]),
                    pages=[0, 1],
                    threads=1,
                    envs={},
                    lang_in="en",
                    lang_out="zh",
                    progress=progress,
                )

            checker.assert_not_called()
            paragraphs = [
                event
                for event in progress.events
                if event["stage"] == "translate" and event["paragraph_id"]
            ]
            self.assertEqual(len(paragraphs), 2)
            self.assertEqual(paragraphs[0]["page"], 1)
            self.assertEqual(paragraphs[0]["completed"], 1)
            self.assertEqual(paragraphs[0]["total"], 2)
            self.assertEqual(paragraphs[0]["failed_blocks"], 0)
            self.assertEqual(paragraphs[0]["pages_completed"], 1)
            self.assertNotIn("失败", paragraphs[0]["message"])
            self.assertEqual(paragraphs[1]["page"], 2)
            self.assertEqual(paragraphs[1]["completed"], 2)
            self.assertEqual(paragraphs[1]["total"], 2)
            self.assertEqual(paragraphs[1]["failed_blocks"], 0)
            self.assertEqual(paragraphs[1]["pages_completed"], 2)

    def test_translation_backend_failure_stops_before_rendering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "paper.pdf"
            with fitz.open() as document:
                document.new_page().insert_text(
                    (45, 75), "The cells survived after 24 hours."
                )
                document.save(source)
            runtime = self._runtime(root)
            with (
                patch("pdf2zh.retain_backend.runtime_paths", return_value=runtime),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch(
                    "pdf2zh.retain_backend.translate_direct",
                    side_effect=ValueError("mock translation backend failure"),
                ),
                patch("pdf2zh.retain_backend._run_renderer") as renderer,
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
            ):
                with self.assertRaisesRegex(
                    ValueError, "mock translation backend failure"
                ):
                    translate_retain(
                        source,
                        root / "output",
                        self._translator([]),
                        envs={},
                        lang_in="en",
                        lang_out="zh",
                        threads=1,
                    )
            renderer.assert_not_called()
            self.assertFalse((root / "output/quality-report.json").exists())
            from pdf2zh.retain_direct import read_direct_export

            self.assertIsNone(read_direct_export(root / "output"))

    def test_no_quality_report_is_required_for_default_pdf_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "paper.pdf"
            with fitz.open() as document:
                document.new_page().insert_text(
                    (45, 75), "The cells survived after 24 hours."
                )
                document.save(source)
            runtime = self._runtime(root)

            def render_without_report(spec, out, _cancel):
                for kind in ("mono", "dual"):
                    with fitz.open() as document:
                        document.new_page().insert_text((40, 40), "unverified")
                        document.save(spec[kind])

            with (
                patch("pdf2zh.retain_backend.runtime_paths", return_value=runtime),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch("pdf2zh.retain_backend._regions", return_value=[]),
                patch(
                    "pdf2zh.retain_backend._run_renderer",
                    side_effect=render_without_report,
                ),
                patch(
                    "pdf2zh.retain_resources.read_system_memory_pressure",
                    return_value=1,
                ),
            ):
                result = translate_retain(
                    source,
                    root / "output",
                    self._translator([]),
                    envs={},
                    lang_in="en",
                    lang_out="zh",
                    threads=1,
                )
            self.assertIsNone(result["quality_report"])
            self.assertTrue(result["mono"].is_file())
            self.assertTrue(result["dual"].is_file())
            self.assertTrue((root / "output/direct-export.json").is_file())
            self.assertFalse((root / "output/quality-report.json").exists())

    def test_high_system_pressure_does_not_queue_or_pause_translation(self):
        class Monitor:
            paused = False
            pause_reason = None
            pressure_reader = staticmethod(lambda: 4)

            def __init__(self, **kwargs):
                pass

            def start(self):
                return self

            def stop(self):
                pass

            def write_jsonl(self, path):
                Path(path).write_text("")

            def summary(self):
                return {}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "not-opened.pdf"
            progress = ProgressCollector()
            with patch(
                "pdf2zh.retain_backend._translate_retain_impl",
                return_value={"pipeline_reached": True},
            ) as pipeline:
                with (
                    patch(
                        "pdf2zh.retain_backend.cache_root", return_value=root / "cache"
                    ),
                    patch(
                        "pdf2zh.retain_resources.read_system_memory_pressure",
                        return_value=4,
                    ),
                    patch("pdf2zh.retain_resources.ResourceMonitor", Monitor),
                    patch(
                        "pdf2zh.retain_resources.ResourcePolicy.for_runtime",
                        return_value=ResourcePolicy(),
                    ),
                ):
                    result = translate_retain(
                        source,
                        root / "output",
                        self._translator([]),
                        envs={},
                        lang_in="en",
                        lang_out="zh",
                        progress=progress,
                    )

            self.assertEqual(result, {"pipeline_reached": True})
            pipeline.assert_called_once()
            self.assertFalse(
                any(
                    event["stage"] in {"queued", "resource_paused"}
                    for event in progress.events
                )
            )
            self.assertFalse((root / "output" / "retain-progress.json").exists())


if __name__ == "__main__":
    unittest.main()
