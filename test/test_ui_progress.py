"""Actual progress events, session isolation, pause and GUI callback contracts."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import fitz

from pdf2zh.ui_progress import (
    ProgressRegistry,
    TranslationProgress,
    progress_html,
    progress_registry,
)


class ProgressTests(unittest.TestCase):
    def test_clock_never_advances_percentage_and_pause_freezes_elapsed(self):
        now = [0]
        p = TranslationProgress(clock=lambda: now[0])
        p(0.4)
        now[0] = 70
        self.assertEqual(p.snapshot()["fraction"], 0.4)
        self.assertIn("01:10", progress_html(p.snapshot()))
        p.finish("resource_paused", "断点保留")
        now[0] = 120
        self.assertEqual(p.snapshot()["elapsed"], 70)
        self.assertIn('aria-valuenow="40"', progress_html(p.snapshot()))
        self.assertIn("资源保护暂停", progress_html(p.snapshot()))

    def test_sessions_are_isolated_and_second_run_resets(self):
        registry = ProgressRegistry()
        a = registry.begin("A")
        b = registry.begin("B")
        a(0.6)
        self.assertEqual(registry.get("B").snapshot()["fraction"], 0)
        with self.assertRaises(ValueError):
            registry.begin("A")
        a.finish("failed", "失败")
        fresh = registry.begin("A")
        self.assertEqual(fresh.snapshot()["fraction"], 0)
        self.assertIsNot(fresh, a)
        self.assertIs(registry.get("B"), b)

    def test_stage_change_preserves_real_translation_counters_and_escapes_html(self):
        p = TranslationProgress()
        p.start_file("<img src=x onerror=alert(1)>.pdf", 1, 2)
        p.detail(
            stage="translate",
            completed=3,
            total=8,
            page=4,
            pages=5,
            pages_completed=1,
            cache_hits=2,
        )
        p(0.6)
        p.detail(stage="render", message="排版等待")
        markup = progress_html(p.snapshot())
        self.assertIn("段落 3 / 8", markup)
        self.assertIn("完成页 1 / 5", markup)
        self.assertIn("当前原文第 4 页", markup)
        self.assertIn("&lt;img", markup)
        self.assertNotIn("<img", markup)
        p(0.1)
        self.assertEqual(p.snapshot()["fraction"], 0.6)
        p.start_file("next.pdf", 2, 2)
        self.assertEqual(p.snapshot()["translated_total"], 0)

    def test_failed_blocks_are_preserved_as_batch_files_advance(self):
        p = TranslationProgress()
        p.start_batch(2)
        p.start_file("one.pdf", 1, 2)
        p.detail(stage="translate", failed_blocks=3)
        p.start_file("two.pdf", 2, 2)
        p.detail(stage="translate", failed_blocks=1)
        snapshot = p.snapshot()
        self.assertEqual(snapshot["failed_blocks"], 1)
        self.assertEqual(snapshot["batch_failed_blocks"], 4)
        self.assertIn("批次累计 4", progress_html(snapshot))

    def test_running_job_cannot_display_100_before_finalization(self):
        p = TranslationProgress()
        p(1)
        self.assertIn('aria-valuenow="99"', progress_html(p.snapshot()))
        p.finish("review_required", "导出待复核版本")
        self.assertIn('aria-valuenow="100"', progress_html(p.snapshot()))

    def test_failed_progress_100_means_processed_not_success(self):
        p = TranslationProgress()
        p(1)
        p.detail(stage="translate", completed=91, total=91, failed_blocks=17)
        p.finish("failed", "公式标记损坏；查看质检报告")
        markup = progress_html(p.snapshot())
        self.assertIn("已处理 100%", markup)
        self.assertIn("失败段落 当前 17", markup)
        self.assertIn("公式标记损坏", markup)

    def test_failed_quality_report_visible_without_import_or_candidate(self):
        from pdf2zh.retain_quality import atomic_json
        from pdf2zh.retain_supervision import (
            inspect_outputs,
            output_directories,
            item_from_choice,
        )

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            atomic_json(
                out / "quality-report.json",
                {
                    "hard_failure": True,
                    "pages": [
                        {
                            "page": 1,
                            "status": "needs_human",
                            "issues": [
                                {
                                    "paragraph_id": "p1-b0-g0",
                                    "type": "protected_token_mismatch",
                                    "severity": "critical",
                                }
                            ],
                        }
                    ],
                },
            )
            atomic_json(
                out / "quality-failure-p1-b0-g0.json",
                {"error": "protected_token_mismatch"},
            )
            entries = [
                {
                    "source": "paper.pdf",
                    "mono": None,
                    "dual": None,
                    "diagnostic_dir": str(out),
                    "status": "failed",
                }
            ]
            text, files, choices = inspect_outputs(entries)
            self.assertIn("质检阻止导出", text)
            self.assertIn("公式/保护标记损坏 1 处", text)
            self.assertEqual(len(files), 2)
            self.assertEqual(choices, [])
            self.assertEqual(output_directories(entries), [])
            with self.assertRaises(ValueError):
                item_from_choice(str(out) + "::p1-b0-g0", entries)

    def test_partial_page_quality_report_without_matching_spec_page_is_safe(self):
        from pdf2zh.retain_supervision import inspect_outputs
        from pdf2zh.retain_quality import atomic_json

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            mono = out / "paper.mono.待复核.pdf"
            mono.write_bytes(b"%PDF")
            atomic_json(out / "retain-spec.json", {"pages": {"0": []}})
            atomic_json(
                out / "quality-report.json",
                {
                    "hard_failure": False,
                    "pages": [
                        {
                            "page": 2,
                            "status": "needs_human",
                            "visual_status": "pending",
                            "issues": [
                                {
                                    "paragraph_id": "p2-b0-g0",
                                    "type": "negation_requires_review",
                                    "source": "translation_rules",
                                    "severity": "warning",
                                }
                            ],
                        }
                    ],
                },
            )
            summary, _, choices = inspect_outputs(
                [{"source": "paper.pdf", "mono": str(mono), "dual": None}]
            )
            self.assertIn("人工待核对 1 页", summary)
            self.assertEqual(choices, [])

    def test_latest_batch_quality_state_can_be_restored_after_ui_disconnect(self):
        from pdf2zh.retain_supervision import latest_quality_items, inspect_outputs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "outputs" / "翻译结果"
            batch = root / "batch-test"
            out = batch / "001-paper"
            out.mkdir(parents=True)
            mono = out / "paper.mono.待复核.pdf"
            dual = out / "paper.dual.待复核.pdf"
            mono.write_bytes(b"%PDF")
            dual.write_bytes(b"%PDF")
            (out / "quality-report.json").write_text(
                json.dumps(
                    {
                        "hard_failure": False,
                        "pages": [
                            {
                                "page": 1,
                                "status": "needs_human",
                                "visual_status": "pending",
                                "issues": [
                                    {
                                        "paragraph_id": "p1-b0-g0",
                                        "type": "negation_requires_review",
                                        "source": "translation_rules",
                                        "severity": "warning",
                                    }
                                ],
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
            (out / "retain-spec.json").write_text(
                json.dumps(
                    {"pages": {"0": [{"item_id": "p1-b0-g0"}]}}, ensure_ascii=False
                )
            )
            (batch / "批次结果.json").write_text(
                json.dumps(
                    {
                        "论文结果": [
                            {
                                "源文件": "paper.pdf",
                                "状态": "review_required",
                                "单语 PDF": str(mono),
                                "双语 PDF": str(dual),
                                "质量与耗时": {
                                    "quality_report": str(out / "quality-report.json")
                                },
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            )
            items = latest_quality_items(root)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["mono"], str(mono.resolve()))
            summary, files, choices = inspect_outputs(items)
            self.assertIn("人工待核对 1 页", summary)
            self.assertEqual(len(files), 1)
            self.assertEqual(len(choices), 1)

    def test_latest_batch_restores_current_review_paths_when_batch_index_is_stale(self):
        from pdf2zh.retain_supervision import latest_quality_items, output_directories

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "outputs" / "翻译结果"
            batch = root / "batch-test"
            out = batch / "001-paper"
            out.mkdir(parents=True)
            mono = out / "paper.mono.待复核.pdf"
            dual = out / "paper.dual.待复核.pdf"
            mono.write_bytes(b"%PDF")
            dual.write_bytes(b"%PDF")
            (out / "quality-report.json").write_text(
                json.dumps({"hard_failure": False, "pages": []})
            )
            (out / "retain-spec.json").write_text(
                json.dumps({"mono": str(mono), "dual": str(dual)})
            )
            (batch / "批次结果.json").write_text(
                json.dumps(
                    {
                        "论文结果": [
                            {
                                "单语 PDF": str(out / "paper.mono.pdf"),
                                "双语 PDF": str(out / "paper.dual.pdf"),
                                "质量与耗时": {
                                    "quality_report": str(out / "quality-report.json")
                                },
                            }
                        ]
                    }
                )
            )
            restored = latest_quality_items(root)
            self.assertEqual(restored[0]["mono"], str(mono.resolve()))
            self.assertEqual(restored[0]["dual"], str(dual.resolve()))
            self.assertEqual(output_directories(restored), [out.resolve()])
            # Even a local spec cannot restore a PDF from another paper.
            outside = Path(folder) / "outside.pdf"
            outside.write_bytes(b"%PDF")
            (out / "retain-spec.json").write_text(
                json.dumps({"mono": str(outside), "dual": str(outside)})
            )
            mono.unlink()
            dual.unlink()
            rejected = latest_quality_items(root)
            self.assertIsNone(rejected[0]["mono"])
            self.assertIsNone(rejected[0]["dual"])
            self.assertEqual(output_directories(rejected), [])

    def test_restore_does_not_skip_latest_failed_batch_without_quality_report(self):
        from pdf2zh.retain_supervision import latest_quality_items, inspect_outputs
        from pdf2zh.gui import refresh_quality_panel

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            old = root / "batch-old" / "001-old"
            old.mkdir(parents=True)
            mono = old / "old.pdf"
            mono.write_bytes(b"%PDF")
            (old / "quality-report.json").write_text(json.dumps({"pages": []}))
            (old.parent / "批次结果.json").write_text(
                json.dumps({"论文结果": [{"源文件": "old.pdf", "单语 PDF": str(mono)}]})
            )
            new = root / "batch-new" / "001-ADC"
            new.mkdir(parents=True)
            report = new.parent / "批次结果.json"
            report.write_text(
                json.dumps(
                    {
                        "论文结果": [
                            {
                                "源文件": "ADC.pdf",
                                "状态": "failed",
                                "诊断目录": str(new),
                                "错误": "CoreML: Error in building plan",
                            }
                        ]
                    }
                )
            )
            os.utime(old.parent / "批次结果.json", (1, 1))
            items = latest_quality_items(root)
            self.assertEqual(items[0]["source"], "ADC.pdf")
            summary, files, choices = inspect_outputs(items)
            self.assertIn("CoreML", summary)
            self.assertIn("处理失败", summary)
            self.assertNotIn("old.pdf", summary)
            self.assertEqual(files, [str(report)])
            self.assertEqual(choices, [])
            panel = refresh_quality_panel(items)
            self.assertIsNone(panel[4]["value"])
            self.assertFalse(panel[8]["visible"])
            self.assertIn("处理失败 1 篇", panel[15]["value"])

    def test_restore_legacy_failed_batch_infers_its_diagnostic_directory(self):
        from pdf2zh.retain_supervision import latest_quality_items

        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder).resolve() / "batch-failed"
            batch.mkdir()
            (batch / "批次结果.json").write_text(
                json.dumps(
                    {
                        "论文结果": [
                            {
                                "源文件": "ADC.pdf",
                                "状态": "failed",
                                "错误": "layout failure",
                            }
                        ]
                    }
                )
            )
            items = latest_quality_items(folder)
            self.assertEqual(items[0]["diagnostic_dir"], str(batch / "001-ADC"))
            self.assertEqual(items[0]["error"], "layout failure")
            self.assertIsNone(items[0]["mono"])

    def test_babeldoc_events_keep_native_fraction_and_stage_counts(self):
        from pdf2zh.local_backends import _emit_babel_progress

        p = TranslationProgress()
        _emit_babel_progress(
            p,
            dict(
                stage="Translate Paragraphs",
                stage_current=4,
                stage_total=9,
                overall_progress=61,
            ),
        )
        self.assertEqual(p.snapshot()["fraction"], 0.61)
        self.assertIn("段落 4 / 9", progress_html(p.snapshot()))
        _emit_babel_progress(
            p,
            dict(stage="Save PDF", stage_current=0, stage_total=2, overall_progress=95),
        )
        self.assertEqual(p.snapshot()["stage"], "export")
        self.assertIn("段落 4 / 9", progress_html(p.snapshot()))
        values = []
        _emit_babel_progress(
            values.append, dict(stage="Typesetting", overall_progress=80)
        )
        self.assertEqual(values, [0.8])
        _emit_babel_progress(None, {})

    def test_poll_snapshot_during_worker_updates_is_consistent(self):
        p = TranslationProgress()

        def worker():
            for i in range(100):
                p.detail(stage="translate", completed=i, total=100)
                p(i / 100)

        thread = threading.Thread(target=worker)
        thread.start()
        for _ in range(100):
            snapshot = p.snapshot()
            self.assertLessEqual(snapshot["completed"], snapshot["total"])
            self.assertLessEqual(snapshot["fraction"], 1)
        thread.join()

    def test_gui_batch_callback_streams_before_return_and_finishes_with_review(self):
        from pdf2zh.gui import (
            begin_live_progress,
            poll_live_progress,
            translate_file_live,
        )
        from pdf2zh.retain_quality import atomic_json

        request = SimpleNamespace(session_hash="progress-regression")
        frames = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "paper.pdf"
            with fitz.open() as doc:
                doc.new_page().insert_text((40, 50), "A test paper.")
                doc.save(source)

            def adapter(source, output, translator, **options):
                callback = options["progress"]
                for n in (0, 1, 2, 3):
                    callback.detail(
                        stage="translate",
                        completed=n,
                        total=3,
                        page=1,
                        pages=1,
                        pages_completed=int(n == 3),
                        message="真实回调计数",
                    )
                    callback(0.1 + 0.65 * n / 3)
                    frames.append(poll_live_progress(request)[0])
                callback.detail(stage="render", message="排版中")
                frames.append(poll_live_progress(request)[0])
                mono, dual = output / "mono.pdf", output / "dual.pdf"
                shutil.copyfile(source, mono)
                shutil.copyfile(source, dual)
                atomic_json(
                    output / "quality-report.json",
                    {"export_status": "review_required", "pages": []},
                )
                atomic_json(
                    output / "retain-report.json",
                    {
                        "cache": {"translation_hits": 0},
                        "quality": {"inline_formulas": 0, "warnings": []},
                    },
                )
                return {"mono": mono, "dual": dual}

            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                begin_live_progress(request)
                with patch("pdf2zh.retain_backend.translate_retain", adapter):
                    response = translate_file_live(
                        "File",
                        [str(source)],
                        "",
                        "Ollama",
                        "English",
                        "Simplified Chinese",
                        "All",
                        "",
                        "",
                        "1",
                        False,
                        True,
                        "",
                        "retain",
                        "side_by_side",
                        False,
                        "",
                        {},
                        "http://127.0.0.1:11436",
                        "test-only",
                        "",
                        "",
                        "",
                        "",
                        request,
                    )
                self.assertTrue(Path(response[0]["value"]).exists())
                self.assertIn("段落 0 / 3", frames[0])
                self.assertIn("段落 1 / 3", frames[1])
                self.assertIn("段落 2 / 3", frames[2])
                self.assertIn("段落 3 / 3", frames[3])
                self.assertIn("排版与生成文档", frames[4])
                final = poll_live_progress(request)
                self.assertIn("完成 · 待复核", final[0])
                self.assertFalse(final[2]["interactive"])
                self.assertTrue(final[1]["interactive"])
            finally:
                os.chdir(old_cwd)
                progress_registry.entries.pop(request.session_hash, None)

    def test_gui_failed_batch_returns_diagnostics_and_hides_zotero(self):
        from pdf2zh.gui import (
            begin_live_progress,
            translate_file_live,
            load_quality_panel,
        )
        from pdf2zh.retain_quality import atomic_json

        request = SimpleNamespace(session_hash="progress-failed-report")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "paper.pdf"
            with fitz.open() as doc:
                doc.new_page().insert_text((40, 50), "A test paper.")
                doc.save(source)

            def adapter(source, output, translator, **options):
                callback = options["progress"]
                callback.detail(
                    stage="translate", completed=2, total=2, failed_blocks=1
                )
                atomic_json(
                    output / "quality-report.json",
                    {
                        "hard_failure": True,
                        "pages": [
                            {
                                "page": 1,
                                "status": "needs_human",
                                "issues": [
                                    {
                                        "paragraph_id": "p1-b0-g0",
                                        "type": "protected_token_mismatch",
                                        "severity": "critical",
                                    }
                                ],
                            }
                        ],
                    },
                )
                raise ValueError("保护标记损坏，导出已阻止")

            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                begin_live_progress(request)
                with patch("pdf2zh.retain_backend.translate_retain", adapter):
                    result = translate_file_live(
                        "File",
                        [str(source)],
                        "",
                        "Ollama",
                        "English",
                        "Simplified Chinese",
                        "All",
                        "",
                        "",
                        "1",
                        False,
                        True,
                        "",
                        "retain",
                        "side_by_side",
                        False,
                        "",
                        {},
                        "http://127.0.0.1:11436",
                        "pdfmathtranslate-hymt2-fast:latest",
                        "",
                        "",
                        "",
                        "",
                        request,
                    )
                self.assertIsNone(result[0]["value"])
                self.assertIn("处理失败", result[3]["value"])
                self.assertNotIn("PDF 已生成", result[3]["value"])
                self.assertFalse(result[8]["visible"])
                self.assertFalse(result[9]["visible"])
                self.assertEqual(len(result[7]), 1)
                text, download, choices = load_quality_panel(result[7])
                self.assertNotIn("质检阻止导出", text)
                self.assertFalse(download["visible"])
                self.assertEqual(choices["choices"], [])
                self.assertNotIn(
                    "公式/保护标记损坏",
                    progress_html(
                        progress_registry.get(request.session_hash).snapshot()
                    ),
                )
                report = json.loads(Path(result[4]["value"]).read_text())
                self.assertEqual(report["批次状态"], "处理失败")
            finally:
                os.chdir(old_cwd)
                progress_registry.entries.pop(request.session_hash, None)

    def test_gui_validation_error_releases_start_button(self):
        from pdf2zh.gui import (
            begin_live_progress,
            poll_live_progress,
            translate_file_live,
        )

        request = SimpleNamespace(session_hash="progress-invalid")
        begin_live_progress(request)
        try:
            with self.assertRaises(Exception):
                translate_file_live(
                    "File",
                    [],
                    "",
                    "Ollama",
                    "English",
                    "Simplified Chinese",
                    "All",
                    "",
                    "",
                    "1",
                    False,
                    True,
                    "",
                    "retain",
                    "side_by_side",
                    False,
                    "",
                    {},
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    request,
                )
            ui = poll_live_progress(request)
            self.assertIn("处理失败", ui[0])
            self.assertTrue(ui[1]["interactive"])
            self.assertFalse(ui[2]["interactive"])
        finally:
            progress_registry.entries.pop(request.session_hash, None)

    def test_cancel_is_session_scoped_and_retains_last_confirmed_progress(self):
        from pdf2zh.gui import (
            begin_live_progress,
            cancel_live_translation,
            poll_live_progress,
            cancellation_event_map,
        )
        from threading import Event

        request = SimpleNamespace(session_hash="progress-cancel")
        other = SimpleNamespace(session_hash="progress-other")
        begin_live_progress(request)
        begin_live_progress(other)
        tracker = progress_registry.get(request.session_hash)
        tracker(0.35)
        event = Event()
        cancellation_event_map["test-cancel"] = event
        try:
            cancel_live_translation({"session_id": "test-cancel"}, request)
            self.assertTrue(event.is_set())
            self.assertTrue(tracker.cancel_requested)
            self.assertTrue(tracker.cancel_event.is_set())
            self.assertFalse(progress_registry.get(other.session_hash).cancel_requested)
            self.assertIn("正在取消", poll_live_progress(request)[0])
            self.assertFalse(poll_live_progress(request)[2]["interactive"])
            tracker.finish("cancelled", "结果已保留")
            self.assertIn('aria-valuenow="35"', poll_live_progress(request)[0])
        finally:
            cancellation_event_map.pop("test-cancel", None)
            progress_registry.entries.pop(request.session_hash, None)
            progress_registry.entries.pop(other.session_hash, None)

    def test_quality_restore_uses_batch_writer_output_root(self):
        from pdf2zh.gui import restore_latest_quality_panel, translation_output_root
        from pdf2zh.retain_quality import atomic_json

        with tempfile.TemporaryDirectory() as folder:
            old_cwd = Path.cwd()
            try:
                os.chdir(folder)
                out = translation_output_root() / "batch-test" / "paper"
                out.mkdir(parents=True)
                mono = out / "paper.retain.mono.待复核.pdf"
                dual = out / "paper.retain.dual.待复核.pdf"
                mono.write_bytes(b"%PDF")
                dual.write_bytes(b"%PDF")
                atomic_json(
                    out / "quality-report.json", {"hard_failure": False, "pages": []}
                )
                atomic_json(out / "retain-spec.json", {"pages": {}})
                batch = out.parent
                atomic_json(
                    batch / "批次结果.json",
                    {
                        "论文结果": [
                            {
                                "源文件": "paper.pdf",
                                "单语 PDF": str(mono),
                                "双语 PDF": str(dual),
                                "质量与耗时": {
                                    "quality_report": str(out / "quality-report.json")
                                },
                            }
                        ]
                    },
                )
                restored = restore_latest_quality_panel()
                self.assertEqual(len(restored[3]), 1)
                self.assertEqual(restored[3][0]["mono"], str(mono.resolve()))
            finally:
                os.chdir(old_cwd)

    def test_candidate_and_visual_cancel_control_is_not_disabled_by_idle_timer(self):
        from pdf2zh.gui import poll_live_progress, cancellation_event_map
        from threading import Event

        request = SimpleNamespace(session_hash="progress-review")
        cancellation_event_map["review-event"] = Event()
        try:
            ui = poll_live_progress(request, {"session_id": "review-event"})
            self.assertFalse(ui[1]["interactive"])
            self.assertTrue(ui[2]["interactive"])
            cancellation_event_map.pop("review-event")
            self.assertFalse(
                poll_live_progress(request, {"session_id": "review-event"})[2][
                    "interactive"
                ]
            )
        finally:
            cancellation_event_map.pop("review-event", None)


if __name__ == "__main__":
    unittest.main()
