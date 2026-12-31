import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from pdf2zh.retain_direct import write_direct_export
from pdf2zh.retain_presentation import (
    current_result_items,
    import_available,
    read_quality_state,
    result_downloads,
)
from pdf2zh.retain_supervision import latest_quality_items


class DirectPresentationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / "outputs" / "翻译结果"
        self.batch = self.root / "batch-direct"
        self.paper = self.batch / "001-paper"
        self.paper.mkdir(parents=True)
        self.mono = self.paper / "paper.mono.pdf"
        self.dual = self.paper / "paper.dual.pdf"
        self.mono.write_bytes(b"%PDF-1.4\nmono")
        self.dual.write_bytes(b"%PDF-1.4\ndual")
        self.spec = {
            "delivery_mode": "direct",
            "mono": str(self.mono),
            "dual": str(self.dual),
            "source_sha256": "source-hash",
        }
        self.record = write_direct_export(self.spec, self.paper)

    def add_old_blocked_report(self):
        (self.paper / "quality-report.json").write_text(
            json.dumps({"hard_failure": True, "export_status": "blocked", "pages": []})
        )

    def test_direct_delivery_ignores_old_block_and_downloads_both_pdfs(self):
        self.add_old_blocked_report()
        self.assertEqual(read_quality_state(self.paper), "unverified")
        items = current_result_items(
            [
                {
                    "source": "paper.pdf",
                    "mono": str(self.paper / "old.mono.pdf"),
                    "dual": str(self.paper / "old.dual.pdf"),
                }
            ]
        )
        self.assertEqual(items[0]["quality_state"], "unverified")
        self.assertEqual(items[0]["status"], "success")
        self.assertEqual(items[0]["mono"], self.record["mono"])
        self.assertEqual(items[0]["dual"], self.record["dual"])
        self.assertTrue(import_available(items))
        archives = result_downloads(items)
        self.assertEqual(archives["mono"], self.record["mono"])
        self.assertEqual(archives["dual"], self.record["dual"])

    def test_direct_download_rebuilds_batch_zip(self):
        second = self.batch / "002-paper-two"
        second.mkdir()
        mono = second / "two.mono.pdf"
        dual = second / "two.dual.pdf"
        mono.write_bytes(b"%PDF-1.4\nmono-two")
        dual.write_bytes(b"%PDF-1.4\ndual-two")
        write_direct_export(
            {"delivery_mode": "direct", "mono": str(mono), "dual": str(dual)}, second
        )
        items = current_result_items(
            [
                {"source": "paper.pdf", "mono": str(self.mono), "dual": str(self.dual)},
                {"source": "paper-two.pdf", "mono": str(mono), "dual": str(dual)},
            ]
        )
        archives = result_downloads(items)
        with zipfile.ZipFile(archives["mono"]) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"001-paper/paper.mono.pdf", "002-paper-two/two.mono.pdf"},
            )

    def test_invalid_direct_record_cannot_fall_back_to_old_pdf(self):
        self.add_old_blocked_report()
        self.mono.write_bytes(b"%PDF-1.4\ntampered")
        items = current_result_items(
            [{"source": "paper.pdf", "mono": str(self.mono), "dual": str(self.dual)}]
        )
        self.assertEqual(read_quality_state(self.paper), "blocked")
        self.assertIsNone(items[0]["mono"])
        self.assertIsNone(items[0]["dual"])
        self.assertEqual(items[0]["status"], "failed")
        self.assertFalse(import_available(items))

    def test_broken_direct_spec_with_manifest_cannot_fall_back_to_old_success(self):
        self.add_old_blocked_report()
        (self.paper / "quality-report.json").write_text(
            json.dumps(
                {
                    "hard_failure": False,
                    "export_status": "rules_pass",
                    "pages": [{"page": 1, "status": "rules_pass", "issues": []}],
                }
            )
        )
        (self.paper / "retain-spec.json").write_text("{ broken direct spec")
        items = current_result_items(
            [{"source": "paper.pdf", "mono": str(self.mono), "dual": str(self.dual)}]
        )
        self.assertEqual(items[0]["status"], "failed")
        self.assertEqual(items[0]["quality_state"], "blocked")
        self.assertIsNone(items[0]["mono"])
        self.assertIsNone(items[0]["dual"])

    def test_failed_new_attempt_does_not_restore_preceding_success(self):
        self.add_old_blocked_report()
        (self.paper / "direct-export.json").write_text(
            json.dumps(
                {
                    "schema": "retain-direct-export-v1",
                    "delivery_mode": "direct",
                    "export_status": "processing",
                    "artifacts": {},
                }
            )
        )
        items = current_result_items(
            [
                {
                    "source": "paper.pdf",
                    "mono": str(self.mono),
                    "dual": str(self.dual),
                    "status": "failed",
                    "error": "render failed",
                    "delivery_mode": "direct",
                }
            ]
        )
        self.assertEqual(items[0]["status"], "failed")
        self.assertEqual(items[0]["quality_state"], "blocked")
        self.assertIsNone(items[0]["mono"])
        self.assertIsNone(items[0]["dual"])

    def test_failed_direct_attempt_skips_default_quality_panel(self):
        from pdf2zh.gui import refresh_quality_panel

        self.mono.write_bytes(b"%PDF-1.4\ntampered")
        item = {
            "source": "paper.pdf",
            "mono": None,
            "dual": None,
            "diagnostic_dir": str(self.paper),
            "status": "failed",
            "delivery_mode": "direct",
            "error": "render failed",
        }
        with patch(
            "pdf2zh.retain_supervision.inspect_outputs",
            side_effect=AssertionError("direct failure must skip review"),
        ):
            panel = refresh_quality_panel([item], inspect_legacy=False)
        self.assertIn("直接导出失败 1 篇", panel[15]["value"])
        self.assertIsNone(panel[4]["value"])

    def test_empty_default_refresh_skips_quality_inspection(self):
        from pdf2zh.gui import refresh_quality_panel

        with patch(
            "pdf2zh.retain_supervision.inspect_outputs",
            side_effect=AssertionError("empty direct-mode refresh must skip review"),
        ):
            panel = refresh_quality_panel([], inspect_legacy=False)
        self.assertEqual(panel[0], "没有可下载的 PDF。")
        self.assertIsNone(panel[4]["value"])

    def test_latest_batch_restore_uses_direct_record_before_old_quality_paths(self):
        self.add_old_blocked_report()
        batch_report = self.batch / "批次结果.json"
        batch_report.write_text(
            json.dumps(
                {
                    "论文结果": [
                        {
                            "源文件": "paper.pdf",
                            "状态": "failed",
                            "诊断目录": str(self.paper),
                            "单语 PDF": str(self.paper / "old.mono.pdf"),
                            "双语 PDF": str(self.paper / "old.dual.pdf"),
                            "质量与耗时": {
                                "quality_report": str(
                                    self.paper / "quality-report.json"
                                )
                            },
                        }
                    ]
                }
            )
        )
        restored = latest_quality_items(self.root)
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0]["quality_state"], "unverified")
        self.assertEqual(restored[0]["status"], "success")
        self.assertEqual(restored[0]["mono"], self.record["mono"])
        self.assertEqual(restored[0]["dual"], self.record["dual"])

    def test_gui_refresh_skips_quality_inspection_and_keeps_preview_and_downloads(self):
        self.add_old_blocked_report()
        from pdf2zh.gui import refresh_quality_panel

        with patch(
            "pdf2zh.retain_supervision.inspect_outputs",
            side_effect=AssertionError("direct export must skip review"),
        ):
            panel = refresh_quality_panel(
                [
                    {
                        "source": "paper.pdf",
                        "mono": str(self.mono),
                        "dual": str(self.dual),
                    }
                ]
            )
        self.assertEqual(panel[0]["value"], "PDF 已生成，可直接下载。")
        self.assertFalse(panel[0]["visible"])
        self.assertEqual(panel[4]["value"], str(self.mono.resolve()))
        self.assertEqual(panel[5], str(self.mono.resolve()))
        self.assertEqual(panel[6]["value"], str(self.dual.resolve()))
        self.assertTrue(panel[8]["interactive"])
        self.assertNotIn("待复核", panel[15]["value"])


if __name__ == "__main__":
    unittest.main()
