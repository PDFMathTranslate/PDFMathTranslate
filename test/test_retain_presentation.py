import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from pdf2zh.retain_presentation import (
    current_result_items,
    import_available,
    issue_label,
    quality_state,
    read_quality_state,
    result_downloads,
    result_report,
)
from pdf2zh.zotero import ZoteroClient, ZoteroError


class CurrentResultTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.paper = self.root / "001-paper"
        self.paper.mkdir()
        self.old = self.paper / "old.pdf"
        self.new = self.paper / "current.待复核.pdf"
        self.old.write_bytes(b"%PDF-1.4\nold")
        self.new.write_bytes(b"%PDF-1.4\ncurrent")
        self.items = [{"source": "paper.pdf", "mono": str(self.old), "dual": None}]
        (self.paper / "retain-spec.json").write_text(
            json.dumps({"mono": str(self.new)})
        )
        self.write_report(
            {"hard_failure": False, "export_status": "review_required", "pages": []}
        )

    def write_report(self, report):
        (self.paper / "quality-report.json").write_text(json.dumps(report))

    def test_current_spec_replaces_old_download_after_candidate(self):
        current = current_result_items(self.items)
        self.assertEqual(current[0]["mono"], str(self.new))
        self.assertEqual(current[0]["status"], "review_required")
        self.assertEqual(self.items[0]["mono"], str(self.old))

    def test_hard_issue_overrides_stale_success_flags(self):
        self.write_report(
            {
                "hard_failure": False,
                "export_status": "rules_pass",
                "pages": [{"issues": [{"type": "chemical_charge_mismatch"}]}],
            }
        )
        item = current_result_items(self.items)[0]
        self.assertIsNone(item["mono"])
        self.assertEqual(item["diagnostic_dir"], str(self.paper))
        self.assertFalse(import_available(self.items, True))

    def test_review_confirmation_changes_import_availability(self):
        self.assertFalse(import_available(self.items))
        self.assertTrue(import_available(self.items, True))

    def test_rule_pass_enables_import(self):
        self.write_report(
            {"hard_failure": False, "export_status": "rules_pass", "pages": []}
        )
        self.assertTrue(import_available(self.items))

    def test_malformed_report_is_blocked(self):
        for value in ([], {"pages": [None]}, {"pages": None}):
            self.write_report(value)
            self.assertEqual(read_quality_state(self.paper), "blocked")

    def test_missing_retain_report_blocks_exports(self):
        (self.paper / "quality-report.json").unlink()
        self.assertEqual(read_quality_state(self.paper), "blocked")
        self.assertFalse(import_available(self.items, True))

    def test_invalid_quality_report_clears_gui_downloads(self):
        from pdf2zh.gui import refresh_quality_panel

        self.write_report({"pages": [None]})
        panel = refresh_quality_panel(self.items)
        self.assertIn("质量报告无法读取", panel[0])
        self.assertIsNone(panel[4]["value"])
        self.assertFalse(panel[8]["interactive"])

    def test_current_report_keeps_other_failed_papers(self):
        original = {
            "论文结果": [
                {"源文件": "paper.pdf", "单语 PDF": str(self.old), "状态": "success"},
                {"源文件": "failed.pdf", "状态": "failed", "错误": "diagnostic"},
            ]
        }
        (self.root / "批次结果.json").write_text(json.dumps(original))
        report = json.loads(
            Path(result_report(current_result_items(self.items))).read_text()
        )
        self.assertEqual(report["总数"], 2)
        self.assertEqual(report["失败数"], 1)
        self.assertEqual(report["批次状态"], "部分失败")
        self.assertEqual(report["论文结果"][1]["错误"], "diagnostic")

    def test_current_report_preserves_timing_and_terminology(self):
        original = {
            "总耗时秒": 42,
            "论文结果": [
                {
                    "源文件": "paper.pdf",
                    "质量与耗时": {"seconds": 10},
                    "术语提取": {"count": 12},
                }
            ],
        }
        (self.root / "批次结果.json").write_text(json.dumps(original))
        report = json.loads(
            Path(result_report(current_result_items(self.items))).read_text()
        )
        self.assertEqual(report["总耗时秒"], 42)
        self.assertEqual(report["论文结果"][0]["术语提取"], {"count": 12})
        self.assertEqual(report["论文结果"][0]["质量与耗时"], {"seconds": 10})
        self.assertEqual(report["论文结果"][0]["单语 PDF"], str(self.new))
        self.assertEqual(report["待复核数"], 1)

    def test_changing_paragraph_resets_candidate_actions(self):
        from pdf2zh.gui import reset_candidate_panel

        reset = reset_candidate_panel("a different paragraph")
        self.assertIsNone(reset[0])
        self.assertEqual(reset[1], "")
        self.assertTrue(reset[2]["interactive"])
        self.assertFalse(reset[3]["interactive"])
        self.assertFalse(reset[4]["interactive"])

    def test_external_spec_path_is_not_downloaded(self):
        external = self.root / "outside.pdf"
        external.write_bytes(b"%PDF-1.4")
        (self.paper / "retain-spec.json").write_text(
            json.dumps({"mono": str(external)})
        )
        self.assertIsNone(current_result_items(self.items)[0]["mono"])

    def test_archives_rebuild_from_current_snapshot(self):
        other = self.root / "002-paper"
        other.mkdir()
        pdf = other / "other.pdf"
        pdf.write_bytes(b"%PDF-1.4\nsecond")
        items = current_result_items(self.items) + [{"mono": str(pdf), "dual": None}]
        archive = result_downloads(items)["mono"]
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(
                z.read("001-paper/current.待复核.pdf"), self.new.read_bytes()
            )
            self.assertNotIn("001-paper/old.pdf", z.namelist())
        self.new.write_bytes(b"%PDF-1.4\nrevised")
        result_downloads(items)
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(
                z.read("001-paper/current.待复核.pdf"), self.new.read_bytes()
            )

    def test_pending_visual_review_remains_review_required(self):
        self.assertEqual(
            quality_state({"pages": [{"issues": [], "visual_status": "pending"}]}),
            "review_required",
        )

    def test_new_issue_labels_are_localized(self):
        for kind in (
            "chemical_charge_mismatch",
            "added_formula_delimiters",
            "preserved_text_covered",
        ):
            self.assertNotEqual(issue_label(kind), "其他质检问题")
            self.assertNotIn(kind, issue_label(kind))

    def test_zotero_review_gate_runs_before_connection(self):
        client = ZoteroClient()
        with (
            patch("pdf2zh.zotero.OUTPUT_ROOT", self.root),
            patch.object(client, "_connect") as connect,
        ):
            with self.assertRaisesRegex(ZoteroError, "核对待复核"):
                client.import_pdfs(self.items, "mono")
            connect.assert_not_called()

    def test_zotero_blocked_gate_cannot_be_bypassed_by_confirmation(self):
        self.write_report(
            {"hard_failure": True, "export_status": "blocked", "pages": []}
        )
        client = ZoteroClient()
        with (
            patch("pdf2zh.zotero.OUTPUT_ROOT", self.root),
            patch.object(client, "_connect") as connect,
        ):
            with self.assertRaises(ZoteroError):
                client.import_pdfs(self.items, "mono", review_confirmed=True)
            connect.assert_not_called()

    def test_zotero_confirmed_import_uses_current_file(self):
        client = ZoteroClient()
        with (
            patch("pdf2zh.zotero.OUTPUT_ROOT", self.root),
            patch.object(client, "_connect"),
            patch.object(client, "_authorize"),
            patch.object(
                client, "_create_attachment_records", return_value=[]
            ) as create,
        ):
            client.import_pdfs(self.items, "mono", review_confirmed=True)
            self.assertEqual(create.call_args.args[0][0]["path"], self.new)
