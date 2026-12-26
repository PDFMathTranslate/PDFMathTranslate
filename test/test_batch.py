import json
import threading
import tempfile
import unittest
import zipfile
from pathlib import Path

from pdf2zh.batch import BatchCancelled, batch_translate


def _write_translations(source: Path, output_dir: Path):
    mono = output_dir / f"{source.stem}-mono.pdf"
    dual = output_dir / f"{source.stem}-dual.pdf"
    mono.write_bytes(b"mono:" + source.read_bytes())
    dual.write_bytes(b"dual:" + source.read_bytes())
    return {"mono": mono, "dual": dual}


def _source(directory: Path, name: str, content: bytes = b"source") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(content)
    return path


class TestBatchTranslation(unittest.TestCase):
    def test_quality_blocked_pdfs_are_not_added_to_archives(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = _source(root / "input", "paper.pdf")

            def translate(source, output_dir):
                files = _write_translations(source, output_dir)
                (output_dir / "quality-report.json").write_text(
                    json.dumps(
                        {
                            "hard_failure": False,
                            "export_status": "rules_pass",
                            "pages": [
                                {"issues": [{"type": "chemical_charge_mismatch"}]}
                            ],
                        }
                    )
                )
                return files

            result = batch_translate([source], translate, root / "output")
            self.assertEqual(result.items[0].status, "failed")
            self.assertIsNone(result.items[0].mono_pdf)
            with zipfile.ZipFile(result.mono_zip) as archive:
                self.assertEqual(archive.namelist(), [])

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_same_named_papers_are_isolated_and_archives_only_translations(self):
        tmp_path = self.tmp_path
        first = _source(tmp_path / "input-a", "paper.pdf", b"first")
        second = _source(tmp_path / "input-b", "paper.pdf", b"second")
        result = batch_translate(
            [first, second], _write_translations, tmp_path / "output"
        )

        self.assertEqual([item.status for item in result.items], ["success", "success"])
        self.assertNotEqual(result.items[0].output_dir, result.items[1].output_dir)
        self.assertEqual(result.items[0].mono_pdf.read_bytes(), b"mono:first")
        self.assertEqual(result.items[1].mono_pdf.read_bytes(), b"mono:second")

        with zipfile.ZipFile(result.mono_zip) as archive:
            names = archive.namelist()
            self.assertEqual(len(names), 2)
            self.assertTrue(names[0].startswith("001-paper/"))
            self.assertTrue(names[1].startswith("002-paper/"))
            self.assertTrue(all(name.endswith("-mono.pdf") for name in names))
            self.assertTrue(all("source" not in name.lower() for name in names))

        with zipfile.ZipFile(result.dual_zip) as archive:
            self.assertEqual(len(archive.namelist()), 2)
            self.assertTrue(
                all(name.endswith("-dual.pdf") for name in archive.namelist())
            )

        report = json.loads(result.result_json.read_text(encoding="utf-8"))
        self.assertEqual(report["成功数"], 2)
        self.assertEqual(report["论文结果"][0]["状态"], "success")

    def test_failed_paper_is_recorded_and_later_papers_continue(self):
        tmp_path = self.tmp_path
        sources = [_source(tmp_path / f"input-{i}", f"paper-{i}.pdf") for i in range(3)]
        attempted = []

        def translate(source, output_dir):
            attempted.append(source.name)
            if source == sources[1]:
                raise RuntimeError("stub failure")
            return _write_translations(source, output_dir)

        result = batch_translate(sources, translate, tmp_path / "output")

        self.assertEqual(attempted, [source.name for source in sources])
        self.assertEqual(
            [item.status for item in result.items], ["success", "failed", "success"]
        )
        self.assertIn("stub failure", result.items[1].error)
        with zipfile.ZipFile(result.mono_zip) as archive:
            names = archive.namelist()
            self.assertEqual(len(names), 2)
            self.assertFalse(any("paper-1" in name for name in names))

    def test_cancel_event_finalizes_partial_result_and_marks_pending_items(self):
        tmp_path = self.tmp_path
        sources = [_source(tmp_path / f"input-{i}", f"paper-{i}.pdf") for i in range(3)]
        cancel_event = threading.Event()

        def progress(event):
            if event.status == "success" and event.current_index == 1:
                cancel_event.set()

        with self.assertRaises(BatchCancelled) as exc_info:
            batch_translate(
                sources,
                _write_translations,
                tmp_path / "output",
                progress_callback=progress,
                cancel_event=cancel_event,
            )

        result = exc_info.exception.result
        self.assertTrue(result.cancelled)
        self.assertEqual(
            [item.status for item in result.items],
            ["success", "cancelled", "cancelled"],
        )
        self.assertTrue(result.result_json.is_file())
        with zipfile.ZipFile(result.mono_zip) as archive:
            self.assertEqual(len(archive.namelist()), 1)

    def test_progress_callback_can_cancel_before_next_paper(self):
        tmp_path = self.tmp_path
        sources = [_source(tmp_path / f"input-{i}", f"paper-{i}.pdf") for i in range(3)]

        def progress(event):
            if event.status == "starting" and event.current_index == 2:
                return False
            return None

        with self.assertRaises(BatchCancelled) as exc_info:
            batch_translate(
                sources,
                _write_translations,
                tmp_path / "output",
                progress_callback=progress,
            )

        self.assertEqual(
            [item.status for item in exc_info.exception.result.items],
            ["success", "cancelled", "cancelled"],
        )
