"""Regression coverage for retained translation review and human acceptance.

All translation and vision calls in this file are deterministic fakes. The
tests use temporary PDFs and never start a model, GUI, or Zotero import.
"""

import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fitz
from PIL import Image

from pdf2zh.retain_audit import build_ledger, choose_visual_pages
from pdf2zh.retain_backend import extract_local_items, file_digest
from pdf2zh.retain_quality import atomic_json, digest
from pdf2zh.retain_vision import ReviewImage, VisionSession, validate_review_json
from pdf2zh.retain_supervision import (
    add_candidate_review_focus,
    candidate_review_guidance,
    candidate_review_text,
    repair_outputs,
    resolve_candidate,
    review_outputs,
    review_tasks,
    semantic_candidate,
)


class RetainSupervisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pressure_reader_patch = patch(
            "pdf2zh.retain_resources.read_system_memory_pressure", return_value=1
        )
        self.pressure_reader_patch.start()
        self.addCleanup(self.pressure_reader_patch.stop)
        self.phase_lease_patch = patch(
            "pdf2zh.retain_resources.PhaseLease",
            side_effect=lambda **_kwargs: nullcontext(),
        )
        self.phase_lease_patch.start()
        self.addCleanup(self.phase_lease_patch.stop)
        self.out = self.root / "result"
        self.out.mkdir()
        self.source = self.root / "source.pdf"
        self._write_pdf(self.source, ["Cells survived after 24 hours."])
        self.mono = self.out / "paper.retain.mono.pdf"
        self.dual = self.out / "paper.retain.dual.pdf"
        self._write_pdf(self.mono, ["Translated page."])
        self._write_pdf(self.dual, ["Translated page."])
        self.item = {
            "item_id": "p1-b0-g0",
            "page_idx": 0,
            "source_text": "Cells survived after 24 hours.",
            "translated_text": "细胞在24小时后仍然存活。",
            "bbox": [40, 40, 340, 58],
            "layout_role": "paragraph",
            "inline_math": [],
            "quality": {"warnings": []},
        }
        self.spec = {
            "source": str(self.source),
            "source_sha256": file_digest(self.source),
            "mono": str(self.mono),
            "dual": str(self.dual),
            "pages": {"0": [self.item]},
            "preserved_regions": [],
        }
        atomic_json(self.out / "retain-spec.json", self.spec)
        atomic_json(
            self.out / "quality-report.json",
            {
                "hard_failure": False,
                "export_status": "review_required",
                "pages": [
                    {
                        "page": 1,
                        "status": "needs_visual",
                        "visual_status": "not_reviewed",
                        "issues": [],
                        "rendered_paragraphs": [
                            {
                                "paragraph_id": self.item["item_id"],
                                "actual_bbox": self.item["bbox"],
                            }
                        ],
                    }
                ],
            },
        )
        self.zotero_items = [{"mono": str(self.mono), "dual": str(self.dual)}]

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write_pdf(path, lines):
        with fitz.open() as doc:
            for number, text in enumerate(lines):
                page = doc.new_page()
                page.insert_text((40, 52), text, fontsize=11)
            doc.save(path)

    def _choice(self):
        return f"{self.out}::{self.item['item_id']}"

    def test_candidate_prompt_adds_audit_focus_and_preserves_existing_prompt(self):
        item = {"source_text": "Use a non-radioactive-labelled RNA pool without dye."}
        guidance = candidate_review_guidance(
            item, [{"type": "negation_requires_review"}]
        )
        self.assertIn("non-radioactive-labelled", guidance)
        self.assertIn("不能译为“放射性标记的”", guidance)

        class PromptTranslator:
            def prompt(self, text, prompt_template=None):
                return [{"role": "user", "content": f"CUSTOM PROMPT\n{text}"}]

        translator = PromptTranslator()
        add_candidate_review_focus(translator, guidance)
        messages = translator.prompt("source paragraph")
        self.assertEqual(messages[0], {"role": "system", "content": guidance})
        self.assertEqual(
            messages[1], {"role": "user", "content": "CUSTOM PROMPT\nsource paragraph"}
        )

    def test_candidate_review_text_is_human_readable_and_marks_pending_state(self):
        text = candidate_review_text(
            {
                "paragraph_id": "p9-b4-g0",
                "source": "non-radioactive RNA",
                "original_translation": "放射性RNA",
                "candidate": "非放射性RNA",
                "evidence": [
                    {
                        "source_page": 9,
                        "type": "negation_requires_review",
                        "severity": "warning",
                        "expected_behavior": "保留否定关系。",
                    }
                ],
                "quality": {"errors": []},
            }
        )
        self.assertIn("【原文】", text)
        self.assertIn("【当前译文】", text)
        self.assertIn("【重译候选】", text)
        self.assertIn("第 9 页 · 否定语义", text)
        self.assertIn("尚未替换", text)
        self.assertNotIn('"paragraph_id"', text)

    def test_candidate_guidance_focuses_on_incubation_evidence(self):
        guidance = candidate_review_guidance(
            {"source_text": "Samples were incubated for 6 h at 37 °C."},
            [{"type": "incubation_conditions_requires_review"}],
        )
        self.assertIn("孵育", guidance)
        self.assertIn("温度", guidance)
        self.assertIn("时间", guidance)

    def _pending_candidate(self, *, candidate_text=None):
        import uuid
        from pdf2zh.retain_quality import translate_checked
        import re

        class CandidateTranslator:
            def do_translate(self, text):
                return "候选译文保持" + "".join(re.findall(r"\{v\d+\}", text)) + "。"

        checked_text, quality = translate_checked(
            self.item["source_text"], CandidateTranslator()
        )

        identifier = uuid.uuid4().hex
        record = {
            "id": identifier,
            "paragraph_id": self.item["item_id"],
            "source": self.item["source_text"],
            "original_translation": self.item["translated_text"],
            "candidate": checked_text if candidate_text is None else candidate_text,
            "quality": quality,
            "source_sha256": self.spec["source_sha256"],
            "base_digest": digest(self.item),
            "status": "pending",
            "evidence": [],
        }
        atomic_json(self.out / "semantic-candidates" / f"{identifier}.json", record)
        return identifier

    def _accept_candidate_with_clean_qa(
        self, identifier=None, *, expected_status="accepted"
    ):
        """Accept a synthetic candidate through the renderer boundary only."""
        identifier = identifier or self._pending_candidate()

        def render_rules_passed_candidate(spec, _output, _cancel):
            Path(spec["mono"]).write_bytes(b"accepted candidate mono")
            Path(spec["dual"]).write_bytes(b"accepted candidate dual")
            page_report = {
                "page": 1,
                "status": "rules_pass",
                "visual_status": "not_reviewed",
                "label": "通过规则检查（不代表语义正确）",
                "issues": [],
            }
            target = Path(spec["mono"]).parent
            atomic_json(
                target / "quality-report.json",
                {
                    "hard_failure": False,
                    "export_status": "rules_pass",
                    "pages": [page_report],
                },
            )
            atomic_json(
                target / "page-quality/page-0001/quality-report.json", page_report
            )

        cache = self.root / "isolated-global-cache"
        with (
            patch(
                "pdf2zh.retain_backend._run_renderer",
                side_effect=render_rules_passed_candidate,
            ),
            patch("pdf2zh.retain_backend.cache_root", return_value=cache),
        ):
            result = resolve_candidate(
                self._choice(), self.zotero_items, identifier, accept=True
            )
        self.assertEqual(result["status"], expected_status)
        return identifier, cache

    def test_candidate_numeric_damage_is_blocked_before_renderer(self):
        identifier = self._pending_candidate(candidate_text="候选译文保持48小时。")
        with patch("pdf2zh.retain_backend._run_renderer") as renderer:
            result = resolve_candidate(
                self._choice(), self.zotero_items, identifier, accept=True
            )
        self.assertEqual(result["status"], "blocked")
        renderer.assert_not_called()
        stored = json.loads(
            (self.out / "semantic-candidates" / f"{identifier}.json").read_text()
        )
        self.assertEqual(stored["status"], "pending")
        self.assertFalse((self.out / "accepted-translations").exists())

    def test_second_pdf_failure_rolls_back_pdfs_reports_candidate_and_cache(self):
        identifier = self._pending_candidate()
        before = {
            p: p.read_bytes()
            for p in [
                self.mono,
                self.dual,
                self.out / "retain-spec.json",
                self.out / "quality-report.json",
                self.out / "semantic-candidates" / f"{identifier}.json",
            ]
        }
        items = json.loads(json.dumps(self.zotero_items))
        replace = Path.replace

        def fail_dual(path, destination):
            if path.name == "publish.dual.pdf":
                raise OSError("injected dual publication failure")
            return replace(path, destination)

        with patch.object(Path, "replace", fail_dual):
            _, cache = self._accept_candidate_with_clean_qa(
                identifier, expected_status="failed"
            )
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        self.assertEqual(self.zotero_items, items)
        self.assertFalse(list((self.out / "accepted-translations").glob("*.json")))
        self.assertFalse(list(cache.glob("confirmed-translations/*.json")))
        self.assertFalse(list(self.out.glob("*.待复核.pdf")))
        target = self.out / "confirmed-versions" / identifier
        self.assertEqual(
            (target / "confirmed.mono.pdf").read_bytes(), b"accepted candidate mono"
        )
        self.assertEqual(
            (target / "confirmed.dual.pdf").read_bytes(), b"accepted candidate dual"
        )

    def test_metadata_write_failure_restores_prior_reports_and_confirmed_cache(self):
        identifier = self._pending_candidate()
        candidate_path = self.out / "semantic-candidates" / f"{identifier}.json"
        candidate = json.loads(candidate_path.read_text())
        candidate["inference"] = {"model": "synthetic-review-fixture"}
        atomic_json(candidate_path, candidate)
        before = {
            p: p.read_bytes()
            for p in [
                self.mono,
                self.dual,
                self.out / "retain-spec.json",
                self.out / "quality-report.json",
                candidate_path,
            ]
        }

        def fail_commit(path, data):
            if (
                Path(path).resolve() == candidate_path.resolve()
                and data.get("status") == "accepted"
            ):
                raise OSError("injected final metadata write failure")
            atomic_json(path, data)

        with patch("pdf2zh.retain_supervision.atomic_json", side_effect=fail_commit):
            _, cache = self._accept_candidate_with_clean_qa(
                identifier, expected_status="failed"
            )
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        self.assertFalse(list(cache.glob("confirmed-translations/*.json")))
        self.assertFalse(list((self.out / "accepted-translations").glob("*.json")))
        self.assertFalse(
            (self.out / "page-quality/page-0001/quality-report.json").exists()
        )

    def test_acceptance_reloads_document_after_obtaining_phase_lease(self):
        identifier = self._pending_candidate()
        from contextlib import contextmanager

        @contextmanager
        def another_accept_finishes_before_lock(**kwargs):
            spec = json.loads((self.out / "retain-spec.json").read_text())
            spec["pages"]["0"][0]["translated_text"] = "另一个已经确认的译文。"
            atomic_json(self.out / "retain-spec.json", spec)
            yield

        with (
            patch(
                "pdf2zh.retain_resources.PhaseLease",
                side_effect=another_accept_finishes_before_lock,
            ),
            patch("pdf2zh.retain_backend._run_renderer") as renderer,
        ):
            with self.assertRaisesRegex(ValueError, "原译文已变化"):
                resolve_candidate(
                    self._choice(), self.zotero_items, identifier, accept=True
                )
        renderer.assert_not_called()

    def test_unconfirmed_semantic_candidate_stays_out_of_official_text_and_cache(self):
        class FakeTranslator:
            is_hy_mt2 = False

            def __init__(self, *args, **kwargs):
                self.options = {}
                self.strict_output = False
                self.cancellation_event = None

            def translate(self, text):
                from pdf2zh.retain_quality import TOKEN

                return "细胞在" + TOKEN.findall(text)[0] + "后仍然存活。"

        class SafeMonitor:
            paused = False
            pause_reason = None

            def __init__(self, **_kwargs):
                pass

            def start(self):
                return self

            def raise_if_paused(self):
                pass

            def stop(self):
                return []

            def write_jsonl(self, _path):
                return None

            def summary(self):
                return {}

        with (
            patch("pdf2zh.retain_resources.PhaseLease", return_value=nullcontext()),
            patch("pdf2zh.retain_resources.ResourceMonitor", SafeMonitor),
            patch(
                "pdf2zh.retain_resources.read_system_memory_pressure", return_value=1
            ),
        ):
            candidate = semantic_candidate(
                self._choice(),
                self.zotero_items,
                translator_class=FakeTranslator,
                envs={},
            )

        self.assertEqual(candidate["status"], "pending")
        self.assertTrue(
            (self.out / "semantic-candidates" / f"{candidate['id']}.json").exists()
        )
        self.assertFalse((self.out / "accepted-translations").exists())
        current = json.loads((self.out / "retain-spec.json").read_text())
        self.assertEqual(
            current["pages"]["0"][0]["translated_text"], self.item["translated_text"]
        )
        self.assertEqual(
            Path(self.zotero_items[0]["mono"]).read_bytes(), self.mono.read_bytes()
        )

    def test_resource_guard_pauses_semantic_candidate_without_calling_model(self):
        from pdf2zh.retain_resources import ResourcePauseRequested

        class FakeTranslator:
            is_hy_mt2 = False

            def __init__(self, *args, **kwargs):
                self.options = {}
                self.translate_calls = []

            def translate(self, text):
                self.translate_calls.append(text)
                return "不应生成候选译文。"

        class PausedMonitor:
            paused = True
            pause_reason = "critical_memory_pressure:4"

            def __init__(self, **_kwargs):
                pass

            def start(self):
                return self

            def stop(self):
                return []

            def write_jsonl(self, _path):
                return None

            def summary(self):
                return {"paused": True}

        mono_before, dual_before = self.mono.read_bytes(), self.dual.read_bytes()
        original_spec = (self.out / "retain-spec.json").read_bytes()
        translator_instances = []

        class RecordingTranslator(FakeTranslator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                translator_instances.append(self)

        with (
            patch("pdf2zh.retain_resources.PhaseLease", return_value=nullcontext()),
            patch("pdf2zh.retain_resources.ResourceMonitor", PausedMonitor),
            patch(
                "pdf2zh.retain_resources.read_system_memory_pressure", return_value=1
            ),
        ):
            with self.assertRaises(ResourcePauseRequested):
                semantic_candidate(
                    self._choice(),
                    self.zotero_items,
                    translator_class=RecordingTranslator,
                    envs={},
                )

        self.assertEqual(translator_instances[0].translate_calls, [])
        self.assertEqual(self.mono.read_bytes(), mono_before)
        self.assertEqual(self.dual.read_bytes(), dual_before)
        self.assertEqual((self.out / "retain-spec.json").read_bytes(), original_spec)
        progress = json.loads((self.out / "semantic-progress.json").read_text())
        self.assertEqual(progress["stage"], "paused")
        self.assertFalse((self.out / "semantic-candidates").exists())

    def test_rejecting_candidate_keeps_both_existing_pdfs_unchanged(self):
        identifier = self._pending_candidate()
        mono_before, dual_before = self.mono.read_bytes(), self.dual.read_bytes()
        with patch("pdf2zh.retain_backend._run_renderer") as renderer:
            result = resolve_candidate(
                self._choice(), self.zotero_items, identifier, accept=False
            )

        self.assertEqual(result["status"], "rejected")
        renderer.assert_not_called()
        self.assertEqual(self.mono.read_bytes(), mono_before)
        self.assertEqual(self.dual.read_bytes(), dual_before)
        stored = json.loads(
            (self.out / "semantic-candidates" / f"{identifier}.json").read_text()
        )
        self.assertEqual(stored["status"], "rejected")
        self.assertFalse((self.out / "accepted-translations").exists())

    def test_acceptance_does_not_wait_forever_while_another_phase_is_active(self):
        from pdf2zh.retain_resources import PhaseBusy

        identifier = self._pending_candidate()
        mono_before, dual_before = self.mono.read_bytes(), self.dual.read_bytes()
        with (
            patch(
                "pdf2zh.retain_resources.PhaseLease", side_effect=PhaseBusy("busy")
            ) as lease,
            patch("pdf2zh.retain_backend._run_renderer") as renderer,
        ):
            result = resolve_candidate(
                self._choice(), self.zotero_items, identifier, accept=True
            )
        self.assertEqual(result["status"], "busy")
        self.assertIn("候选保持待确认", result["message"])
        self.assertEqual(lease.call_args.kwargs["timeout"], 2)
        renderer.assert_not_called()
        self.assertEqual(self.mono.read_bytes(), mono_before)
        self.assertEqual(self.dual.read_bytes(), dual_before)
        stored = json.loads(
            (self.out / "semantic-candidates" / f"{identifier}.json").read_text()
        )
        self.assertEqual(stored["status"], "pending")

    def test_acceptance_with_hard_qa_failure_does_not_replace_old_pdfs_or_cache(self):
        identifier = self._pending_candidate()
        mono_before, dual_before = self.mono.read_bytes(), self.dual.read_bytes()

        def render_failed_candidate(spec, _output, _cancel):
            Path(spec["mono"]).write_bytes(b"candidate mono PDF")
            Path(spec["dual"]).write_bytes(b"candidate dual PDF")
            atomic_json(
                Path(spec["mono"]).parent / "quality-report.json",
                {"hard_failure": True},
            )

        with patch(
            "pdf2zh.retain_backend._run_renderer", side_effect=render_failed_candidate
        ):
            result = resolve_candidate(
                self._choice(), self.zotero_items, identifier, accept=True
            )

        self.assertEqual(result["status"], "blocked")
        self.assertEqual(self.mono.read_bytes(), mono_before)
        self.assertEqual(self.dual.read_bytes(), dual_before)
        stored = json.loads(
            (self.out / "semantic-candidates" / f"{identifier}.json").read_text()
        )
        self.assertEqual(stored["status"], "repair_failed")
        self.assertFalse((self.out / "accepted-translations").exists())

    def test_successful_candidate_acceptance_returns_to_pending_visual_review(self):
        _identifier, _cache = self._accept_candidate_with_clean_qa()
        report = json.loads((self.out / "quality-report.json").read_text())
        self.assertEqual(report["export_status"], "review_required")
        self.assertEqual(report["pages"][0]["visual_status"], "pending")
        self.assertEqual(report["pages"][0]["status"], "needs_visual")
        self.assertNotEqual(report["pages"][0]["status"], "rules_pass")

    def test_accepted_candidates_are_exported_under_review_marked_paths_and_update_items(
        self,
    ):
        self._accept_candidate_with_clean_qa()

        item = self.zotero_items[0]
        for kind in ("mono", "dual"):
            path = Path(item[kind])
            self.assertIn("待复核", path.name)
            self.assertTrue(path.exists())
        spec = json.loads((self.out / "retain-spec.json").read_text())
        self.assertEqual(spec["mono"], item["mono"])
        self.assertEqual(spec["dual"], item["dual"])

    def test_candidate_acceptance_refreshes_gui_downloads_and_resets_confirmation(self):
        from pdf2zh.gui import refresh_quality_panel

        stale_items = [dict(i) for i in self.zotero_items]
        self._accept_candidate_with_clean_qa()
        values = refresh_quality_panel(stale_items)
        current = self.zotero_items[0]
        self.assertEqual(values[4]["value"], str(Path(current["mono"]).resolve()))
        self.assertEqual(values[5], str(Path(current["mono"]).resolve()))
        self.assertEqual(values[6]["value"], str(Path(current["dual"]).resolve()))
        self.assertFalse(values[8]["interactive"])
        self.assertFalse(values[9]["value"])
        self.assertIsNone(values[10])
        self.assertFalse(values[12]["interactive"])
        self.assertFalse(values[13]["interactive"])

    def test_candidate_acceptance_syncs_page_report_with_total_report(self):
        self._accept_candidate_with_clean_qa()

        total = json.loads((self.out / "quality-report.json").read_text())
        page_path = self.out / "page-quality/page-0001/quality-report.json"
        self.assertTrue(
            page_path.exists(), "accepted render must persist a per-page QA report"
        )
        per_page = json.loads(page_path.read_text())
        self.assertEqual(per_page, total["pages"][0])
        self.assertEqual(per_page["visual_status"], "pending")
        self.assertEqual(per_page["status"], "needs_visual")

    def test_candidate_without_inference_metadata_does_not_write_global_confirmed_cache(
        self,
    ):
        identifier = self._pending_candidate()
        candidate = json.loads(
            (self.out / "semantic-candidates" / f"{identifier}.json").read_text()
        )
        self.assertNotIn("inference", candidate)
        _identifier, cache = self._accept_candidate_with_clean_qa(identifier)

        self.assertFalse((cache / "confirmed-translations").exists())

    def test_changed_source_snapshot_rejects_candidate_before_render(self):
        identifier = self._pending_candidate()
        mono_before = self.mono.read_bytes()
        with fitz.open(self.source) as doc:
            doc.new_page().insert_text((40, 52), "Additional source text.")
            doc.save(self.root / "changed.pdf")
        (self.root / "changed.pdf").replace(self.source)

        with patch("pdf2zh.retain_backend._run_renderer") as renderer:
            with self.assertRaisesRegex(ValueError, "原文快照已变化"):
                resolve_candidate(
                    self._choice(), self.zotero_items, identifier, accept=True
                )

        renderer.assert_not_called()
        self.assertEqual(self.mono.read_bytes(), mono_before)
        stored = json.loads(
            (self.out / "semantic-candidates" / f"{identifier}.json").read_text()
        )
        self.assertEqual(stored["status"], "pending")

    def test_visual_resource_pause_keeps_page_pending_and_marks_export_for_review(self):
        class PausedSession:
            def review(self, **_kwargs):
                return {
                    "status": "needs_visual",
                    "reviewed": False,
                    "findings": [],
                    "reason": "resource_pause:swap_growth",
                }

        result = review_outputs(self.zotero_items, fixed=True, session=PausedSession())

        self.assertEqual(result[0]["reviewed"], 0)
        report = json.loads((self.out / "quality-report.json").read_text())
        self.assertEqual(report["pages"][0]["visual_status"], "pending")
        self.assertEqual(report["pages"][0]["status"], "needs_visual")
        self.assertEqual(report["export_status"], "review_required")
        checkpoint = json.loads((self.out / "visual-progress.json").read_text())
        self.assertTrue(checkpoint["paused"])
        self.assertIn("resource_pause", checkpoint["reason"])
        self.assertIn("待复核", Path(self.zotero_items[0]["mono"]).name)

    def test_review_tasks_restore_complete_checked_chunks_and_keep_global_ids_unique(
        self,
    ):
        first = {
            **self.item,
            "source_text": "The intervention kept cells viable at 24 hours.",
            "translated_text": "干预使细胞在24小时内保持存活。",
            "quality": {
                "source_protection_map": {"{v101}": "The intervention"},
                "protection_map": {"{v201}": "干预"},
                "checked_chunks": [
                    {"source": "{v101} kept cells", "target": "{v201}使细胞"},
                    {"source": "viable at 24 hours.", "target": "在24小时内保持存活。"},
                ],
            },
        }
        second = {
            **self.item,
            "item_id": "p1-b0-g1",
            "source_text": "The protocol reduced the inflammatory response.",
            "translated_text": "该方案降低了炎症反应。",
            "bbox": [40, 90, 340, 108],
            "quality": {
                "source_protection_map": {"{v102}": "The protocol"},
                "protection_map": {"{v202}": "该方案"},
                "checked_chunks": [
                    {"source": "{v102} reduced the", "target": "{v202}降低了"},
                    {"source": "inflammatory response.", "target": "炎症反应。"},
                ],
            },
        }
        items = [first, second]
        self._write_pdf(
            self.source, ["The intervention kept cells viable at 24 hours."]
        )
        # Rebuild both PDFs with the same page count used by the review cropper.
        self._write_pdf(self.mono, ["Translation paragraph one."])
        self.spec.update(
            {"source_sha256": file_digest(self.source), "pages": {"0": items}}
        )
        atomic_json(self.out / "retain-spec.json", self.spec)
        atomic_json(
            self.out / "quality-report.json",
            {
                "hard_failure": False,
                "pages": [
                    {
                        "page": 1,
                        "status": "rules_pass",
                        "visual_status": "not_reviewed",
                        "issues": [],
                        "rendered_paragraphs": [
                            {
                                "paragraph_id": item["item_id"],
                                "actual_bbox": item["bbox"],
                            }
                            for item in items
                        ],
                    }
                ],
            },
        )

        tasks = review_tasks(self.out, fixed=True)
        self.assertEqual(len(tasks), 4)
        self.assertEqual(len({task["task_id"] for task in tasks}), len(tasks))
        for item in items:
            own = [task for task in tasks if task["paragraph_id"] == item["item_id"]]
            self.assertEqual([task["chunk_index"] for task in own], [0, 1])
            self.assertEqual({task["chunk_count"] for task in own}, {2})
            self.assertTrue(
                all(task["coverage"] == "full_checked_chunks" for task in own)
            )
            self.assertEqual(
                "".join(task["source_text"] for task in own).replace(" ", ""),
                item["source_text"].replace(" ", ""),
            )
            self.assertEqual(
                "".join(task["target_text"] for task in own).replace(" ", ""),
                item["translated_text"].replace(" ", ""),
            )

    def test_unreliable_chunk_alignment_falls_back_to_full_untruncated_paragraph(self):
        full_source = "The original source sentence remains complete. " * 120
        full_target = "完整译文保留全部内容。" * 180
        item = {
            **self.item,
            "source_text": full_source,
            "translated_text": full_target,
            "quality": {
                "source_protection_map": {},
                "protection_map": {},
                "checked_chunks": [
                    {"source": "The original source", "target": "完整译文"}
                ],
            },
        }
        self._write_pdf(self.source, ["The original source sentence remains complete."])
        self.spec.update(
            {"source_sha256": file_digest(self.source), "pages": {"0": [item]}}
        )
        atomic_json(self.out / "retain-spec.json", self.spec)
        atomic_json(
            self.out / "quality-report.json",
            {
                "pages": [
                    {
                        "page": 1,
                        "status": "rules_pass",
                        "issues": [],
                        "rendered_paragraphs": [
                            {
                                "paragraph_id": item["item_id"],
                                "actual_bbox": item["bbox"],
                            }
                        ],
                    }
                ],
            },
        )

        tasks = review_tasks(self.out, fixed=True)

        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["coverage"], "full_paragraph")
        self.assertEqual(tasks[0]["task_id"], item["item_id"])
        self.assertEqual(tasks[0]["source_text"], full_source)
        self.assertEqual(tasks[0]["target_text"], full_target)

    def test_review_tasks_open_the_current_mono_from_retain_spec(self):
        stale = self.out / "paper.mono.before-confirmation-old.pdf"
        self._write_pdf(stale, ["Stale candidate PDF"])
        self.spec["mono"] = str(self.mono)
        atomic_json(self.out / "retain-spec.json", self.spec)
        opened = []
        real_open = fitz.open

        def recording_open(*args, **kwargs):
            if args and isinstance(args[0], (str, Path)):
                opened.append(Path(args[0]).resolve())
            return real_open(*args, **kwargs)

        with patch("fitz.open", side_effect=recording_open):
            review_tasks(self.out, fixed=True)
        self.assertIn(self.mono.resolve(), opened)
        self.assertNotIn(stale.resolve(), opened)

    def test_repair_with_new_hard_issue_preserves_official_bytes_spec_and_history(self):
        item = {
            **self.item,
            "bbox": [40, 40, 340, 60],
        }
        repair_spec = {
            **self.spec,
            "pages": {"0": [item]},
            "repair_round": 0,
            "repair_history": [],
        }
        before_report = {
            "hard_failure": False,
            "export_status": "review_required",
            "pages": [
                {
                    "page": 1,
                    "status": "needs_visual",
                    "visual_status": "pending",
                    "issues": [
                        {
                            "id": "overflow-1",
                            "paragraph_id": item["item_id"],
                            "type": "text_overflow",
                            "source": "program",
                            "severity": "warning",
                            "region": [40, 60, 340, 74],
                        }
                    ],
                    "rendered_paragraphs": [
                        {
                            "paragraph_id": item["item_id"],
                            "content_bbox": [40, 40, 340, 65],
                            "cover_bbox": [35, 35, 345, 70],
                            "actual_bbox": [40, 40, 340, 74],
                        }
                    ],
                }
            ],
        }
        atomic_json(self.out / "retain-spec.json", repair_spec)
        atomic_json(self.out / "quality-report.json", before_report)
        spec_bytes = (self.out / "retain-spec.json").read_bytes()
        report_bytes = (self.out / "quality-report.json").read_bytes()
        mono_before, dual_before = self.mono.read_bytes(), self.dual.read_bytes()

        def render_new_hard_failure(candidate, attempt, _cancel):
            Path(candidate["mono"]).write_bytes(b"untrusted repaired mono")
            Path(candidate["dual"]).write_bytes(b"untrusted repaired dual")
            atomic_json(
                Path(candidate["mono"]).parent / "quality-report.json",
                {
                    "hard_failure": True,
                    "pages": [
                        {
                            "page": 1,
                            "issues": [
                                {
                                    "id": "new-number-damage",
                                    "paragraph_id": item["item_id"],
                                    "type": "number_damage",
                                    "source": "program",
                                    "severity": "critical",
                                }
                            ],
                            "rendered_paragraphs": [],
                        }
                    ],
                },
            )

        with patch(
            "pdf2zh.retain_backend._run_renderer", side_effect=render_new_hard_failure
        ):
            summaries = repair_outputs(self.zotero_items)

        self.assertEqual(len(summaries), 1)
        self.assertFalse(summaries[0]["accepted"])
        self.assertEqual(self.mono.read_bytes(), mono_before)
        self.assertEqual(self.dual.read_bytes(), dual_before)
        self.assertEqual((self.out / "retain-spec.json").read_bytes(), spec_bytes)
        self.assertEqual((self.out / "quality-report.json").read_bytes(), report_bytes)
        history = json.loads(
            (self.out / "visual-repairs/round-1/repair-history.json").read_text()
        )
        self.assertFalse(history["accepted"])
        self.assertTrue(history["after"]["hard_failure"])

    def test_repair_round_two_is_not_rendered_twice_after_round_one_has_no_changes(
        self,
    ):
        from copy import deepcopy

        before_report = {
            "hard_failure": False,
            "export_status": "review_required",
            "pages": [
                {
                    "page": 1,
                    "status": "needs_visual",
                    "visual_status": "pending",
                    "issues": [
                        {
                            "id": "overflow",
                            "paragraph_id": self.item["item_id"],
                            "type": "text_overflow",
                            "source": "program",
                            "severity": "warning",
                        }
                    ],
                    "rendered_paragraphs": [
                        {
                            "paragraph_id": self.item["item_id"],
                            "content_bbox": [40, 40, 340, 55],
                            "actual_bbox": [40, 40, 340, 65],
                        }
                    ],
                }
            ],
        }
        repair_spec = {**self.spec, "repair_round": 0, "repair_history": []}
        atomic_json(self.out / "retain-spec.json", repair_spec)
        atomic_json(self.out / "quality-report.json", before_report)
        rounds = []
        renders = []

        def bounded(report, spec, round):
            rounds.append(round)
            candidate = deepcopy(spec)
            if round == 1:
                return candidate, []
            candidate["repair_history"] = [{"round": 2}]
            return candidate, [
                {"paragraph_id": self.item["item_id"], "action": "adjust_font"}
            ]

        def render(candidate, attempt, _cancel):
            renders.append(Path(attempt))
            for kind in ("mono", "dual"):
                with fitz.open() as document:
                    document.new_page().insert_text((40, 52), "Repaired translation")
                    document.save(candidate[kind])
            atomic_json(
                Path(attempt) / "quality-report.json",
                {
                    "hard_failure": False,
                    "export_status": "rules_pass",
                    "pages": [
                        {
                            "page": 1,
                            "status": "rules_pass",
                            "visual_status": "not_reviewed",
                            "issues": [],
                            "rendered_paragraphs": [
                                {"paragraph_id": self.item["item_id"]}
                            ],
                        }
                    ],
                },
            )

        with (
            patch("pdf2zh.retain_audit.bounded_repair", side_effect=bounded),
            patch("pdf2zh.retain_backend._run_renderer", side_effect=render),
        ):
            summaries = repair_outputs(self.zotero_items)
        self.assertEqual(rounds, [1, 2])
        self.assertEqual(len(renders), 1)
        self.assertEqual(renders[0].name, "round-2")
        self.assertEqual(len(summaries), 1)
        self.assertTrue(summaries[0]["accepted"])

    def test_unflagged_sample_finding_expands_review_and_does_not_duplicate_tasks(self):
        page_count = 4
        lines = [
            f"Scientific source paragraph on page {n}."
            for n in range(1, page_count + 1)
        ]
        self._write_pdf(self.source, lines)
        self._write_pdf(
            self.mono, [f"目标译文第{n}页。" for n in range(1, page_count + 1)]
        )
        self._write_pdf(
            self.dual, [f"目标译文第{n}页。" for n in range(1, page_count + 1)]
        )

        items = {}
        pages = []
        for page_index, source_text in enumerate(lines):
            item = {
                **self.item,
                "item_id": f"p{page_index + 1}-b0-g0",
                "page_idx": page_index,
                "source_text": source_text,
                "translated_text": f"目标译文第{page_index + 1}页。",
                "bbox": [40, 40, 340, 58],
            }
            items[str(page_index)] = [item]
            pages.append(
                {
                    "page": page_index + 1,
                    "status": "rules_pass",
                    "visual_status": "not_reviewed",
                    "issues": [],
                    "rendered_paragraphs": [
                        {"paragraph_id": item["item_id"], "actual_bbox": item["bbox"]}
                    ],
                }
            )
        self.spec.update(
            {
                "source_sha256": file_digest(self.source),
                "pages": items,
            }
        )
        atomic_json(self.out / "retain-spec.json", self.spec)
        report = {
            "hard_failure": False,
            "export_status": "rules_pass",
            "pages": pages,
            "ledger": {
                "nodes": [
                    {"page": page_index + 1, "role": "paragraph"}
                    for page_index in range(page_count)
                ]
            },
        }
        atomic_json(self.out / "quality-report.json", report)
        selected = set(choose_visual_pages(report))
        sampled = next(page for page in selected if page not in {1, page_count})

        class FindingOnUnflaggedSample:
            def __init__(self):
                self.task_ids = []
                self.pages_seen = []

            def review(self, *, page_index, paragraphs, **_kwargs):
                identifier = paragraphs[0]["paragraph_id"]
                self.task_ids.append(identifier)
                self.pages_seen.append(page_index + 1)
                findings = []
                if page_index + 1 == sampled:
                    findings = [
                        {
                            "paragraph_id": identifier,
                            "type": "semantic_mistranslation",
                            "source_evidence": "source evidence",
                            "translation_evidence": "translation evidence",
                            "pdf_region": [40, 40, 120, 58],
                            "severity": "high",
                        }
                    ]
                return {"status": "reviewed", "reviewed": True, "findings": findings}

        session = FindingOnUnflaggedSample()
        review_outputs(self.zotero_items, session=session)

        self.assertEqual(len(session.task_ids), len(set(session.task_ids)))
        self.assertEqual(set(session.pages_seen), set(range(1, page_count + 1)))
        updated = json.loads((self.out / "quality-report.json").read_text())
        self.assertTrue(updated["sampling_expansion"]["expanded"])
        self.assertEqual(
            updated["sampling_expansion"]["pages"], list(range(1, page_count + 1))
        )
        self.assertTrue(
            any(
                issue["source"] == "vision"
                for issue in updated["pages"][sampled - 1]["issues"]
            )
        )
        self.assertEqual(updated["pages"][sampled - 1]["status"], "needs_human")

    def test_translation_source_ledger_ids_and_node_destinations_are_stable(self):
        source = self.root / "ledger-source.pdf"
        self._write_pdf(
            source,
            ["Cells remained viable at 24 hours.", "The response did not change."],
        )
        ledgers = []
        with fitz.open(source) as doc:
            source_line_count = sum(
                len(block.get("lines", []))
                for block in doc[0].get_text("dict")["blocks"]
            )
        with fitz.open(source) as doc:
            for _ in range(2):
                with patch("pdf2zh.retain_backend._regions", return_value=[]):
                    items, skipped = extract_local_items(doc, [0])
                ledgers.append(build_ledger(file_digest(source), [0], items, skipped))

        self.assertEqual(
            [node["node_id"] for node in ledgers[0]["nodes"]],
            [node["node_id"] for node in ledgers[1]["nodes"]],
        )
        self.assertEqual(ledgers[0]["integrity"], ledgers[1]["integrity"])
        self.assertEqual(len(ledgers[0]["nodes"]), source_line_count)
        paragraph_ids = {row["item_id"] for row in ledgers[0]["paragraphs"]}
        self.assertTrue(ledgers[0]["nodes"])
        self.assertTrue(
            all(node["paragraph_id"] in paragraph_ids for node in ledgers[0]["nodes"])
        )
        self.assertTrue(
            all(node["status"] == "pending" for node in ledgers[0]["nodes"])
        )

    def test_complete_visual_result_is_reused_without_duplicate_model_request(self):
        image_path = self.root / "review.png"
        Image.new("RGB", (40, 30), "white").save(image_path)
        images = [ReviewImage(str(image_path), 0, (0, 0, 40, 30), "source")]
        paragraphs = [
            {
                "paragraph_id": "p1-b0-g0",
                "source": "Cells survived after 24 hours.",
                "translation": "细胞在24小时后仍然存活。",
            }
        ]
        session = VisionSession(cache_dir=self.root / "vision-cache")
        key, identity = session._key(0, paragraphs, images, None)
        raw = json.dumps({"findings": []})
        findings = validate_review_json(raw, paragraphs, images)
        session._store_cache(
            key,
            identity,
            {
                "status": "reviewed",
                "reviewed": True,
                "findings": findings,
                "raw_json": raw,
                "attempts": 1,
            },
        )

        with patch.object(session, "_request") as model_request:
            result = session.review(page_index=0, paragraphs=paragraphs, images=images)

        self.assertTrue(result["reviewed"])
        self.assertTrue(result["cache_hit"])
        model_request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
