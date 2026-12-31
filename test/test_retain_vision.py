import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from pdf2zh import retain_vision
from pdf2zh.retain_vision import (
    MAX_IMAGE_TOKENS,
    MAX_INPUT_TOKENS,
    MODEL_REVISION,
    MODEL_REPO,
    ReviewImage,
    VisionSession,
    VisionProtocolError,
    _validate_paragraphs,
    validate_model_snapshot,
    validate_review_json,
)
from pdf2zh.retain_vision_worker import ADAPTIVE_IMAGE_TOKEN_LIMITS, Worker


class RetainVisionSchemaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source_image = self.root / "source.png"
        self.target_image = self.root / "target.png"
        Image.new("RGB", (40, 30), "white").save(self.source_image)
        Image.new("RGB", (40, 30), "white").save(self.target_image)
        self.images = [
            ReviewImage(str(self.source_image), 3, (100, 200, 500, 600), "source"),
            ReviewImage(str(self.target_image), 3, (100, 200, 500, 600), "translation"),
        ]
        self.paragraphs = [
            {
                "paragraph_id": "p3-b7-g1",
                "source": "The treatment did not reduce infarct volume at 24 h (P = 0.31).",
                "translation": "该治疗未能在24 h降低梗死体积（P = 0.31）。",
            }
        ]

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _http_response(payload):
        response = MagicMock()
        response.status = 200
        response.read.return_value = json.dumps(payload).encode()
        response.__enter__.return_value = response
        return response

    def _finding(self, **changes):
        finding = {
            "type": "semantic_mistranslation",
            "paragraph_id": "p3-b7-g1",
            "source_evidence": "did not reduce infarct volume",
            "translation_evidence": "未能在24 h降低梗死体积",
            "image_index": 1,
            "region_norm": [0.25, 0.1, 0.75, 0.9],
            "severity": "high",
            "rationale": "The statement reverses the treatment effect.",
        }
        finding.update(changes)
        return finding

    def test_plan_token_limits_are_explicit(self):
        self.assertEqual(MAX_INPUT_TOKENS, 3456)
        self.assertEqual(MAX_IMAGE_TOKENS, 1024)
        self.assertEqual(retain_vision.CONTEXT_TOKENS, 4096)
        self.assertEqual(retain_vision.OUTPUT_TOKENS, 512)
        self.assertEqual(retain_vision.SAFETY_TOKENS, 128)
        self.assertEqual(
            retain_vision.ADAPTIVE_IMAGE_TOKEN_LIMITS, (1024, 512, 256, 128)
        )

    def test_endpoint_registry_requires_every_active_model_host_idle(self):
        registry = self.root / "project-model-endpoints.json"
        registry.write_text(
            json.dumps({"hosts": ["http://127.0.0.1:11435", "http://127.0.0.1:11436"]})
        )
        session = VisionSession(endpoint_registry_path=registry)
        responses = {
            "http://127.0.0.1:11435/api/ps": {"models": []},
            "http://127.0.0.1:11436/api/ps": {"models": [{"name": "Hy-MT2"}]},
        }

        def urlopen(request, timeout):
            return self._http_response(responses[request.full_url])

        with patch("pdf2zh.retain_vision.urllib.request.urlopen", side_effect=urlopen):
            result = session._ollama_ps_once()
        self.assertEqual(result["state"], "models_loaded")
        self.assertEqual(result["loaded_count"], 1)
        self.assertEqual(len(result["endpoints"]), 2)

    def test_endpoint_registry_fails_closed_on_unverifiable_host(self):
        registry = self.root / "project-model-endpoints.json"
        registry.write_text(
            json.dumps({"hosts": ["http://127.0.0.1:11435", "http://127.0.0.1:11436"]})
        )
        session = VisionSession(endpoint_registry_path=registry)

        def urlopen(request, timeout):
            if request.full_url.endswith(":11436/api/ps"):
                raise TimeoutError("not responding")
            return self._http_response({"models": []})

        with patch("pdf2zh.retain_vision.urllib.request.urlopen", side_effect=urlopen):
            result = session._ollama_ps_once()
        self.assertEqual(result["state"], "unknown")

    def test_endpoint_registry_accepts_all_idle_and_rejects_non_loopback(self):
        registry = self.root / "project-model-endpoints.json"
        registry.write_text(
            json.dumps(
                {"hosts": ["http://127.0.0.1:11435", "http://localhost:11436/api/ps"]}
            )
        )
        session = VisionSession(endpoint_registry_path=registry)

        def urlopen(request, timeout):
            return self._http_response({"models": []})

        with patch("pdf2zh.retain_vision.urllib.request.urlopen", side_effect=urlopen):
            result = session._ollama_ps_once()
        self.assertEqual(result["state"], "idle")
        self.assertEqual(
            [row["url"] for row in result["endpoints"]],
            [
                "http://127.0.0.1:11435/api/ps",
                "http://localhost:11436/api/ps",
            ],
        )
        registry.write_text(json.dumps({"hosts": ["https://example.com"]}))
        self.assertEqual(session._ollama_ps_once()["state"], "unknown")

    def test_paragraph_aliases_accept_parent_task_fields(self):
        rows = _validate_paragraphs(
            [{"paragraph_id": "p0", "source_text": "Text", "target_text": "译文"}]
        )
        self.assertEqual(rows[0]["source"], "Text")
        self.assertEqual(rows[0]["translation"], "译文")

    def test_maps_normalized_crop_rectangle_into_pdf_coordinates(self):
        result = validate_review_json(
            json.dumps({"findings": [self._finding()]}, ensure_ascii=False),
            self.paragraphs,
            self.images,
        )
        self.assertEqual(result[0]["pdf_region"], [200.0, 240.0, 400.0, 560.0])
        self.assertEqual(result[0]["image_role"], "translation")
        self.assertEqual(result[0]["status"], "needs_human_review")

    def test_no_findings_is_a_complete_review_result(self):
        self.assertEqual(
            validate_review_json('{"findings":[]}', self.paragraphs, self.images), []
        )

    def test_rejects_non_json_and_markdown_wrappers(self):
        for raw in ("not json", '```json\n{"findings":[]}\n```'):
            with self.subTest(raw=raw), self.assertRaises(retain_vision.InvalidReview):
                validate_review_json(raw, self.paragraphs, self.images)

    def test_rejects_unapproved_finding_types_and_extra_fields(self):
        with self.assertRaises(retain_vision.InvalidReview):
            validate_review_json(
                json.dumps({"findings": [self._finding(type="pass")]}),
                self.paragraphs,
                self.images,
            )
        extra = self._finding()
        extra["confidence"] = 0.99
        with self.assertRaises(retain_vision.InvalidReview):
            validate_review_json(
                json.dumps({"findings": [extra]}), self.paragraphs, self.images
            )

    def test_rejects_unknown_paragraph_and_non_verbatim_evidence(self):
        with self.assertRaises(retain_vision.InvalidReview):
            validate_review_json(
                json.dumps({"findings": [self._finding(paragraph_id="unknown")]}),
                self.paragraphs,
                self.images,
            )
        with self.assertRaises(retain_vision.InvalidReview):
            validate_review_json(
                json.dumps(
                    {"findings": [self._finding(source_evidence="the drug failed")]}
                ),
                self.paragraphs,
                self.images,
            )

    def test_rejects_invalid_regions_and_image_indices(self):
        for change in (
            {"region_norm": [0.2, 0.2, 1.1, 0.8]},
            {"region_norm": [0.4, 0.2, 0.2, 0.8]},
            {"image_index": 2},
            {"image_index": True},
        ):
            with (
                self.subTest(change=change),
                self.assertRaises(retain_vision.InvalidReview),
            ):
                validate_review_json(
                    json.dumps({"findings": [self._finding(**change)]}),
                    self.paragraphs,
                    self.images,
                )

    def test_task_adapter_uses_source_then_translation_order(self):
        page, paragraphs, images = VisionSession._task_fields(
            {
                "task_id": "task-1",
                "page": 3,
                "paragraph_id": "p3-b7-g1",
                "source_text": self.paragraphs[0]["source"],
                "target_text": self.paragraphs[0]["translation"],
                "images": [str(self.source_image), str(self.target_image)],
                "pdf_region": [100, 200, 500, 600],
            }
        )
        self.assertEqual(page, 3)
        self.assertEqual(paragraphs[0]["source"], self.paragraphs[0]["source"])
        self.assertEqual([image.role for image in images], ["source", "translation"])

    def test_protocol_failure_reaps_worker_and_releases_phase_lease(self):
        session = VisionSession(worker_command=["unused"])

        class FakeProcess:
            def __init__(self):
                self.stdin = MagicMock()
                self.stdout = None
                self.stderr = None
                self.returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def wait(self, timeout=None):
                self.returncode = -15
                return self.returncode

        class FakeLease:
            released = False

            def release(self):
                self.released = True

        process = FakeProcess()
        lease = FakeLease()
        session._process = process
        session._phase_lease = lease
        with (
            patch.object(session, "_write_command"),
            patch.object(
                session, "_read_response", side_effect=VisionProtocolError("bad JSON")
            ),
        ):
            with self.assertRaises(VisionProtocolError):
                session._request({"command": "review", "request_id": "request-1"})
        self.assertIsNone(session._process)
        self.assertIsNone(session._phase_lease)
        self.assertTrue(lease.released)
        self.assertEqual(process.returncode, -15)

    def test_stop_worker_releases_phase_lease_when_cancelled_before_spawn(self):
        session = VisionSession(worker_command=["unused"])

        class FakeLease:
            released = False

            def release(self):
                self.released = True

        lease = FakeLease()
        session._phase_lease = lease
        session._stop_worker()
        self.assertIsNone(session._phase_lease)
        self.assertTrue(lease.released)

    def test_stop_worker_retains_lock_if_sigkill_does_not_reap_child(self):
        session = VisionSession(worker_command=["unused"])

        class FakeProcess:
            stdin = None
            stdout = None
            stderr = None
            returncode = None
            kill_calls = 0

            def poll(self):
                return self.returncode

            def terminate(self):
                pass

            def kill(self):
                self.kill_calls += 1

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("fake-worker", timeout)

        class FakeLease:
            released = False

            def release(self):
                self.released = True

        process = FakeProcess()
        lease = FakeLease()
        session._process = process
        session._phase_lease = lease
        with self.assertRaisesRegex(
            retain_vision.VisionRuntimeUnavailable,
            "did not exit after SIGKILL; model phase lock retained",
        ):
            session._stop_worker()
        self.assertIs(session._process, process)
        self.assertIs(session._phase_lease, lease)
        self.assertFalse(lease.released)
        self.assertEqual(process.kill_calls, 1)

    def _adaptive_worker(self, text_tokens):
        worker = Worker("unused", MODEL_REVISION, None)
        worker.seen_prompts = []

        def fake_prepare(prompt, images):
            worker.seen_prompts.append(prompt)
            visual_tokens = []
            for image in images:
                width, height = worker._image_dimensions(image.path)
                visual_tokens.append(max(1, width * height // 1000))
            return {"input_ids": []}, {
                "context_tokens": retain_vision.CONTEXT_TOKENS,
                "input_token_limit": MAX_INPUT_TOKENS,
                "input_tokens": text_tokens + sum(visual_tokens),
                "output_tokens": retain_vision.OUTPUT_TOKENS,
                "safety_tokens": retain_vision.SAFETY_TOKENS,
                "image_token_limit_each": 1024,
                "image_tokens_by_image": visual_tokens,
                "image_tokens_total": sum(visual_tokens),
                "fits": text_tokens + sum(visual_tokens) <= MAX_INPUT_TOKENS
                and all(value <= 1024 for value in visual_tokens),
            }

        worker._prepare = fake_prepare
        return worker

    def test_adaptive_budget_rescales_full_images_and_records_actual_history(self):
        large_source = self.root / "large-source.png"
        large_target = self.root / "large-target.png"
        Image.new("RGB", (1000, 800), "white").save(large_source)
        Image.new("RGB", (1000, 800), "black").save(large_target)
        images = [
            ReviewImage(str(large_source), 3, (0, 0, 100, 80), "source"),
            ReviewImage(str(large_target), 3, (0, 0, 100, 80), "translation"),
        ]
        worker = self._adaptive_worker(text_tokens=2600)
        with tempfile.TemporaryDirectory() as temp_dir:
            inputs, effective, budget = worker._prepare_adaptive(
                "full text preserved", images, temp_dir=temp_dir
            )
        self.assertIsNotNone(inputs)
        self.assertTrue(budget["fits"])
        self.assertEqual(budget["image_token_limit_each"], 512)
        self.assertTrue(
            all(
                row["operation"] == "rescale_full_image"
                for row in budget["image_processing"]
            )
        )
        self.assertTrue(
            all(
                row["full_image_preserved"] and row["crop"] is None
                for row in budget["image_processing"]
            )
        )
        self.assertTrue(all(value <= 512 for value in budget["image_tokens_by_image"]))
        self.assertLessEqual(budget["input_tokens"], MAX_INPUT_TOKENS)
        self.assertTrue(
            any(
                row["target_image_tokens_each"] == 512
                for row in budget["budget_history"]
            )
        )
        self.assertEqual(
            [worker._image_dimensions(path.path) for path in images],
            [(1000, 800), (1000, 800)],
        )
        self.assertTrue(
            all(
                image.path != original.path
                for image, original in zip(effective, images)
            )
        )
        self.assertTrue(
            all(prompt == "full text preserved" for prompt in worker.seen_prompts)
        )

    def test_adaptive_budget_stops_at_128_without_truncating_text_or_context(self):
        large_source = self.root / "large-source.png"
        large_target = self.root / "large-target.png"
        Image.new("RGB", (1000, 800), "white").save(large_source)
        Image.new("RGB", (1000, 800), "black").save(large_target)
        images = [
            ReviewImage(str(large_source), 3, (0, 0, 100, 80), "source"),
            ReviewImage(str(large_target), 3, (0, 0, 100, 80), "translation"),
        ]
        worker = self._adaptive_worker(text_tokens=3600)
        with tempfile.TemporaryDirectory() as temp_dir:
            inputs, _, budget = worker._prepare_adaptive(
                "full text is never truncated", images, temp_dir=temp_dir
            )
        self.assertIsNone(inputs)
        self.assertFalse(budget["fits"])
        self.assertEqual(
            budget["adaptive_image_token_limits"], list(ADAPTIVE_IMAGE_TOKEN_LIMITS)
        )
        self.assertEqual(budget["context_tokens"], 4096)
        self.assertEqual(budget["input_token_limit"], 3456)
        self.assertEqual(budget["output_tokens"], 512)
        self.assertTrue(
            any(
                row["target_image_tokens_each"] == 128
                for row in budget["budget_history"]
            )
        )
        self.assertEqual(
            [worker._image_dimensions(image.path) for image in images],
            [(1000, 800), (1000, 800)],
        )
        self.assertTrue(
            all(
                prompt == "full text is never truncated"
                for prompt in worker.seen_prompts
            )
        )

    def test_review_uses_adaptive_budget_and_returns_processing_history(self):
        worker = self._adaptive_worker(text_tokens=10)
        with patch.object(
            worker, "_generate", return_value=('{"findings":[]}', "stop", 4)
        ):
            result = worker.review(
                {
                    "request_id": "r1",
                    "page_index": 3,
                    "paragraphs": self.paragraphs,
                    "images": [
                        {
                            "path": image.path,
                            "page_index": image.page_index,
                            "pdf_rect": list(image.pdf_rect),
                            "role": image.role,
                            "image_id": image.image_id,
                        }
                        for image in self.images
                    ],
                }
            )
        self.assertEqual(result["status"], "reviewed")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["budget"]["image_token_limit_each"], 1024)
        self.assertEqual(len(result["image_processing"]), 2)
        self.assertGreaterEqual(len(result["budget_history"]), 1)

    def test_cache_only_stores_complete_valid_results_and_detects_tampering(self):
        session = VisionSession(cache_dir=self.root / "cache")
        key, identity = session._key(3, self.paragraphs, self.images, None)
        raw = json.dumps({"findings": [self._finding()]}, ensure_ascii=False)
        findings = validate_review_json(raw, self.paragraphs, self.images)
        session._store_cache(
            key,
            identity,
            {"status": "needs_visual", "reviewed": False, "findings": findings},
        )
        self.assertFalse(session._cache_path(key).exists())
        session._store_cache(
            key,
            identity,
            {
                "status": "reviewed",
                "reviewed": True,
                "findings": findings,
                "raw_json": raw,
                "budget": {"input_tokens": 200},
                "image_processing": [{"operation": "rescale_full_image", "crop": None}],
                "budget_history": [{"target_image_tokens_each": 512}],
                "attempts": 1,
            },
        )
        cached = session._load_cache(key, identity)
        self.assertIsNotNone(cached)
        self.assertEqual(
            cached["image_processing"][0]["operation"], "rescale_full_image"
        )
        self.assertEqual(cached["budget_history"][0]["target_image_tokens_each"], 512)
        entry_path = session._cache_path(key)
        entry = json.loads(entry_path.read_text())
        entry["findings"] = []
        entry_path.write_text(json.dumps(entry))
        self.assertIsNone(session._load_cache(key, identity))

    def test_fixed_model_snapshot_checks_revision_config_hash_and_quantization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            snapshot = root / "snapshots" / MODEL_REVISION
            snapshot.mkdir(parents=True)
            config = {
                "model_type": "qwen3_vl",
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
            }
            raw_config = json.dumps(config).encode()
            (snapshot / "config.json").write_bytes(raw_config)
            (snapshot / "model.safetensors").write_bytes(b"synthetic-test-file")
            manifest = {
                "repo": MODEL_REPO,
                "revision": MODEL_REVISION,
                "snapshot_path": str(snapshot),
                "config_sha256": __import__("hashlib").sha256(raw_config).hexdigest(),
            }
            manifest_path = root / "model-manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            with patch.object(retain_vision, "DEFAULT_MANIFEST", manifest_path):
                self.assertEqual(
                    validate_model_snapshot(snapshot)["revision"], MODEL_REVISION
                )
                manifest["revision"] = "branch-name"
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaises(retain_vision.VisionRuntimeUnavailable):
                    validate_model_snapshot(snapshot)


if __name__ == "__main__":
    unittest.main()
