import hashlib
import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from pdf2zh import retain_vision_llama as llama
from pdf2zh.retain_vision import (
    ReviewImage,
    VisionProtocolError,
    VisionRuntimeUnavailable,
)
from pdf2zh.retain_resources import LeaseCancelled, ResourcePauseRequested


class FakeLlamaSession(llama.LlamaVisionSession):
    def __init__(self, root: Path, *, token_counter=None, generator=None):
        self.root = root
        super().__init__(
            server_path=root / "llama-server",
            model_path=root / "model.gguf",
            mmproj_path=root / "mmproj.gguf",
            cache_dir=root / "cache",
            phase_lock_path=root / "phase.lock",
            endpoint_registry_path=root / "endpoints.json",
            resource_dir=root / "resources",
            token_counter=token_counter,
            generator=generator,
        )
        self.server_starts = 0

    def _start_server(self, cancel_event=None):
        self.server_starts += 1
        return {"ready": True, "reused": self.server_starts > 1}


class RetainLlamaVisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.png"
        self.translation = self.root / "translation.png"
        Image.new("RGB", (512, 384), "white").save(self.source)
        Image.new("RGB", (512, 384), "white").save(self.translation)
        self.images = [
            ReviewImage.from_value(
                {
                    "path": str(self.source),
                    "page_index": 0,
                    "pdf_rect": [10, 20, 110, 120],
                    "role": "source",
                    "image_id": "src",
                }
            ),
            ReviewImage.from_value(
                {
                    "path": str(self.translation),
                    "page_index": 0,
                    "pdf_rect": [10, 20, 110, 120],
                    "role": "translation",
                    "image_id": "trg",
                }
            ),
        ]
        self.paragraphs = [
            {
                "paragraph_id": "p1",
                "source_text": "The treatment reduced the value by 12.5%.",
                "target_text": "该处理使数值降低了 12.5%。",
            }
        ]

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def pixel_counter(text, images):
        # Deterministic processor stand-in for algorithm tests, not a production
        # token estimator. Real acceptance uses llama.cpp/libmtmd.
        from PIL import Image as PilImage

        count = 400
        for image in images:
            with PilImage.open(image.path) as bitmap:
                count += (bitmap.width * bitmap.height) // 48 + 7
        return count

    def test_adaptive_budget_uses_count_provider_after_full_frame_rescaling(self):
        session = FakeLlamaSession(self.root, token_counter=self.pixel_counter)
        result = session.budget(
            page_index=0,
            paragraphs=self.paragraphs,
            images=self.images,
        )
        self.assertEqual(result["status"], "budget")
        self.assertLessEqual(result["budget"]["input_tokens"], 3456)
        self.assertTrue(
            all(
                value <= 1024
                for value in result["budget"]["image_added_tokens_by_image"]
            )
        )
        self.assertEqual(result["budget"]["context_tokens"], 4096)
        self.assertEqual(result["budget"]["output_tokens"], 512)
        self.assertEqual(result["budget"]["safety_tokens"], 128)
        self.assertTrue(
            all(row["full_image_preserved"] for row in result["image_processing"])
        )
        self.assertTrue(all(row["crop"] is None for row in result["image_processing"]))
        self.assertTrue(
            any(
                row["operation"] == "rescale_full_image"
                for row in result["image_processing"]
            )
        )
        self.assertTrue(result["budget_history"])
        session.close()

    def test_oversized_text_fails_closed_without_truncation(self):
        observed_prompts = []

        def too_long(prompt, images):
            observed_prompts.append(prompt)
            return 3500 + sum(10 for _ in images)

        session = FakeLlamaSession(self.root, token_counter=too_long)
        result = session.budget(
            page_index=0, paragraphs=self.paragraphs, images=self.images
        )
        self.assertEqual(result["status"], "needs_visual")
        self.assertEqual(result["budget"]["input_tokens"], 3520)
        self.assertTrue(all("12.5%" in prompt for prompt in observed_prompts))
        self.assertGreaterEqual(len(set(observed_prompts)), 1)
        session.close()

    def test_128_added_token_floor_returns_needs_visual(self):
        def floor_over_limit(_prompt, images):
            return 3500 + 129 * len(images)

        session = FakeLlamaSession(self.root, token_counter=floor_over_limit)
        result = session.budget(
            page_index=0, paragraphs=self.paragraphs, images=self.images
        )
        self.assertEqual(result["status"], "needs_visual")
        self.assertFalse(result["budget"]["fits"])
        self.assertEqual(result["budget"]["per_image_added_token_limit"], 128)
        self.assertIn(
            "rescale_attempts_exhausted", json.dumps(result["budget_history"])
        )
        session.close()

    def test_review_retries_invalid_json_once_then_caches_complete_result(self):
        responses = iter(["not json", '{"findings":[]}'])

        def generate(_prompt, _images, max_tokens):
            self.assertEqual(max_tokens, 512)
            return next(responses), "stop"

        session = FakeLlamaSession(
            self.root,
            token_counter=lambda _prompt, images: 400 + 100 * len(images),
            generator=generate,
        )
        first = session.review(
            page_index=0, paragraphs=self.paragraphs, images=self.images
        )
        self.assertEqual(first["status"], "reviewed")
        self.assertEqual(first["attempts"], 2)
        self.assertFalse(first["cache_hit"])
        second = session.review(
            page_index=0, paragraphs=self.paragraphs, images=self.images
        )
        self.assertTrue(second["cache_hit"])
        self.assertEqual(second["findings"], [])
        self.assertEqual(session.server_starts, 1)
        session.close()

    def test_semantic_evidence_is_validated_before_cache(self):
        finding = {
            "type": "number_unit_change",
            "paragraph_id": "p1",
            "source_evidence": "12.5%",
            "translation_evidence": "12.5%",
            "image_index": 0,
            "region_norm": [0.1, 0.2, 0.6, 0.4],
            "severity": "high",
            "rationale": "The percentage value is visible in both excerpts.",
        }
        session = FakeLlamaSession(
            self.root,
            token_counter=lambda _prompt, images: 500 + 50 * len(images),
            generator=lambda *_args: (json.dumps({"findings": [finding]}), "stop"),
        )
        result = session.review(
            page_index=0, paragraphs=self.paragraphs, images=self.images
        )
        self.assertEqual(result["status"], "reviewed")
        mapped = result["findings"][0]["pdf_region"]
        self.assertEqual(mapped, [20.0, 40.0, 70.0, 60.0])
        session.close()

    def test_actual_token_endpoint_rejects_estimated_or_malformed_values(self):
        session = FakeLlamaSession(self.root)
        with patch.object(
            session, "_http_json", return_value={"input_tokens": "about 200"}
        ):
            with self.assertRaises(VisionProtocolError):
                session._actual_input_tokens("prompt", ())
        session.close()

    def test_manifest_hashes_are_checked_before_launch(self):
        server = self.root / "llama-server"
        model = self.root / "model.gguf"
        mmproj = self.root / "mmproj.gguf"
        server.write_bytes(b"server")
        server.chmod(0o755)
        model.write_bytes(b"model")
        mmproj.write_bytes(b"mmproj")
        session = llama.LlamaVisionSession(
            server_path=server,
            model_path=model,
            mmproj_path=mmproj,
            phase_lock_path=self.root / "phase.lock",
            endpoint_registry_path=self.root / "endpoints.json",
        )
        model_hash = hashlib.sha256(b"model").hexdigest()
        mmproj_hash = hashlib.sha256(b"mmproj").hexdigest()
        with (
            patch.object(llama, "MODEL_SHA256", model_hash),
            patch.object(llama, "MMPROJ_SHA256", mmproj_hash),
        ):
            manifest = session._validate_runtime()
        self.assertEqual(manifest["llama_commit"], llama.LLAMA_COMMIT)
        self.assertEqual(manifest["model_sha256"], model_hash)
        with patch.object(llama, "MODEL_SHA256", "0" * 64):
            with self.assertRaises(VisionRuntimeUnavailable):
                session._validate_runtime()
        session.close()

    def test_cancel_event_interrupts_blocking_http_and_reaps_server_before_unlock(self):
        session = FakeLlamaSession(self.root)
        started = threading.Event()

        class FakeProcess:
            def __init__(self):
                self.returncode = None
                self.terminated = threading.Event()

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15
                self.terminated.set()

            def kill(self):
                self.returncode = -9
                self.terminated.set()

            def wait(self, timeout=None):
                if self.returncode is None:
                    raise subprocess.TimeoutExpired("fake-llama", timeout)
                return self.returncode

        class FakeLease:
            released = False

            def release(self):
                self.released = True

        process = FakeProcess()
        lease = FakeLease()
        session._process = process
        session._phase_lease = lease
        session._base_url = "http://127.0.0.1:34321"
        cancel_event = threading.Event()
        outcomes = []

        def blocked_urlopen(_request, timeout=None):
            started.set()
            process.terminated.wait(timeout=5)
            raise OSError("fake server exited")

        def request():
            try:
                session._http_json(
                    "POST",
                    "/v1/chat/completions",
                    {},
                    timeout=10,
                    cancel_event=cancel_event,
                )
            except BaseException as exc:
                outcomes.append(exc)

        with patch.object(llama.urllib.request, "urlopen", side_effect=blocked_urlopen):
            caller = threading.Thread(target=request)
            caller.start()
            self.assertTrue(started.wait(timeout=2))
            cancel_event.set()
            caller.join(timeout=5)
        self.assertFalse(caller.is_alive())
        self.assertEqual(len(outcomes), 1)
        self.assertIsInstance(outcomes[0], LeaseCancelled)
        self.assertEqual(process.returncode, -15)
        self.assertIsNone(session._process)
        self.assertIsNone(session._phase_lease)
        self.assertTrue(lease.released)

    def test_resource_pause_interrupts_blocking_http_and_reaps_server(self):
        session = FakeLlamaSession(self.root)
        started = threading.Event()

        class FakeProcess:
            def __init__(self):
                self.returncode = None
                self.terminated = threading.Event()

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15
                self.terminated.set()

            def kill(self):
                self.returncode = -9
                self.terminated.set()

            def wait(self, timeout=None):
                if self.returncode is None:
                    raise subprocess.TimeoutExpired("fake-llama", timeout)
                return self.returncode

        class FakeLease:
            released = False

            def release(self):
                self.released = True

        class PausedMonitor:
            paused = True
            pause_reason = "memory_pressure_held"

            def stop(self):
                return []

            def summary(self):
                return {"pause_requested": True, "pause_reason": self.pause_reason}

        process = FakeProcess()
        lease = FakeLease()
        session._process = process
        session._phase_lease = lease
        session._monitor = PausedMonitor()
        session._base_url = "http://127.0.0.1:34322"

        def blocked_urlopen(_request, timeout=None):
            started.set()
            process.terminated.wait(timeout=5)
            raise OSError("fake server exited")

        with patch.object(llama.urllib.request, "urlopen", side_effect=blocked_urlopen):
            with self.assertRaisesRegex(ResourcePauseRequested, "memory_pressure_held"):
                session._http_json("POST", "/v1/chat/completions", {}, timeout=10)
        self.assertTrue(started.is_set())
        self.assertEqual(process.returncode, -15)
        self.assertIsNone(session._process)
        self.assertIsNone(session._phase_lease)
        self.assertTrue(lease.released)

    def test_llama_server_reap_timeout_keeps_process_and_phase_lock(self):
        session = FakeLlamaSession(self.root)

        class UnreapableProcess:
            returncode = None
            kill_calls = 0

            def poll(self):
                return None

            def terminate(self):
                pass

            def kill(self):
                self.kill_calls += 1

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("fake-llama", timeout)

        class FakeLease:
            released = False

            def release(self):
                self.released = True

        process = UnreapableProcess()
        lease = FakeLease()
        session._process = process
        session._phase_lease = lease
        with self.assertRaisesRegex(
            llama.LlamaVisionError, "model phase lock retained"
        ):
            session._stop_server(release_lease=True)
        self.assertIs(session._process, process)
        self.assertIs(session._phase_lease, lease)
        self.assertFalse(lease.released)
        self.assertEqual(process.kill_calls, 1)


if __name__ == "__main__":
    unittest.main()
