"""Runtime resource readings are diagnostic and never pause translation."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pdf2zh.retain_resources import ResourceMonitor, ResourcePolicy


class ResourcePolicySettingsTests(unittest.TestCase):
    def test_all_pause_thresholds_can_be_explicitly_disabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "policy.json"
            path.write_text(
                json.dumps(
                    {
                        "soft_limits_enabled": False,
                        "critical_pressure_guard_enabled": False,
                    }
                )
            )
            policy = ResourcePolicy.for_runtime(path)
            self.assertFalse(policy.should_wait_for_pressure(4))
            monitor = ResourceMonitor(policy=policy)
            for level in (2, 3, 4):
                monitor._evaluate_limits(100.0, level, 2 * 1024**3)
                monitor._evaluate_limits(200.0, level, 2 * 1024**3)
            self.assertFalse(monitor.paused)

    def test_runtime_policy_disables_all_resource_pauses_and_keeps_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json"
            path.write_text(json.dumps({"soft_limits_enabled": False}))
            policy = ResourcePolicy.for_runtime(path)
        self.assertIsNone(policy.warning_pressure_seconds)
        self.assertIsNone(policy.swap_growth_limit_bytes)
        self.assertFalse(policy.critical_pressure_guard_enabled)
        self.assertFalse(policy.should_wait_for_pressure(2))
        self.assertFalse(policy.should_wait_for_pressure(4))
        monitor = ResourceMonitor(
            policy=policy,
            rss_reader=lambda pid: 123,
            physical_reader=lambda pid: 456,
            pressure_reader=lambda: 2,
            swap_reader=lambda: 2 * 1024**3,
        )
        monitor._started = 0
        monitor._start_swap = 0
        monitor._evaluate_limits(1, 2, 300 * 1024**2)
        monitor._evaluate_limits(100, 2, 2 * 1024**3)
        self.assertFalse(monitor.paused)
        sample = monitor.sample_once()
        self.assertEqual(sample.memory_pressure_level, 2)
        self.assertEqual(sample.stage_swap_growth_bytes, 2 * 1024**3)
        self.assertEqual(sample.process_tree_rss_bytes, 123)
        monitor._evaluate_limits(101, 4, 2 * 1024**3)
        self.assertFalse(monitor.paused)

    def test_runtime_config_cannot_reenable_resource_pauses(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json"
            for value in (
                None,
                "{broken",
                "[]",
                '{"soft_limits_enabled": true}',
                '{"soft_limits_enabled": "false"}',
            ):
                if value is not None:
                    path.write_text(value)
                policy = ResourcePolicy.for_runtime(path)
                self.assertIsNone(policy.warning_pressure_seconds)
                self.assertIsNone(policy.swap_growth_limit_bytes)
                self.assertFalse(policy.critical_pressure_guard_enabled)
                self.assertFalse(policy.should_wait_for_pressure(2))
                self.assertFalse(policy.should_wait_for_pressure(4))

    def test_warning_translation_reaches_pipeline_without_queue_or_model_cooling(self):
        from pdf2zh.retain_backend import translate_retain

        policy = ResourcePolicy(
            warning_pressure_seconds=None, swap_growth_limit_bytes=None
        )
        events = []

        class Progress:
            def __call__(self, value):
                pass

            def detail(self, **kw):
                events.append(kw)

        class OllamaTranslator:
            manages_phase = True

        class Monitor:
            paused = False
            pressure_reader = staticmethod(lambda: 2)

            def __init__(self, **kw):
                self.kw = kw

            def start(self):
                callback = self.kw.get("on_sample")
                if callback:
                    callback(SimpleNamespace(memory_pressure_level=2))
                return self

            def stop(self):
                pass

            def write_jsonl(self, path):
                Path(path).write_text("")

            def summary(self):
                return {
                    "policy": {
                        "warning_pressure_seconds": None,
                        "swap_growth_limit_bytes": None,
                    }
                }

        def implementation(*args, **kwargs):
            guard = kwargs["cancel_event"]
            self.assertIsNone(guard.soft_backoff)
            self.assertFalse(guard.is_set())
            return {"pipeline_reached": True}

        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "pdf2zh.retain_resources.ResourcePolicy.for_runtime",
                return_value=policy,
            ),
            patch("pdf2zh.retain_resources.ResourceMonitor", Monitor),
            patch(
                "pdf2zh.retain_resources.read_system_memory_pressure", return_value=2
            ),
            patch(
                "pdf2zh.retain_backend._translate_retain_impl",
                side_effect=implementation,
            ) as pipeline,
            patch("requests.post"),
        ):
            result = translate_retain(
                "not-opened.pdf",
                folder,
                OllamaTranslator,
                envs={
                    "OLLAMA_HOST": "http://127.0.0.1:11436",
                    "OLLAMA_MODEL": "test-no-inference",
                },
                lang_in="en",
                lang_out="zh",
                progress=Progress(),
            )
            self.assertTrue(result["pipeline_reached"])
            self.assertEqual(pipeline.call_count, 1)
        self.assertFalse(
            any(e["stage"] in {"queued", "resource_paused"} for e in events)
        )


if __name__ == "__main__":
    unittest.main()
