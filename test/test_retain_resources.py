import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from pdf2zh import retain_resources
from pdf2zh.retain_resources import (
    LeaseCancelled,
    PhaseBusy,
    PhaseLease,
    ResourceMonitor,
    ResourcePauseRequested,
    ResourcePolicy,
    _parse_swap_bytes,
)


class RetainResourceTests(unittest.TestCase):
    def test_swap_sizes_parse_kib_mib_and_gib(self):
        self.assertEqual(_parse_swap_bytes("used = 2.00M"), 2 * 1024 * 1024)
        self.assertEqual(
            _parse_swap_bytes("vm.swapusage: used = 1.50G"), int(1.5 * 1024**3)
        )
        self.assertEqual(_parse_swap_bytes("no swap information"), None)

    def test_phase_lease_writes_owner_stage_and_released_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = Path(temp_dir) / "phase.lock"
            with PhaseLease(lock_path, stage="translate", timeout=0):
                active = json.loads(lock_path.read_text())
                self.assertTrue(active["active"])
                self.assertEqual(active["stage"], "translate")
                self.assertEqual(active["pid"], os.getpid())
            released = json.loads(lock_path.read_text())
            self.assertFalse(released["active"])

    def test_phase_lease_blocks_an_independent_process(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = Path(temp_dir) / "phase.lock"
            code = (
                "from pdf2zh.retain_resources import PhaseLease,PhaseBusy;"
                f"p={str(lock_path)!r};"
                "\ntry: PhaseLease(p,stage='vision',timeout=0).acquire()"
                "\nexcept PhaseBusy: print('busy')"
            )
            with PhaseLease(lock_path, stage="translate", timeout=0):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    env={
                        **os.environ,
                        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                    },
                    timeout=5,
                )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("busy", result.stdout)

    def test_cancelled_wait_does_not_acquire_lease(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            event = threading.Event()
            event.set()
            with self.assertRaises(LeaseCancelled):
                PhaseLease(Path(temp_dir) / "phase.lock", cancel_event=event).acquire()

    def test_lock_timeout_reports_busy(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lock_path = Path(temp_dir) / "phase.lock"
            with PhaseLease(lock_path, stage="translate", timeout=0):
                with self.assertRaises(PhaseBusy):
                    PhaseLease(lock_path, stage="visual", timeout=0).acquire()

    def test_critical_pressure_is_sampled_without_automatic_pause(self):
        monitor = ResourceMonitor(
            policy=ResourcePolicy(critical_pressure_level=4),
            pressure_reader=lambda: 4,
            swap_reader=lambda: 100,
            rss_reader=lambda _pid: 1234,
        )
        monitor._started = 10.0
        monitor._start_swap = 100
        sample = monitor.sample_once()
        self.assertFalse(monitor.paused)
        self.assertIsNone(monitor.pause_reason)
        self.assertEqual(sample.process_tree_rss_bytes, 1234)
        monitor.raise_if_paused()

    def test_warning_pressure_must_persist_ten_seconds(self):
        monitor = ResourceMonitor(
            policy=ResourcePolicy(warning_pressure_seconds=10),
            pressure_reader=lambda: 2,
            swap_reader=lambda: 0,
            rss_reader=lambda _pid: 100,
        )
        monitor._started = 0
        monitor._start_swap = 0
        monitor._evaluate_limits(100.0, 2, 0)
        self.assertFalse(monitor.paused)
        monitor._evaluate_limits(109.9, 2, 0)
        self.assertFalse(monitor.paused)
        monitor._evaluate_limits(110.1, 2, 0)
        self.assertTrue(monitor.paused)

    def test_swap_growth_threshold_is_exact_and_pauses(self):
        monitor = ResourceMonitor(
            policy=ResourcePolicy(swap_growth_limit_bytes=256 * 1024 * 1024),
            pressure_reader=lambda: 1,
            swap_reader=lambda: 0,
            rss_reader=lambda _pid: 100,
        )
        monitor._started = 1
        monitor._start_swap = 1
        monitor._evaluate_limits(2.0, 1, 256 * 1024 * 1024 - 1)
        self.assertFalse(monitor.paused)
        monitor._evaluate_limits(3.0, 1, 256 * 1024 * 1024)
        self.assertTrue(monitor.paused)
        self.assertIn("stage_swap_growth_bytes", monitor.pause_reason)

    def test_rss_physical_and_mlx_metrics_are_kept_separate(self):
        class Mlx:
            @staticmethod
            def get_active_memory():
                return 5

            @staticmethod
            def get_peak_memory():
                return 8

            @staticmethod
            def get_cache_memory():
                return 2

        monitor = ResourceMonitor(
            mlx_core=Mlx,
            pressure_reader=lambda: 1,
            swap_reader=lambda: 100,
            rss_reader=lambda _pid: 123,
            physical_reader=lambda _pid: 456,
        )
        monitor._started = 1
        monitor._start_swap = 100
        sample = monitor.sample_once()
        self.assertEqual(sample.process_tree_rss_bytes, 123)
        self.assertEqual(sample.process_tree_physical_footprint_bytes, 456)
        self.assertEqual(sample.mlx_active_bytes, 5)
        self.assertEqual(sample.mlx_peak_bytes, 8)
        summary = monitor.summary()
        self.assertEqual(summary["max_process_tree_rss_bytes"], 123)
        self.assertEqual(summary["max_process_tree_physical_footprint_bytes"], 456)

    def test_physical_reader_receives_configured_root_pid(self):
        seen = []
        monitor = ResourceMonitor(
            root_pid=4242,
            pressure_reader=lambda: 1,
            swap_reader=lambda: 10,
            rss_reader=lambda pid: 20 if pid == 4242 else 0,
            physical_reader=lambda pid: seen.append(pid) or 30,
        )
        monitor._started = 1
        monitor._start_swap = 10
        sample = monitor.sample_once()
        self.assertEqual(seen, [4242])
        self.assertEqual(sample.process_tree_physical_footprint_bytes, 30)

    def test_physical_footprint_is_null_when_safe_probe_is_unavailable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(
                retain_resources, "work_root", return_value=Path(temp_dir)
            ):
                self.assertIsNone(
                    retain_resources.process_tree_physical_footprint_bytes(os.getpid())
                )

    def test_jsonl_records_per_sample_with_null_distinct_footprint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            monitor = ResourceMonitor(
                pressure_reader=lambda: 1,
                swap_reader=lambda: 0,
                rss_reader=lambda _pid: 500,
                physical_reader=lambda _pid: None,
            )
            monitor._started = 1
            monitor._start_swap = 0
            monitor.sample_once()
            path = monitor.write_jsonl(Path(temp_dir) / "resources.jsonl")
            row = json.loads(path.read_text().strip())
            self.assertEqual(row["process_tree_rss_bytes"], 500)
            self.assertIsNone(row["process_tree_physical_footprint_bytes"])


if __name__ == "__main__":
    unittest.main()
