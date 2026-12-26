"""Process isolation, model phase leasing, and resource guardrails for Retain.

The visual reviewer runs in its own process so that exiting the process releases
MLX/Metal allocations.  This module deliberately does not import MLX; the worker
passes its ``mlx.core`` module to :class:`ResourceMonitor` after it starts.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from pdf2zh.retain_paths import work_root
from typing import Any, Callable, Optional

DEFAULT_PHASE_LOCK = work_root() / "runtime" / "model-phase.lock"


class PhaseBusy(TimeoutError):
    """The model phase lease was not available within the requested wait."""


class LeaseCancelled(InterruptedError):
    """Waiting for a model phase lease was cancelled by the caller."""


class ResourcePauseRequested(RuntimeError):
    """The configured system resource limit asks the current stage to pause."""


class PhaseLease:
    """Cross-process exclusive lease shared by translation and vision stages.

    Uses advisory ``flock`` and keeps its file descriptor open for the context's
    lifetime.  A killed worker automatically releases the operating-system lock.
    ``stage`` is written as diagnostic metadata only after the lock is acquired.
    """

    def __init__(
        self,
        path: os.PathLike[str] | str = DEFAULT_PHASE_LOCK,
        stage: str = "unspecified",
        timeout: Optional[float] = 0,
        cancel_event: Any = None,
        poll_interval: float = 0.1,
    ) -> None:
        self.path = Path(path)
        self.stage = str(stage)
        self.timeout = timeout
        self.cancel_event = cancel_event
        self.poll_interval = max(0.01, float(poll_interval))
        self._fd: Optional[int] = None
        self.acquired_at: Optional[str] = None

    def acquire(self) -> "PhaseLease":
        if self._fd is not None:
            return self
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        started = time.monotonic()
        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                os.close(fd)
                raise LeaseCancelled("cancelled while waiting for model phase")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if (
                    self.timeout is not None
                    and time.monotonic() - started >= self.timeout
                ):
                    os.close(fd)
                    raise PhaseBusy(f"model phase is busy: {self.path}")
                time.sleep(self.poll_interval)

        self._fd = fd
        self.acquired_at = datetime.now(timezone.utc).isoformat()
        self._write_metadata(active=True)
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        import fcntl

        fd, self._fd = self._fd, None
        with contextlib.suppress(OSError):
            self._write_metadata(active=False, fd=fd)
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)

    def _write_metadata(self, active: bool, fd: Optional[int] = None) -> None:
        target_fd = self._fd if fd is None else fd
        if target_fd is None:
            return
        record = {
            "active": bool(active),
            "pid": os.getpid(),
            "stage": self.stage,
            "acquired_at": self.acquired_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        data = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
        os.ftruncate(target_fd, 0)
        os.lseek(target_fd, 0, os.SEEK_SET)
        os.write(target_fd, data)
        os.fsync(target_fd)

    def __enter__(self) -> "PhaseLease":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def read_system_memory_pressure() -> Optional[int]:
    """Return macOS VM pressure level, or ``None`` on unsupported systems."""
    if sys.platform != "darwin":
        return None
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return int(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


_SIZE_RE = re.compile(r"\bused\s*=\s*([0-9.]+)\s*([KMGTP]?)", re.I)
_UNIT_FACTORS = {
    "": 1,
    "K": 1024,
    "M": 1024**2,
    "G": 1024**3,
    "T": 1024**4,
    "P": 1024**5,
}


def _parse_swap_bytes(text: str) -> Optional[int]:
    match = _SIZE_RE.search(text)
    if not match:
        return None
    try:
        return int(float(match.group(1)) * _UNIT_FACTORS[match.group(2).upper()])
    except (ValueError, KeyError):
        return None


def read_swap_used_bytes() -> Optional[int]:
    """Return currently used swap bytes on macOS, if available."""
    if sys.platform != "darwin":
        return None
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "vm.swapusage"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return _parse_swap_bytes(result.stdout)
    except (OSError, subprocess.SubprocessError):
        return None


def process_tree_rss_bytes(root_pid: Optional[int] = None) -> int:
    """Best-effort RSS of a process and all currently living descendants."""
    root_pid = os.getpid() if root_pid is None else int(root_pid)
    try:
        import psutil  # type: ignore[import-not-found]

        root = psutil.Process(root_pid)
        processes = [root, *root.children(recursive=True)]
        total = 0
        for process in processes:
            with contextlib.suppress(psutil.Error):
                total += int(process.memory_info().rss)
        return total
    except Exception:
        # psutil is optional in the isolated runtime; use `ps` as a fallback.
        try:
            result = subprocess.run(
                ["/bin/ps", "-axo", "pid=,ppid=,rss="],
                capture_output=True,
                text=True,
                timeout=2,
            )
            parents: dict[int, list[int]] = {}
            rss: dict[int, int] = {}
            for line in result.stdout.splitlines():
                fields = line.split()
                if len(fields) != 3:
                    continue
                pid, ppid, kib = map(int, fields)
                parents.setdefault(ppid, []).append(pid)
                rss[pid] = kib * 1024
            pending, seen = [root_pid], set()
            while pending:
                pid = pending.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                pending.extend(parents.get(pid, []))
            return sum(rss.get(pid, 0) for pid in seen)
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0


def process_tree_physical_footprint_bytes(
    root_pid: Optional[int] = None,
) -> Optional[int]:
    """Safely sum macOS process-tree footprints using the isolated C probe.

    RSS remains a separate metric.  The helper is intentionally a subprocess so
    any native ABI problem is contained; missing, incomplete, or failed samples
    return ``None`` instead of a partial total.
    """
    if sys.platform != "darwin":
        return None
    root_pid = os.getpid() if root_pid is None else int(root_pid)
    try:
        import psutil  # type: ignore[import-not-found]

        root = psutil.Process(root_pid)
        pids = [root_pid, *(int(child.pid) for child in root.children(recursive=True))]
    except Exception:
        return None
    probe = work_root() / "vision-runtime" / "footprint_probe"
    if not probe.is_file():
        return None
    try:
        result = subprocess.run(
            [str(probe), *(str(pid) for pid in pids)],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    values: dict[int, int] = {}
    try:
        for line in result.stdout.splitlines():
            pid_text, footprint_text = line.split()
            values[int(pid_text)] = int(footprint_text)
    except (ValueError, TypeError):
        return None
    if set(values) != set(pids):
        return None
    return sum(values.values())


def _mlx_bytes(mlx_core: Any, name: str) -> Optional[int]:
    if mlx_core is None:
        return None
    fn = getattr(mlx_core, name, None)
    if fn is None:
        return None
    try:
        return int(fn())
    except Exception:
        return None


@dataclass(frozen=True)
class ResourcePolicy:
    sample_interval_seconds: float = 1.0
    warning_pressure_seconds: Optional[float] = None
    swap_growth_limit_bytes: Optional[int] = None
    warning_pressure_level: int = 2
    critical_pressure_level: int = 4
    critical_pressure_guard_enabled: bool = False

    @classmethod
    def for_runtime(cls, config_path=None):
        """Keep runtime resource samples for diagnostics without automatic gates.

        ``config_path`` remains accepted for compatibility with existing callers;
        resource-policy files no longer pause or queue translation jobs.
        """
        return cls(
            warning_pressure_seconds=None,
            swap_growth_limit_bytes=None,
            critical_pressure_guard_enabled=False,
        )

    def should_wait_for_pressure(self, level):
        if level is None:
            return False
        if self.critical_pressure_guard_enabled and (
            level >= self.critical_pressure_level or level > self.warning_pressure_level
        ):
            return True
        return (
            level == self.warning_pressure_level
            and self.warning_pressure_seconds is not None
        )


@dataclass
class ResourceSample:
    timestamp: str
    elapsed_seconds: float
    process_tree_rss_bytes: int
    process_tree_physical_footprint_bytes: Optional[int]
    mlx_active_bytes: Optional[int]
    mlx_peak_bytes: Optional[int]
    mlx_cache_bytes: Optional[int]
    memory_pressure_level: Optional[int]
    swap_used_bytes: Optional[int]
    stage_swap_growth_bytes: Optional[int]


class ResourceMonitor:
    """Sample process/MLX/system resources and optionally request a stage pause."""

    def __init__(
        self,
        *,
        root_pid: Optional[int] = None,
        mlx_core: Any = None,
        policy: Optional[ResourcePolicy] = None,
        on_sample: Optional[Callable[[ResourceSample], None]] = None,
        on_pause: Optional[Callable[[str], None]] = None,
        pressure_reader: Callable[[], Optional[int]] = read_system_memory_pressure,
        swap_reader: Callable[[], Optional[int]] = read_swap_used_bytes,
        rss_reader: Callable[[Optional[int]], int] = process_tree_rss_bytes,
        physical_reader: Callable[
            [Optional[int]], Optional[int]
        ] = process_tree_physical_footprint_bytes,
    ) -> None:
        self.root_pid = os.getpid() if root_pid is None else int(root_pid)
        self.mlx_core = mlx_core
        self.policy = policy if policy is not None else ResourcePolicy.for_runtime()
        self.on_sample = on_sample
        self.on_pause = on_pause
        self.pressure_reader = pressure_reader
        self.swap_reader = swap_reader
        self.rss_reader = rss_reader
        self.physical_reader = physical_reader
        self.pause_event = threading.Event()
        self.pause_reason: Optional[str] = None
        self.samples: list[ResourceSample] = []
        self._started = 0.0
        self._start_swap: Optional[int] = None
        self._warning_since: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._sample_lock = threading.Lock()

    def start(self, *, sample_immediately: bool = True) -> "ResourceMonitor":
        if self._thread is not None:
            return self
        self._started = time.monotonic()
        self._start_swap = self.swap_reader()
        if sample_immediately:
            self.sample_once()
        self._thread = threading.Thread(
            target=self._run,
            name="retain-resource-monitor",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> list[ResourceSample]:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(2.0, self.policy.sample_interval_seconds * 2))
        return list(self.samples)

    def _run(self) -> None:
        interval = max(0.1, float(self.policy.sample_interval_seconds))
        while not self._stop.wait(interval):
            self.sample_once()

    def sample_once(self) -> ResourceSample:
        now = time.monotonic()
        pressure = self.pressure_reader()
        swap = self.swap_reader()
        growth = None
        if swap is not None and self._start_swap is not None:
            growth = max(0, swap - self._start_swap)
        sample = ResourceSample(
            timestamp=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=max(0.0, now - self._started) if self._started else 0.0,
            process_tree_rss_bytes=int(self.rss_reader(self.root_pid) or 0),
            process_tree_physical_footprint_bytes=self.physical_reader(self.root_pid),
            mlx_active_bytes=_mlx_bytes(self.mlx_core, "get_active_memory"),
            mlx_peak_bytes=_mlx_bytes(self.mlx_core, "get_peak_memory"),
            mlx_cache_bytes=_mlx_bytes(self.mlx_core, "get_cache_memory"),
            memory_pressure_level=pressure,
            swap_used_bytes=swap,
            stage_swap_growth_bytes=growth,
        )
        with self._sample_lock:
            self.samples.append(sample)
        if self.on_sample is not None:
            with contextlib.suppress(Exception):
                self.on_sample(sample)
        self._evaluate_limits(now, pressure, growth)
        return sample

    def _request_pause(self, reason: str) -> None:
        if self.pause_event.is_set():
            return
        self.pause_reason = reason
        self.pause_event.set()
        if self.on_pause is not None:
            with contextlib.suppress(Exception):
                self.on_pause(reason)

    def _evaluate_limits(
        self,
        now: float,
        pressure: Optional[int],
        swap_growth: Optional[int],
    ) -> None:
        if (
            self.policy.critical_pressure_guard_enabled
            and pressure is not None
            and pressure >= self.policy.critical_pressure_level
        ):
            self._request_pause(f"critical_memory_pressure:{pressure}")
            return
        # Unknown non-normal values above the warning band are treated as
        # critical because the level scale can vary between macOS releases.
        if (
            self.policy.critical_pressure_guard_enabled
            and pressure is not None
            and pressure > self.policy.warning_pressure_level
        ):
            self._request_pause(f"high_memory_pressure:{pressure}")
            return
        if (
            pressure == self.policy.warning_pressure_level
            and self.policy.warning_pressure_seconds is not None
        ):
            if self._warning_since is None:
                self._warning_since = now
            elif now - self._warning_since >= self.policy.warning_pressure_seconds:
                self._request_pause(
                    f"memory_pressure_warning_held:{pressure}:"
                    f"{now - self._warning_since:.1f}s"
                )
                return
        else:
            self._warning_since = None
        if (
            swap_growth is not None
            and self.policy.swap_growth_limit_bytes is not None
            and swap_growth >= self.policy.swap_growth_limit_bytes
        ):
            self._request_pause(f"stage_swap_growth_bytes:{swap_growth}")

    @property
    def paused(self) -> bool:
        return self.pause_event.is_set()

    def raise_if_paused(self) -> None:
        if self.pause_event.is_set():
            raise ResourcePauseRequested(self.pause_reason or "resource limit reached")

    def summary(self) -> dict[str, Any]:
        samples = list(self.samples)
        rss_values = [row.process_tree_rss_bytes for row in samples]
        footprint_values = [
            row.process_tree_physical_footprint_bytes
            for row in samples
            if row.process_tree_physical_footprint_bytes is not None
        ]
        mlx_values = [
            row.mlx_active_bytes for row in samples if row.mlx_active_bytes is not None
        ]
        peak_values = [
            row.mlx_peak_bytes for row in samples if row.mlx_peak_bytes is not None
        ]
        swap_values = [
            row.stage_swap_growth_bytes
            for row in samples
            if row.stage_swap_growth_bytes is not None
        ]
        return {
            "sample_count": len(samples),
            "sample_interval_seconds": self.policy.sample_interval_seconds,
            "max_process_tree_rss_bytes": max(rss_values, default=None),
            "max_process_tree_physical_footprint_bytes": max(
                footprint_values, default=None
            ),
            "max_mlx_active_bytes": max(mlx_values, default=None),
            "max_mlx_peak_bytes": max(peak_values, default=None),
            "max_stage_swap_growth_bytes": max(swap_values, default=None),
            "pause_requested": self.paused,
            "pause_reason": self.pause_reason,
            "policy": asdict(self.policy),
        }

    def write_jsonl(self, path: os.PathLike[str] | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for sample in self.samples:
                stream.write(json.dumps(asdict(sample), sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return target
