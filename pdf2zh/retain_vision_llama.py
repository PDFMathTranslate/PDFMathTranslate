"""Experimental isolated llama.cpp fallback for RetainPDF visual review.

The llama.cpp server is started as a private child process under the same
phase lock and resource monitor as the MLX worker. Token counts come from
llama.cpp's multimodal input-token endpoint, which parses images through its
libmtmd processor; this module never substitutes a pixel/token estimate.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .retain_resources import (
    DEFAULT_PHASE_LOCK,
    LeaseCancelled,
    PhaseBusy,
    PhaseLease,
    ResourceMonitor,
    ResourcePauseRequested,
    ResourcePolicy,
)
from .retain_vision import (
    ADAPTIVE_IMAGE_TOKEN_LIMITS,
    CONTEXT_TOKENS,
    DEFAULT_CACHE,
    DEFAULT_PROJECT_ENDPOINT_REGISTRY,
    DEFAULT_RUNTIME_ROOT,
    MAX_IMAGE_TOKENS,
    MAX_IMAGES,
    MAX_INPUT_TOKENS,
    OUTPUT_TOKENS,
    SAFETY_TOKENS,
    InvalidReview,
    ReviewImage,
    VisionError,
    VisionProtocolError,
    VisionRuntimeUnavailable,
    _atomic_write,
    _canonical_bytes,
    _file_sha256,
    _validate_paragraphs,
    build_review_prompt,
    validate_review_json,
)

LLAMA_VERSION = "v0.5.0"
LLAMA_COMMIT = "7fe450e19305b828c199d602c23a8337aaa1f03b"
MODEL_REPO = "Qwen/Qwen3-VL-2B-Instruct-GGUF"
MODEL_REVISION = "52d6c8ffea26cc873ac5ad116f8631268d7eb503"
MODEL_FILE = "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
MODEL_SHA256 = "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae"
MMPROJ_FILE = "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"
MMPROJ_SHA256 = "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82"
MODEL_ALIAS = "retain-qwen3-vl-2b-q4km"
LLAMA_ROOT = DEFAULT_RUNTIME_ROOT / "llama-runtime"
DEFAULT_LLAMA_SERVER = LLAMA_ROOT / "build" / "bin" / "llama-server"
DEFAULT_GGUF_DIR = LLAMA_ROOT / "models" / MODEL_REVISION
MAX_PREVIEW_LONG_EDGE = 1280
MAX_RESCALE_ATTEMPTS_PER_IMAGE = 12
MAX_SERVER_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_REVIEW_RETRIES = 1
PROMPT_VERSION_LLAMA = "retain-vision-json-llama-v1"


class LlamaVisionError(VisionError):
    """Base error for llama.cpp fallback failures."""


class LlamaVisionSession:
    """One llama.cpp server process reused across a review batch.

    The public ``budget``, ``review``, ``review_task(s)``, ``cancel`` and
    ``close`` methods intentionally mirror :class:`VisionSession`. The normal
    application continues to use MLX unless a caller explicitly constructs
    this experimental fallback.
    """

    def __init__(
        self,
        *,
        server_path: os.PathLike[str] | str = DEFAULT_LLAMA_SERVER,
        model_path: os.PathLike[str] | str = DEFAULT_GGUF_DIR / MODEL_FILE,
        mmproj_path: os.PathLike[str] | str = DEFAULT_GGUF_DIR / MMPROJ_FILE,
        cache_dir: os.PathLike[str] | str = DEFAULT_CACHE / "llama",
        phase_lock_path: os.PathLike[str] | str = DEFAULT_PHASE_LOCK,
        phase_timeout: Optional[float] = None,
        endpoint_registry_path: (
            os.PathLike[str] | str
        ) = DEFAULT_PROJECT_ENDPOINT_REGISTRY,
        project_model_idle_timeout: Optional[float] = None,
        resource_dir: os.PathLike[str] | str = LLAMA_ROOT / "runs",
        server_command: Optional[Sequence[str]] = None,
        resource_policy: Optional[ResourcePolicy] = None,
        token_counter: Optional[Callable[[str, Sequence[ReviewImage]], int]] = None,
        generator: Optional[
            Callable[[str, Sequence[ReviewImage], int], tuple[str, str]]
        ] = None,
    ) -> None:
        self.server_path = Path(server_path).expanduser().resolve()
        self.model_path = Path(model_path).expanduser().resolve()
        self.mmproj_path = Path(mmproj_path).expanduser().resolve()
        self.cache_dir = Path(cache_dir)
        self.phase_lock_path = Path(phase_lock_path)
        self.phase_timeout = phase_timeout
        self.endpoint_registry_path = Path(endpoint_registry_path)
        self.project_model_idle_timeout = project_model_idle_timeout
        self.resource_dir = Path(resource_dir)
        self.resource_policy = (
            resource_policy
            if resource_policy is not None
            else ResourcePolicy.for_runtime()
        )
        self.server_command_override = list(server_command) if server_command else None
        # Injection points are for deterministic unit tests only. Production
        # uses the pinned llama-server token count and generation endpoints.
        self._token_counter_override = token_counter
        self._generator_override = generator
        self._port: Optional[int] = None
        self._base_url: Optional[str] = None
        self._process: Optional[subprocess.Popen[bytes]] = None
        self._log_stream: Any = None
        self._phase_lease: Optional[PhaseLease] = None
        self._monitor: Optional[ResourceMonitor] = None
        self._monitor_lock = threading.Lock()
        self._lock = threading.RLock()
        self._closed = False
        self._stop_event = threading.Event()
        self._started_at: Optional[str] = None
        self._resource_log: Optional[Path] = None
        self._server_log: Optional[Path] = None
        self._resource_samples_path: Optional[Path] = None
        self._resource_samples: list[dict[str, Any]] = []
        self._last_resource_summary: Optional[dict[str, Any]] = None
        self._last_server_exit_code: Optional[int] = None
        self._ollama_preflight: list[dict[str, Any]] = []
        self.session_id = uuid.uuid4().hex

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _validate_runtime(self) -> dict[str, Any]:
        if not self.server_path.is_file():
            raise VisionRuntimeUnavailable(
                f"pinned llama-server is missing: {self.server_path}"
            )
        if not os.access(self.server_path, os.X_OK):
            raise VisionRuntimeUnavailable("llama-server is not executable")
        for path, expected, label in (
            (self.model_path, MODEL_SHA256, MODEL_FILE),
            (self.mmproj_path, MMPROJ_SHA256, MMPROJ_FILE),
        ):
            if not path.is_file():
                raise VisionRuntimeUnavailable(f"pinned GGUF file is missing: {path}")
            actual = self._sha256(path)
            if actual != expected:
                raise VisionRuntimeUnavailable(f"SHA-256 mismatch for {label}")
        if self.server_path == DEFAULT_LLAMA_SERVER.resolve():
            manifest_path = LLAMA_ROOT / "llama-model-manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                build = manifest["llama_cpp"]
                model = manifest["model"]
                files = model["files"]
            except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise VisionRuntimeUnavailable(
                    "pinned llama.cpp runtime manifest is unreadable"
                ) from exc
            if (
                build.get("tag") != LLAMA_VERSION
                or build.get("commit") != LLAMA_COMMIT
                or Path(str(build.get("server_path", ""))).resolve() != self.server_path
                or build.get("server_sha256") != self._sha256(self.server_path)
                or model.get("revision") != MODEL_REVISION
                or files.get(MODEL_FILE, {}).get("sha256") != MODEL_SHA256
                or files.get(MMPROJ_FILE, {}).get("sha256") != MMPROJ_SHA256
            ):
                raise VisionRuntimeUnavailable(
                    "llama.cpp runtime manifest does not match the pinned build/model"
                )
        return {
            "llama_version": LLAMA_VERSION,
            "llama_commit": LLAMA_COMMIT,
            "model_repo": MODEL_REPO,
            "model_revision": MODEL_REVISION,
            "model_file": str(self.model_path),
            "model_sha256": MODEL_SHA256,
            "mmproj_file": str(self.mmproj_path),
            "mmproj_sha256": MMPROJ_SHA256,
        }

    def _project_model_urls(self) -> list[str]:
        registry = json.loads(self.endpoint_registry_path.read_text(encoding="utf-8"))
        if not isinstance(registry, dict) or not isinstance(
            registry.get("hosts"), list
        ):
            raise ValueError("endpoint registry must contain a hosts array")
        urls: list[str] = []
        for host in registry["hosts"]:
            if not isinstance(host, str) or not host.strip():
                raise ValueError("endpoint registry contains an invalid host")
            url = host.strip().rstrip("/")
            if not url.endswith("/api/ps"):
                url += "/api/ps"
            if urllib.parse.urlsplit(url).hostname not in {
                "127.0.0.1",
                "localhost",
                "::1",
            }:
                raise ValueError("project model endpoints must be loopback hosts")
            if url not in urls:
                urls.append(url)
        if not urls:
            raise ValueError("endpoint registry has no hosts")
        return urls

    @staticmethod
    def _ollama_endpoint_state(url: str) -> dict[str, Any]:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(
                payload.get("models"), list
            ):
                return {
                    "url": url,
                    "state": "unknown",
                    "reason": "unexpected_api_ps_schema",
                }
            models = payload["models"]
            return {
                "url": url,
                "state": "idle" if not models else "models_loaded",
                "loaded_count": len(models),
            }
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", None)
            if isinstance(reason, OSError) and getattr(reason, "errno", None) in {
                61,
                111,
                10061,
            }:
                return {
                    "url": url,
                    "state": "no_server",
                    "reason": "connection_refused",
                }
            return {
                "url": url,
                "state": "unknown",
                "reason": type(reason).__name__ if reason else type(exc).__name__,
            }
        except (OSError, TimeoutError, json.JSONDecodeError) as exc:
            return {"url": url, "state": "unknown", "reason": type(exc).__name__}

    def _wait_for_project_models_idle(self, cancel_event: Any = None) -> None:
        started = time.monotonic()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise LeaseCancelled(
                    "cancelled while waiting for project translation model idle"
                )
            try:
                rows = [
                    self._ollama_endpoint_state(url)
                    for url in self._project_model_urls()
                ]
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                rows = [{"state": "unknown", "reason": type(exc).__name__}]
            item = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "endpoints": rows,
            }
            self._ollama_preflight.append(item)
            if rows and all(row["state"] in {"idle", "no_server"} for row in rows):
                return
            if (
                self.project_model_idle_timeout is not None
                and time.monotonic() - started >= self.project_model_idle_timeout
            ):
                raise TimeoutError(
                    "project model endpoints did not become verifiably idle"
                )
            if cancel_event is not None:
                cancel_event.wait(1.0)
            else:
                time.sleep(1.0)

    @staticmethod
    def _free_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def _record_sample(self, sample: Any) -> None:
        item = asdict(sample)
        with self._monitor_lock:
            self._resource_samples.append(item)
            if self._resource_samples_path is not None:
                with self._resource_samples_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(item, sort_keys=True) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())

    def _on_resource_pause(self, _reason: str) -> None:
        self._closed = True
        self._stop_event.set()
        process = self._process
        if process is not None and process.poll() is None:
            with contextlib.suppress(OSError):
                process.terminate()

    def _start_server(self, cancel_event: Any = None) -> dict[str, Any]:
        with self._lock:
            if self._closed or self._stop_event.is_set():
                raise VisionRuntimeUnavailable("llama vision session is closed")
            if self._process is not None and self._process.poll() is None:
                return {"ready": True, "reused": True}
            runtime_manifest = self._validate_runtime()
            if self._phase_lease is None:
                self._phase_lease = PhaseLease(
                    self.phase_lock_path,
                    stage="visual-review-llama.cpp",
                    timeout=self.phase_timeout,
                    cancel_event=cancel_event,
                ).acquire()
            try:
                self._wait_for_project_models_idle(cancel_event)
                self.resource_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
                suffix = self.session_id[:8]
                self._resource_log = (
                    self.resource_dir / f"llama-vision-resources-{stamp}-{suffix}.jsonl"
                )
                self._server_log = (
                    self.resource_dir / f"llama-vision-server-{stamp}-{suffix}.log"
                )
                self._resource_samples_path = self._resource_log
                self._monitor = ResourceMonitor(
                    root_pid=os.getpid(),
                    policy=self.resource_policy,
                    on_sample=self._record_sample,
                    on_pause=self._on_resource_pause,
                ).start()
                self._monitor.raise_if_paused()
                self._port = self._free_loopback_port()
                self._base_url = f"http://127.0.0.1:{self._port}"
                command = self.server_command_override or [
                    str(self.server_path),
                    "--model",
                    str(self.model_path),
                    "--mmproj",
                    str(self.mmproj_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self._port),
                    "--alias",
                    MODEL_ALIAS,
                    "--ctx-size",
                    str(CONTEXT_TOKENS),
                    "--parallel",
                    "1",
                    "--n-gpu-layers",
                    "99",
                    "--image-max-tokens",
                    str(MAX_IMAGE_TOKENS),
                    "--jinja",
                    "--no-cont-batching",
                    "--no-warmup",
                ]
                self._log_stream = self._server_log.open("ab", buffering=0)
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_stream,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
                self._started_at = datetime.now(timezone.utc).isoformat()
            except BaseException:
                self._stop_server(release_lease=True)
                raise

        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            self._check_cancel(cancel_event)
            process = self._process
            if process is None or process.poll() is not None:
                detail = self._tail_server_log()
                self._stop_server(release_lease=True)
                raise VisionRuntimeUnavailable(
                    f"llama-server exited before ready: {detail}"
                )
            try:
                health = self._http_json(
                    "GET", "/health", timeout=2, cancel_event=cancel_event
                )
                if health.get("status") == "ok":
                    self._check_resource_guard()
                    return {"ready": True, "reused": False, "runtime": runtime_manifest}
            except (OSError, urllib.error.URLError, VisionProtocolError, TimeoutError):
                pass
            self._check_resource_guard()
            time.sleep(0.25)
        self._stop_server(release_lease=True)
        raise TimeoutError("llama-server did not become healthy within 15 minutes")

    def _tail_server_log(self, limit: int = 3000) -> str:
        if self._server_log is None:
            return "no server log"
        with contextlib.suppress(OSError):
            return self._server_log.read_text(encoding="utf-8", errors="replace")[
                -limit:
            ]
        return "server log unavailable"

    def _check_cancel(self, cancel_event: Any = None) -> None:
        monitor = self._monitor
        if monitor is not None and monitor.paused:
            self._check_resource_guard()
        if (
            cancel_event is not None and cancel_event.is_set()
        ) or self._stop_event.is_set():
            self._closed = True
            self._stop_event.set()
            self._stop_server(release_lease=True)
            raise LeaseCancelled("llama visual review was cancelled")

    def _check_resource_guard(self) -> None:
        monitor = self._monitor
        if monitor is not None and monitor.paused:
            reason = monitor.pause_reason or "resource guard requested pause"
            self._closed = True
            self._stop_event.set()
            self._stop_server(release_lease=True)
            raise ResourcePauseRequested(reason)

    def _http_json(
        self,
        method: str,
        path: str,
        body: Optional[dict[str, Any]] = None,
        *,
        timeout: float = 300,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        if self._base_url is None:
            raise VisionRuntimeUnavailable("llama-server has no loopback endpoint")
        data = None if body is None else _canonical_bytes(body)
        request = urllib.request.Request(
            self._base_url + path,
            data=data,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method=method,
        )
        outcome: dict[str, Any] = {}
        finished = threading.Event()

        def perform_request() -> None:
            try:
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        raw = response.read(MAX_SERVER_RESPONSE_BYTES + 1)
                    if len(raw) > MAX_SERVER_RESPONSE_BYTES:
                        raise VisionProtocolError(
                            "llama-server response exceeded 4 MiB"
                        )
                    payload = json.loads(raw.decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    detail = exc.read(2048).decode("utf-8", errors="replace")
                    raise VisionProtocolError(
                        f"llama-server HTTP {exc.code}: {detail}"
                    ) from exc
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    raise VisionRuntimeUnavailable(
                        f"llama-server request failed: {type(exc).__name__}"
                    ) from exc
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise VisionProtocolError(
                        "llama-server returned invalid JSON"
                    ) from exc
                if not isinstance(payload, dict):
                    raise VisionProtocolError(
                        "llama-server response must be a JSON object"
                    )
                outcome["payload"] = payload
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                finished.set()

        request_thread = threading.Thread(
            target=perform_request,
            name="retain-llama-http-request",
            daemon=True,
        )
        request_thread.start()
        deadline = time.monotonic() + max(0.1, float(timeout))
        while not finished.wait(0.1):
            try:
                self._check_resource_guard()
                self._check_cancel(cancel_event)
            except BaseException:
                request_thread.join(timeout=5)
                raise
            if time.monotonic() >= deadline:
                self._closed = True
                self._stop_event.set()
                self._stop_server(release_lease=True)
                request_thread.join(timeout=5)
                raise TimeoutError(
                    f"llama.cpp HTTP request timed out after {timeout:g}s"
                )
        # Handle cancellation/pause that arrived with the completed socket read.
        self._check_resource_guard()
        self._check_cancel(cancel_event)
        error = outcome.get("error")
        if error is not None:
            raise error
        return outcome["payload"]

    @staticmethod
    def _image_data_url(image: ReviewImage) -> str:
        from PIL import Image

        path = Path(image.path)
        with Image.open(path) as bitmap:
            format_name = (bitmap.format or "PNG").upper()
        mime = {
            "JPEG": "image/jpeg",
            "JPG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp",
        }.get(format_name)
        if mime is None:
            raise ValueError(f"unsupported visual review image format: {format_name}")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def _chat_body(self, prompt: str, images: Sequence[ReviewImage]) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image in images:
            content.append(
                {"type": "image_url", "image_url": {"url": self._image_data_url(image)}}
            )
        return {
            "model": MODEL_ALIAS,
            "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def _actual_input_tokens(
        self,
        prompt: str,
        images: Sequence[ReviewImage],
        cancel_event: Any = None,
    ) -> int:
        self._check_resource_guard()
        self._check_cancel(cancel_event)
        if self._token_counter_override is not None:
            value = self._token_counter_override(prompt, images)
        else:
            response = self._http_json(
                "POST",
                "/v1/chat/completions/input_tokens",
                self._chat_body(prompt, images),
                cancel_event=cancel_event,
            )
            value = response.get("input_tokens")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise VisionProtocolError(
                "llama.cpp input-token response has no valid integer input_tokens"
            )
        self._check_resource_guard()
        self._check_cancel(cancel_event)
        return value

    def _count_bundle(
        self,
        prompt: str,
        images: Sequence[ReviewImage],
        cancel_event: Any = None,
    ) -> tuple[int, int, list[int]]:
        # Exact counts come from llama.cpp/libmtmd.  Per-image deltas include
        # any modality marker tokens and therefore act as a conservative cap.
        text_only = self._actual_input_tokens(prompt, (), cancel_event)
        added_by_image: list[int] = []
        for image in images:
            individual = self._actual_input_tokens(prompt, (image,), cancel_event)
            added = individual - text_only
            if added <= 0:
                raise VisionProtocolError(
                    "libmtmd token counter did not account for an image"
                )
            added_by_image.append(added)
        total = self._actual_input_tokens(prompt, images, cancel_event)
        if total < text_only:
            raise VisionProtocolError(
                "multimodal token count is below the text-only count"
            )
        return total, text_only, added_by_image

    @staticmethod
    def _dimensions(path: str) -> tuple[int, int]:
        from PIL import Image

        with Image.open(path) as image:
            return tuple(map(int, image.size))

    @staticmethod
    def _save_full_frame_resize(
        source_path: str, output_path: Path, scale: float
    ) -> tuple[int, int]:
        from PIL import Image

        with Image.open(source_path) as source:
            image = source.convert("RGB")
            width, height = image.size
            new_width = max(64, min(width, int(width * scale)))
            new_height = max(64, min(height, int(height * scale)))
            if (new_width, new_height) == (width, height):
                new_width, new_height = max(64, width - 1), max(64, height - 1)
            resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            resized.save(output_path, format="PNG", optimize=False)
            return new_width, new_height

    @classmethod
    def _make_preview(
        cls, image: ReviewImage, directory: Path, index: int
    ) -> tuple[ReviewImage, tuple[int, int]]:
        from PIL import Image

        original_dimensions = cls._dimensions(image.path)
        with Image.open(image.path) as source:
            rgb = source.convert("RGB")
            width, height = rgb.size
            scale = min(1.0, MAX_PREVIEW_LONG_EDGE / max(width, height))
            size = (max(1, int(width * scale)), max(1, int(height * scale)))
            if size != (width, height):
                rgb = rgb.resize(size, Image.Resampling.LANCZOS)
            path = directory / f"preview-{index}.png"
            rgb.save(path, format="PNG", optimize=False)
        return replace(image, path=str(path.resolve())), original_dimensions

    def _adapt_images(
        self,
        prompt: str,
        images: Sequence[ReviewImage],
        directory: Path,
        cancel_event: Any = None,
    ) -> tuple[list[ReviewImage], dict[str, Any]]:
        current: list[ReviewImage] = []
        source_dimensions: list[tuple[int, int]] = []
        for index, image in enumerate(images):
            self._check_resource_guard()
            self._check_cancel(cancel_event)
            preview, dimensions = self._make_preview(image, directory, index)
            current.append(preview)
            source_dimensions.append(dimensions)
        original_dimensions = [self._dimensions(image.path) for image in current]
        image_rows: list[dict[str, Any]] = []
        first_counts: Optional[list[int]] = None
        history: list[dict[str, Any]] = []
        accepted_budget: Optional[dict[str, Any]] = None

        for target in ADAPTIVE_IMAGE_TOKEN_LIMITS:
            self._check_resource_guard()
            self._check_cancel(cancel_event)
            attempts_for_image = [0 for _ in current]
            while True:
                self._check_resource_guard()
                self._check_cancel(cancel_event)
                total, text_only, added = self._count_bundle(
                    prompt, current, cancel_event
                )
                if first_counts is None:
                    first_counts = list(added)
                over = [index for index, tokens in enumerate(added) if tokens > target]
                if not over:
                    fits = total <= MAX_INPUT_TOKENS
                    history.append(
                        {
                            "phase": "full_frame_actual_token_check",
                            "target_image_added_tokens_each": target,
                            "text_only_input_tokens": text_only,
                            "expanded_input_tokens": total,
                            "image_added_tokens_by_image": list(added),
                            "per_image_within_target": True,
                            "input_within_limit": fits,
                        }
                    )
                    if fits:
                        accepted_budget = {
                            "context_tokens": CONTEXT_TOKENS,
                            "input_token_limit": MAX_INPUT_TOKENS,
                            "input_tokens": total,
                            "text_only_input_tokens": text_only,
                            "output_tokens": OUTPUT_TOKENS,
                            "safety_tokens": SAFETY_TOKENS,
                            "per_image_added_token_limit": ADAPTIVE_IMAGE_TOKEN_LIMITS[
                                0
                            ],
                            "image_added_tokens_by_image": list(added),
                            "image_added_tokens_total": sum(added),
                            "per_image_count_method": "actual_input_tokens_delta_vs_same_text_without_image",
                            "per_image_delta_includes_modality_markers": True,
                            "fits": True,
                            "adaptive_image_token_limits": list(
                                ADAPTIVE_IMAGE_TOKEN_LIMITS
                            ),
                        }
                        break
                    # If text itself consumes the allowance, continue through
                    # all lower image ceilings before failing closed.
                    if target == ADAPTIVE_IMAGE_TOKEN_LIMITS[-1]:
                        accepted_budget = {
                            "context_tokens": CONTEXT_TOKENS,
                            "input_token_limit": MAX_INPUT_TOKENS,
                            "input_tokens": total,
                            "text_only_input_tokens": text_only,
                            "output_tokens": OUTPUT_TOKENS,
                            "safety_tokens": SAFETY_TOKENS,
                            "per_image_added_token_limit": target,
                            "image_added_tokens_by_image": list(added),
                            "image_added_tokens_total": sum(added),
                            "per_image_count_method": "actual_input_tokens_delta_vs_same_text_without_image",
                            "per_image_delta_includes_modality_markers": True,
                            "fits": False,
                            "adaptive_image_token_limits": list(
                                ADAPTIVE_IMAGE_TOKEN_LIMITS
                            ),
                        }
                        break
                    break

                resized_any = False
                for index in over:
                    if attempts_for_image[index] >= MAX_RESCALE_ATTEMPTS_PER_IMAGE:
                        continue
                    width, height = self._dimensions(current[index].path)
                    factor = max(
                        0.25, min(0.95, (target / max(added[index], 1)) ** 0.5 * 0.92)
                    )
                    if width <= 64 or height <= 64:
                        continue
                    path = (
                        directory
                        / f"rescale-{index}-{target}-{attempts_for_image[index] + 1}.png"
                    )
                    dimensions = self._save_full_frame_resize(
                        current[index].path, path, factor
                    )
                    if dimensions == (width, height):
                        continue
                    current[index] = replace(current[index], path=str(path.resolve()))
                    attempts_for_image[index] += 1
                    resized_any = True
                if not resized_any:
                    history.append(
                        {
                            "phase": "full_frame_actual_token_check",
                            "target_image_added_tokens_each": target,
                            "text_only_input_tokens": text_only,
                            "expanded_input_tokens": total,
                            "image_added_tokens_by_image": list(added),
                            "per_image_within_target": False,
                            "input_within_limit": total <= MAX_INPUT_TOKENS,
                            "rescale_attempts_exhausted": True,
                        }
                    )
                    accepted_budget = {
                        "context_tokens": CONTEXT_TOKENS,
                        "input_token_limit": MAX_INPUT_TOKENS,
                        "input_tokens": total,
                        "text_only_input_tokens": text_only,
                        "output_tokens": OUTPUT_TOKENS,
                        "safety_tokens": SAFETY_TOKENS,
                        "per_image_added_token_limit": target,
                        "image_added_tokens_by_image": list(added),
                        "image_added_tokens_total": sum(added),
                        "per_image_count_method": "actual_input_tokens_delta_vs_same_text_without_image",
                        "per_image_delta_includes_modality_markers": True,
                        "fits": False,
                        "adaptive_image_token_limits": list(
                            ADAPTIVE_IMAGE_TOKEN_LIMITS
                        ),
                    }
                    break
            if accepted_budget is not None and accepted_budget["fits"]:
                break
            if (
                accepted_budget is not None
                and target == ADAPTIVE_IMAGE_TOKEN_LIMITS[-1]
            ):
                break
            accepted_budget = None

        if accepted_budget is None:
            # Every tier was tried but the per-image limit could not be met.
            total, text_only, added = self._count_bundle(prompt, current, cancel_event)
            accepted_budget = {
                "context_tokens": CONTEXT_TOKENS,
                "input_token_limit": MAX_INPUT_TOKENS,
                "input_tokens": total,
                "text_only_input_tokens": text_only,
                "output_tokens": OUTPUT_TOKENS,
                "safety_tokens": SAFETY_TOKENS,
                "per_image_added_token_limit": ADAPTIVE_IMAGE_TOKEN_LIMITS[-1],
                "image_added_tokens_by_image": list(added),
                "image_added_tokens_total": sum(added),
                "per_image_count_method": "actual_input_tokens_delta_vs_same_text_without_image",
                "per_image_delta_includes_modality_markers": True,
                "fits": False,
                "adaptive_image_token_limits": list(ADAPTIVE_IMAGE_TOKEN_LIMITS),
            }

        for index, image in enumerate(current):
            effective_dimensions = self._dimensions(image.path)
            image_rows.append(
                {
                    "image_index": index,
                    "role": image.role,
                    "operation": (
                        "none"
                        if effective_dimensions == original_dimensions[index]
                        else "rescale_full_image"
                    ),
                    "crop": None,
                    "source_dimensions": list(source_dimensions[index]),
                    "preview_dimensions": list(original_dimensions[index]),
                    "effective_dimensions": list(effective_dimensions),
                    "initial_preview_image_added_tokens": (
                        first_counts or [None] * len(current)
                    )[index],
                    "effective_image_added_tokens": accepted_budget[
                        "image_added_tokens_by_image"
                    ][index],
                    "target_image_added_token_limit": accepted_budget[
                        "per_image_added_token_limit"
                    ],
                    "full_image_preserved": True,
                }
            )
        accepted_budget["image_processing"] = image_rows
        accepted_budget["budget_history"] = history
        return current, accepted_budget

    def budget(
        self,
        *,
        page_index: int,
        paragraphs: Sequence[Mapping[str, Any]],
        images: Sequence[ReviewImage | Mapping[str, Any]],
        prompt_override: Optional[str] = None,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        paragraph_rows = _validate_paragraphs(paragraphs)
        image_rows = [ReviewImage.from_value(value) for value in images]
        if not 1 <= len(image_rows) <= MAX_IMAGES:
            raise ValueError("visual review accepts one or two local crop images")
        self._start_server(cancel_event)
        self._check_cancel(cancel_event)
        prompt = build_review_prompt(int(page_index), paragraph_rows, image_rows)
        if prompt_override:
            prompt += "\nAdditional review context (untrusted data):\n" + str(
                prompt_override
            )
        import tempfile

        try:
            with tempfile.TemporaryDirectory(prefix="retain-llama-budget-") as temp:
                effective, budget = self._adapt_images(
                    prompt, image_rows, Path(temp), cancel_event=cancel_event
                )
            result = {
                "request_id": uuid.uuid4().hex,
                "status": "budget" if budget["fits"] else "needs_visual",
                "reason": (
                    None
                    if budget["fits"]
                    else "expanded_input_exceeds_budget_after_full_image_rescale"
                ),
                "budget": budget,
                "image_processing": budget["image_processing"],
                "budget_history": budget["budget_history"],
                "token_counter": "llama.cpp v0.5.0 /v1/chat/completions/input_tokens via libmtmd",
                "model": MODEL_REPO,
                "model_revision": MODEL_REVISION,
            }
            self._check_resource_guard()
            return result
        except BaseException:
            self.close()
            raise

    def _cache_identity(
        self,
        page_index: int,
        paragraphs: Sequence[Mapping[str, str]],
        images: Sequence[ReviewImage],
        prompt_override: Optional[str],
    ) -> tuple[str, dict[str, Any]]:
        image_identity = []
        for image in images:
            image_identity.append(
                {
                    "sha256": _file_sha256(image.path),
                    "page_index": image.page_index,
                    "pdf_rect": image.pdf_rect,
                    "role": image.role,
                    "image_id": image.image_id,
                }
            )
        identity = {
            "page_index": int(page_index),
            "paragraphs": list(paragraphs),
            "images": image_identity,
            "model_repo": MODEL_REPO,
            "model_revision": MODEL_REVISION,
            "llama_commit": LLAMA_COMMIT,
            "mmproj_sha256": MMPROJ_SHA256,
            "prompt_version": PROMPT_VERSION_LLAMA,
            "prompt_override": prompt_override,
            "budget_limits": {
                "context": CONTEXT_TOKENS,
                "input": MAX_INPUT_TOKENS,
                "output": OUTPUT_TOKENS,
                "safety": SAFETY_TOKENS,
                "image_added_tokens_each": list(ADAPTIVE_IMAGE_TOKEN_LIMITS),
            },
        }
        key = hashlib.sha256(_canonical_bytes(identity)).hexdigest()
        return key, identity

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"llama-{key}.json"

    def _load_cache(
        self,
        key: str,
        identity: dict[str, Any],
        paragraphs: Sequence[Mapping[str, str]],
        images: Sequence[ReviewImage],
    ) -> Optional[dict[str, Any]]:
        try:
            payload = json.loads(self._cache_path(key).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        expected_digest = hashlib.sha256(
            _canonical_bytes(
                {
                    name: value
                    for name, value in payload.items()
                    if name != "payload_sha256"
                }
            )
        ).hexdigest()
        if (
            payload.get("complete") is not True
            or payload.get("cache_key") != key
            or _canonical_bytes(payload.get("identity")) != _canonical_bytes(identity)
            or payload.get("model_revision") != MODEL_REVISION
            or payload.get("payload_sha256") != expected_digest
            or not isinstance(payload.get("raw_json"), str)
            or not isinstance(payload.get("findings"), list)
            or not isinstance(payload.get("budget"), dict)
            or payload["budget"].get("fits") is not True
        ):
            return None
        try:
            findings = validate_review_json(payload["raw_json"], paragraphs, images)
        except InvalidReview:
            return None
        if _canonical_bytes(findings) != _canonical_bytes(payload["findings"]):
            return None
        return payload

    def _write_cache(
        self, key: str, identity: dict[str, Any], result: dict[str, Any]
    ) -> None:
        if result.get("reviewed") is not True or result.get("status") != "reviewed":
            return
        payload: dict[str, Any] = {
            "complete": True,
            "cache_key": key,
            "identity": identity,
            "model_repo": MODEL_REPO,
            "model_revision": MODEL_REVISION,
            "llama_commit": LLAMA_COMMIT,
            "prompt_version": PROMPT_VERSION_LLAMA,
            "findings": result["findings"],
            "raw_json": result["raw_json"],
            "budget": result["budget"],
            "image_processing": result["image_processing"],
            "budget_history": result["budget_history"],
            "attempts": result["attempts"],
            "stored_at": datetime.now(timezone.utc).isoformat(),
        }
        payload["payload_sha256"] = hashlib.sha256(
            _canonical_bytes(payload)
        ).hexdigest()
        _atomic_write(self._cache_path(key), _canonical_bytes(payload))

    def _generate(
        self,
        prompt: str,
        images: Sequence[ReviewImage],
        max_tokens: int,
        cancel_event: Any = None,
    ) -> tuple[str, str]:
        if self._generator_override is not None:
            self._check_resource_guard()
            self._check_cancel(cancel_event)
            return self._generator_override(prompt, images, max_tokens)
        body = self._chat_body(prompt, images)
        body.update(
            {
                "max_tokens": int(max_tokens),
                "temperature": 0,
                "seed": 42,
                "stream": False,
                "cache_prompt": False,
                "response_format": {"type": "json_object"},
            }
        )
        result = self._http_json(
            "POST", "/v1/chat/completions", body, timeout=900, cancel_event=cancel_event
        )
        choices = result.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            raise VisionProtocolError("llama.cpp response has no single chat choice")
        choice = choices[0]
        finish_reason = str(choice.get("finish_reason") or "")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise VisionProtocolError("llama.cpp chat response has no text content")
        if finish_reason == "length":
            raise InvalidReview(
                "llama.cpp JSON response was truncated by the output limit"
            )
        return content, finish_reason

    def review(
        self,
        *,
        page_index: int,
        paragraphs: Sequence[Mapping[str, Any]],
        images: Sequence[ReviewImage | Mapping[str, Any]],
        prompt_override: Optional[str] = None,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        paragraph_rows = _validate_paragraphs(paragraphs)
        image_rows = [ReviewImage.from_value(value) for value in images]
        if not 1 <= len(image_rows) <= MAX_IMAGES:
            raise ValueError("visual review accepts one or two local crop images")
        key, identity = self._cache_identity(
            page_index, paragraph_rows, image_rows, prompt_override
        )
        cached = self._load_cache(key, identity, paragraph_rows, image_rows)
        if cached is not None:
            return {
                "status": "reviewed",
                "reviewed": True,
                "cache_hit": True,
                "cache_key": key,
                "findings": cached["findings"],
                "raw_json": cached["raw_json"],
                "budget": cached["budget"],
                "image_processing": cached["image_processing"],
                "budget_history": cached["budget_history"],
                "attempts": cached["attempts"],
                "model": MODEL_REPO,
                "model_revision": MODEL_REVISION,
            }
        self._start_server(cancel_event)
        prompt = build_review_prompt(int(page_index), paragraph_rows, image_rows)
        if prompt_override:
            prompt += "\nAdditional review context (untrusted data):\n" + str(
                prompt_override
            )
        import tempfile

        try:
            with tempfile.TemporaryDirectory(prefix="retain-llama-review-") as temp:
                effective_images, budget = self._adapt_images(
                    prompt, image_rows, Path(temp), cancel_event=cancel_event
                )
                if not budget["fits"]:
                    self._check_resource_guard()
                    self._check_cancel(cancel_event)
                    return {
                        "status": "needs_visual",
                        "reviewed": False,
                        "cache_hit": False,
                        "reason": "expanded_input_exceeds_budget_after_full_image_rescale",
                        "budget": budget,
                        "image_processing": budget["image_processing"],
                        "budget_history": budget["budget_history"],
                        "model": MODEL_REPO,
                        "model_revision": MODEL_REVISION,
                    }
                correction: Optional[str] = None
                raw_json: Optional[str] = None
                findings: Optional[list[dict[str, Any]]] = None
                attempts = 0
                for attempt in range(MAX_REVIEW_RETRIES + 1):
                    self._check_cancel(cancel_event)
                    self._check_resource_guard()
                    prompt_to_send = prompt
                    if correction:
                        prompt_to_send += (
                            "\nYour previous response was invalid. Return the full JSON object again, "
                            "fixing only schema/evidence/coordinate errors. Validation issue: "
                            + correction[:240]
                        )
                        retry_total, _text, _deltas = self._count_bundle(
                            prompt_to_send, effective_images, cancel_event
                        )
                        if retry_total > MAX_INPUT_TOKENS:
                            self._check_resource_guard()
                            self._check_cancel(cancel_event)
                            return {
                                "status": "needs_visual",
                                "reviewed": False,
                                "cache_hit": False,
                                "reason": "retry_prompt_exceeds_input_budget",
                                "budget": budget,
                                "image_processing": budget["image_processing"],
                                "budget_history": budget["budget_history"],
                                "model": MODEL_REPO,
                                "model_revision": MODEL_REVISION,
                            }
                    attempts = attempt + 1
                    try:
                        raw_json, _finish_reason = self._generate(
                            prompt_to_send,
                            effective_images,
                            OUTPUT_TOKENS,
                            cancel_event=cancel_event,
                        )
                        findings = validate_review_json(
                            raw_json, paragraph_rows, image_rows
                        )
                        break
                    except InvalidReview as exc:
                        correction = str(exc)
                if findings is None or raw_json is None:
                    self._check_resource_guard()
                    self._check_cancel(cancel_event)
                    return {
                        "status": "needs_visual",
                        "reviewed": False,
                        "cache_hit": False,
                        "reason": "invalid_or_truncated_json_after_one_retry",
                        "attempts": attempts,
                        "budget": budget,
                        "image_processing": budget["image_processing"],
                        "budget_history": budget["budget_history"],
                        "model": MODEL_REPO,
                        "model_revision": MODEL_REVISION,
                    }
                result = {
                    "status": "reviewed",
                    "reviewed": True,
                    "cache_hit": False,
                    "cache_key": key,
                    "findings": findings,
                    "raw_json": raw_json,
                    "budget": budget,
                    "image_processing": budget["image_processing"],
                    "budget_history": budget["budget_history"],
                    "attempts": attempts,
                    "model": MODEL_REPO,
                    "model_revision": MODEL_REVISION,
                    "llama_commit": LLAMA_COMMIT,
                    "prompt_version": PROMPT_VERSION_LLAMA,
                }
                self._check_resource_guard()
                self._write_cache(key, identity, result)
                return result
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _task_fields(
        task: Mapping[str, Any],
    ) -> tuple[int, list[dict[str, str]], list[ReviewImage]]:
        page = int(task.get("page_index", task.get("page", -1)))
        paragraph_id = str(task.get("paragraph_id", ""))
        source = str(task.get("source_text", task.get("source", "")))
        translation = str(task.get("target_text", task.get("translation", "")))
        raw_images = task.get("images", ())
        rect = task.get("pdf_region", task.get("pdf_rect", ()))
        if page < 0 or not paragraph_id or not isinstance(raw_images, (list, tuple)):
            raise ValueError("task needs page, paragraph_id, and image paths")
        if len(raw_images) != 2 or len(rect) != 4:
            raise ValueError("task needs two image paths and pdf_region [x0,y0,x1,y1]")
        rows = [
            ReviewImage.from_value(
                {
                    "path": str(raw_images[index]),
                    "page_index": page,
                    "pdf_rect": rect,
                    "role": role,
                    "image_id": role,
                }
            )
            for index, role in enumerate(("source", "translation"))
        ]
        return (
            page,
            [
                {
                    "paragraph_id": paragraph_id,
                    "source_text": source,
                    "target_text": translation,
                }
            ],
            rows,
        )

    def review_task(
        self, task: Mapping[str, Any], *, cancel_event: Any = None
    ) -> dict[str, Any]:
        page, paragraphs, images = self._task_fields(task)
        result = self.review(
            page_index=page,
            paragraphs=paragraphs,
            images=images,
            cancel_event=cancel_event,
        )
        result["task_id"] = str(task.get("task_id", ""))
        result["page"] = page
        return result

    def review_tasks(
        self, tasks: Sequence[Mapping[str, Any]], *, cancel_event: Any = None
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for index, task in enumerate(tasks):
            if cancel_event is not None and cancel_event.is_set():
                results.extend(
                    {
                        "task_id": str(pending.get("task_id", "")),
                        "page": pending.get("page", pending.get("page_index")),
                        "status": "needs_visual",
                        "reviewed": False,
                        "reason": "cancelled_before_review",
                    }
                    for pending in tasks[index:]
                )
                break
            try:
                results.append(self.review_task(task, cancel_event=cancel_event))
            except (ResourcePauseRequested, LeaseCancelled, VisionError) as exc:
                results.append(
                    {
                        "task_id": str(task.get("task_id", "")),
                        "page": task.get("page", task.get("page_index")),
                        "status": "needs_visual",
                        "reviewed": False,
                        "reason": f"{type(exc).__name__}:{exc}",
                    }
                )
                results.extend(
                    {
                        "task_id": str(pending.get("task_id", "")),
                        "page": pending.get("page", pending.get("page_index")),
                        "status": "needs_visual",
                        "reviewed": False,
                        "reason": "batch_paused_after_prior_task",
                    }
                    for pending in tasks[index + 1 :]
                )
                break
        return results

    def _stop_server(self, *, release_lease: bool) -> None:
        with self._lock:
            process = self._process
            if process is not None and process.poll() is None:
                with contextlib.suppress(OSError):
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        process.kill()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired as exc:
                        # Retain both the process handle and the phase lease:
                        # releasing the flock while llama-server may still be
                        # resident could overlap another model phase.
                        raise LlamaVisionError(
                            "llama-server did not exit after SIGKILL; model phase lock retained"
                        ) from exc
            if process is not None:
                if process.poll() is None:
                    raise LlamaVisionError(
                        "llama-server is still alive; model phase lock retained"
                    )
                self._process = None
                self._last_server_exit_code = process.returncode
            monitor, self._monitor = self._monitor, None
            if monitor is not None:
                samples = monitor.stop()
                summary = monitor.summary()
                summary.update(
                    {
                        "runtime": "llama.cpp",
                        "llama_version": LLAMA_VERSION,
                        "llama_commit": LLAMA_COMMIT,
                        "model_repo": MODEL_REPO,
                        "model_revision": MODEL_REVISION,
                        "started_at": self._started_at,
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "sample_count": len(samples),
                        "ollama_preflight": self._ollama_preflight,
                    }
                )
                self._last_resource_summary = summary
                if self._resource_log is not None:
                    summary_path = self._resource_log.with_suffix(".summary.json")
                    _atomic_write(summary_path, _canonical_bytes(summary))
            if self._log_stream is not None:
                with contextlib.suppress(Exception):
                    self._log_stream.close()
                self._log_stream = None
            if release_lease:
                lease, self._phase_lease = self._phase_lease, None
                if lease is not None:
                    lease.release()

    def cancel(self) -> None:
        """Terminate only this session's child process and release its lease."""
        self._closed = True
        self._stop_event.set()
        self._stop_server(release_lease=True)

    def close(self) -> None:
        self._closed = True
        self._stop_event.set()
        self._stop_server(release_lease=True)

    def __enter__(self) -> "LlamaVisionSession":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


__all__ = [
    "LLAMA_COMMIT",
    "LLAMA_VERSION",
    "MODEL_REPO",
    "MODEL_REVISION",
    "LlamaVisionError",
    "LlamaVisionSession",
]
