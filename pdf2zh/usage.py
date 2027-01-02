"""Token consumption and translated character statistics.

Translators record the statistics returned by their backend (for
OpenAI-compatible APIs these are the exact ``usage`` fields) plus the size
of the source and translated text, so callers can obtain the total token
consumption and total character count after a document is translated.

Translators whose backend does not report token usage (for example the
free web translators) keep the token counters at zero while still
counting characters; no estimate is fabricated.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


class TokenCounter:
    """Thread-safe integer counter exposing ``.value``.

    Compatible with the ``AtomicInteger`` counters BabelDOC uses on its
    translators (``token_count``, ``prompt_token_count`` and
    ``completion_token_count``), so code written against BabelDOC works
    unchanged against pdf2zh translators.
    """

    def __init__(self, value: int = 0):
        self.value = int(value or 0)
        self._lock = threading.Lock()

    def inc(self, n: int = 1) -> int:
        with self._lock:
            self.value += int(n or 0)
            return self.value

    def reset(self) -> None:
        with self._lock:
            self.value = 0

    def __int__(self) -> int:
        return self.value

    def __repr__(self) -> str:
        return f"TokenCounter({self.value})"


def get_token_count(obj: Any, name: str) -> int:
    """Read a token counter (``.value`` object or plain int) from ``obj``."""
    counter = getattr(obj, name, None) if obj is not None else None
    if counter is None:
        return 0
    value = getattr(counter, "value", counter)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _get(obj: Any, *names: str) -> int:
    for name in names:
        if isinstance(obj, dict):
            if name in obj:
                return _as_int(obj.get(name))
        elif hasattr(obj, name):
            return _as_int(getattr(obj, name))
    return 0


def _cache_hit_tokens(usage: Any, response: Any = None) -> int:
    hit = _get(
        usage,
        "cache_hit_prompt_tokens",
        "prompt_cache_hit_tokens",
        "cached_tokens",
    )
    if hit:
        return hit
    details = None
    if usage is not None:
        details = (
            usage.get("prompt_tokens_details")
            if isinstance(usage, dict)
            else getattr(usage, "prompt_tokens_details", None)
        )
    if details is None and response is not None:
        details = (
            response.get("prompt_tokens_details")
            if isinstance(response, dict)
            else getattr(response, "prompt_tokens_details", None)
        )
    return _get(details, "cached_tokens") if details is not None else 0


def extract_usage_counts(response: Any) -> dict[str, int] | None:
    """Extract token usage counts from an API response, if present.

    Handles OpenAI-style ``response.usage`` objects/dicts, plain usage
    dicts, and Ollama's ``prompt_eval_count`` / ``eval_count`` fields.
    Returns ``None`` when the response carries no usage information.
    """
    if response is None:
        return None
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    source = usage if usage is not None else response

    prompt = _get(source, "prompt_tokens", "input_tokens", "prompt_eval_count")
    completion = _get(
        source, "completion_tokens", "output_tokens", "eval_count"
    )
    total = _get(source, "total_tokens")
    if not (prompt or completion or total):
        return None
    if not total:
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cache_hit_prompt_tokens": _cache_hit_tokens(source, response),
    }


@dataclass
class TranslationStats:
    """Aggregated token consumption and character counts for a translation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_prompt_tokens: int = 0
    source_chars: int = 0
    translated_chars: int = 0
    requests: int = 0
    cache_hits: int = 0
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def add_tokens(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        cache_hit_prompt_tokens: int = 0,
    ) -> None:
        prompt_tokens = _as_int(prompt_tokens)
        completion_tokens = _as_int(completion_tokens)
        cache_hit_prompt_tokens = _as_int(cache_hit_prompt_tokens)
        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens
        else:
            total_tokens = _as_int(total_tokens)
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.total_tokens += total_tokens
            self.cache_hit_prompt_tokens += cache_hit_prompt_tokens

    def add_translation(self, source: str, translated: str) -> None:
        """Record one completed (non-cached) translation request."""
        with self._lock:
            self.requests += 1
            self.source_chars += len(source or "")
            self.translated_chars += len(translated or "")

    def record_cache_hit(self, source: str = "", translated: str = "") -> None:
        """Record a cache hit: characters/output count, no request or tokens."""
        with self._lock:
            self.cache_hits += 1
            self.source_chars += len(source or "")
            self.translated_chars += len(translated or "")

    def merge(self, other: "TranslationStats") -> None:
        if other is None or other is self:
            return
        snap = other.snapshot()
        with self._lock:
            self.prompt_tokens += snap.prompt_tokens
            self.completion_tokens += snap.completion_tokens
            self.total_tokens += snap.total_tokens
            self.cache_hit_prompt_tokens += snap.cache_hit_prompt_tokens
            self.source_chars += snap.source_chars
            self.translated_chars += snap.translated_chars
            self.requests += snap.requests
            self.cache_hits += snap.cache_hits

    def snapshot(self) -> "TranslationStats":
        with self._lock:
            return TranslationStats(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                total_tokens=self.total_tokens,
                cache_hit_prompt_tokens=self.cache_hit_prompt_tokens,
                source_chars=self.source_chars,
                translated_chars=self.translated_chars,
                requests=self.requests,
                cache_hits=self.cache_hits,
            )

    def reset(self) -> None:
        with self._lock:
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.total_tokens = 0
            self.cache_hit_prompt_tokens = 0
            self.source_chars = 0
            self.translated_chars = 0
            self.requests = 0
            self.cache_hits = 0

    def to_dict(self) -> dict[str, int]:
        with self._lock:
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "cache_hit_prompt_tokens": self.cache_hit_prompt_tokens,
                "source_chars": self.source_chars,
                "translated_chars": self.translated_chars,
                "requests": self.requests,
                "cache_hits": self.cache_hits,
            }

    def summary(self) -> str:
        d = self.to_dict()
        return (
            f"prompt_tokens={d['prompt_tokens']}, "
            f"completion_tokens={d['completion_tokens']}, "
            f"total_tokens={d['total_tokens']}, "
            f"source_chars={d['source_chars']}, "
            f"translated_chars={d['translated_chars']}, "
            f"requests={d['requests']}, cache_hits={d['cache_hits']}"
        )

    def __bool__(self) -> bool:
        return any(self.to_dict().values())
