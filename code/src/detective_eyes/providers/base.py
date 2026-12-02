"""Shared provider interface: image-plus-text chat completion.

All adapters (vLLM OpenAI-compatible, OpenAI, Anthropic, Gemini, fake) accept
a :class:`GenerationRequest` and return a :class:`GenerationResult`. Secrets
come only from environment variables and are never stored on the objects.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class GenerationRequest:
    """One image-plus-text generation call."""

    system: str
    user_text: str
    image_paths: tuple[Path, ...] = ()
    temperature: float = 0.8
    top_p: float | None = 0.95
    max_tokens: int = 384
    seed: int | None = None
    stop: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str
    reported_model_id: str
    request_id: str | None
    latency_ms: float
    retries: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    #: Reasoning ("thinking") tokens when the endpoint reports them
    #: separately; None for providers/models without the concept.
    reasoning_tokens: int | None = None
    raw_response_redacted: dict[str, object] = field(default_factory=dict)
    raw_request_redacted: dict[str, object] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Terminal provider failure (after retries)."""


class RetryableProviderError(RuntimeError):
    """Transient failure; the retry loop may try again."""


class Provider(Protocol):
    name: str

    def generate(self, request: GenerationRequest) -> GenerationResult: ...


class RateLimiter:
    """Minimal monotonic-clock spacing between calls (per provider instance)."""

    def __init__(self, min_interval_s: float = 0.0) -> None:
        self.min_interval_s = min_interval_s
        self._last_call: float | None = None

    def wait(self) -> None:
        if self.min_interval_s <= 0:
            return
        now = time.monotonic()
        if self._last_call is not None:
            remaining = self.min_interval_s - (now - self._last_call)
            if remaining > 0:
                time.sleep(remaining)
        self._last_call = time.monotonic()


def with_retries(
    fn: Callable[[], GenerationResult],
    max_retries: int = 3,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> GenerationResult:
    """Run ``fn`` retrying RetryableProviderError with exponential backoff."""
    attempt = 0
    while True:
        try:
            result = fn()
            if attempt:
                return GenerationResult(
                    **{**result.__dict__, "retries": attempt},
                )
            return result
        except RetryableProviderError as exc:
            attempt += 1
            if attempt > max_retries:
                raise ProviderError(f"failed after {max_retries} retries: {exc}") from exc
            delay = backoff_s * (2 ** (attempt - 1))
            log.warning(
                "provider retry",
                extra={"attempt": attempt, "delay_s": delay, "error": str(exc)},
            )
            sleep(delay)
