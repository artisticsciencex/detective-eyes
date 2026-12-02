"""OpenAI-compatible chat-completions adapter (vLLM local server or OpenAI).

Phase 0: implemented but never exercised against a network in tests. Real
hosted-API use additionally requires ``ALLOW_PAID_API=1`` (enforced here for
the ``openai`` provider name, not for the local vLLM server).
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

import httpx

from .base import (
    GenerationRequest,
    GenerationResult,
    ProviderError,
    RateLimiter,
    RetryableProviderError,
    with_retries,
)

_MIME_BY_SUFFIX = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def _encode_image(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    mime = _MIME_BY_SUFFIX.get(suffix)
    if mime is None:
        raise ProviderError(f"unsupported image type: {path}")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


class OpenAICompatProvider:
    """Adapter for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key_env: str,
        name: str = "vllm_openai_compatible",
        min_interval_s: float = 0.0,
        max_retries: int = 3,
        timeout_s: float = 180.0,
        chat_template_kwargs: dict[str, Any] | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._rate = RateLimiter(min_interval_s)
        self._max_retries = max_retries
        self._timeout_s = timeout_s
        #: vLLM extension (e.g. {"enable_thinking": false} for Qwen3.5).
        self._chat_template_kwargs = chat_template_kwargs
        #: Extra fields merged into every payload (e.g. reasoning_effort).
        self._extra_payload = extra_payload
        if name == "openai" and os.environ.get("ALLOW_PAID_API") != "1":
            raise ProviderError("paid API use requires ALLOW_PAID_API=1")

    def _api_key(self) -> str:
        key = os.environ.get(self._api_key_env, "")
        if not key:
            raise ProviderError(f"missing API key env var {self._api_key_env}")
        return key

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return with_retries(lambda: self._generate_once(request), self._max_retries)

    def _generate_once(self, request: GenerationRequest) -> GenerationResult:
        self._rate.wait()
        content: list[dict[str, Any]] = [{"type": "text", "text": request.user_text}]
        content.extend(_encode_image(p) for p in request.image_paths)
        messages: list[dict[str, Any]] = []
        if request.system:
            # Legacy-faithful sessions send no system message at all.
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": content})
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop:
            payload["stop"] = list(request.stop)
        if self._chat_template_kwargs:
            payload["chat_template_kwargs"] = self._chat_template_kwargs
        if self._extra_payload:
            payload.update(self._extra_payload)

        started = time.monotonic()
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key()}"},
                timeout=self._timeout_s,
            )
        except httpx.TransportError as exc:
            raise RetryableProviderError(f"transport error: {exc}") from exc
        latency_ms = (time.monotonic() - started) * 1000.0

        if response.status_code in (429, 500, 502, 503, 504):
            raise RetryableProviderError(f"HTTP {response.status_code}: {response.text[:200]}")
        if response.status_code != 200:
            raise ProviderError(f"HTTP {response.status_code}: {response.text[:500]}")

        body = response.json()
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"malformed response: {body}") from exc
        if not isinstance(text, str):
            # null content (refusal / content filter / tool-call-only reply)
            finish = body["choices"][0].get("finish_reason")
            raise ProviderError(f"response has no text content (finish_reason={finish!r})")
        usage = body.get("usage") or {}

        redacted_request = {**payload, "messages": "[redacted: system+user+images]"}
        return GenerationResult(
            text=text,
            provider=self.name,
            reported_model_id=str(body.get("model", self.model_id)),
            request_id=body.get("id"),
            latency_ms=latency_ms,
            retries=0,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            raw_request_redacted=redacted_request,
            raw_response_redacted={k: v for k, v in body.items() if k != "choices"}
            | {"text": text, "finish_reason": body["choices"][0].get("finish_reason")},
        )
