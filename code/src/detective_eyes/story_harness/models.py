"""Model-aware request path for the story-harness lane.

Two deployable model CONFIGURATIONS are compared (not isolated model
weights):

- ``gemini-3.5-flash`` — a MODEL-APPROPRIATE REBASELINED configuration
  (not the byte-identical legacy request): declared sampling policy kept
  (temperature/top_p), 4x output-token headroom, and
  ``reasoning_effort="medium"`` — equal reasoning effort across both
  narrator models. No callable Gemini 3 model in this lane ever receives
  ``reasoning_effort="none"``.
- ``gemini-3.6-flash`` — the PROPOSED candidate (pending the paired
  smoke review): temperature, top_p, top_k, and seed are OMITTED
  entirely; ``reasoning_effort="medium"``; output-token limits retained;
  no prefilled model turns (this lane never sends assistant turns).
- ``gemini-3.5-flash-lite`` — visual scout only:
  ``reasoning_effort="minimal"``, no sampler fields.

The legacy OpenAICompatProvider is left untouched; the concrete
incompatibility (it always sends ``temperature``) requires this scoped
adapter. Payload construction is a pure function so tests can inspect
the exact outgoing fields without any network.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from ..providers.base import (
    GenerationRequest,
    GenerationResult,
    ProviderError,
    RateLimiter,
    RetryableProviderError,
    with_retries,
)
from ..providers.openai_compat import _encode_image

GEMINI_35 = "gemini-3.5-flash"
GEMINI_36 = "gemini-3.6-flash"
GEMINI_35_LITE = "gemini-3.5-flash-lite"
GEMINI_31_LITE = "gemini-3.1-flash-lite"   # frozen scout records only
SUPPORTED_MODELS = (GEMINI_35, GEMINI_36)
SCOUT_MODELS = (GEMINI_35_LITE,)           # callable scout candidates
#: Candidate status (docs/design/story_harness_2x2_v1.md §model policy).
MODEL_STATUS = {
    GEMINI_35: "rebaselined comparator configuration (model-appropriate; "
               "not the byte-identical legacy request)",
    GEMINI_36: "proposed candidate — pending paired smoke review",
    GEMINI_35_LITE: "proposed visual-scout candidate — pending one-clip "
                    "audit vs frozen 3.1 records",
    GEMINI_31_LITE: "frozen scout records only (never re-called here)",
}
DEFAULT_MODEL = GEMINI_36
#: Output-token headroom shared by both configurations (thinking tokens
#: count toward output on 3.6; identical headroom keeps cells comparable).
TOKEN_HEADROOM = 4
#: MEASURED correction (paired-smoke attempt 2026-07-23): on the hosted
#: wire, ``max_tokens`` bounds reasoning + visible output TOGETHER for
#: both narrator models at reasoning_effort="medium". The first smoke
#: attempt failed on every session because thinking consumed nearly the
#: whole 4x budget and visible replies were cut mid-JSON at 30-78
#: tokens. Both narrator profiles therefore add this identical explicit
#: reasoning allowance on top of the 4x visible headroom (identical
#: across cells = still comparable). The scout keeps the plain 4x
#: budget: at reasoning_effort="minimal" it produced 192/192 complete
#: replies with zero truncations.
REASONING_ALLOWANCE = 3000
#: Narrator reasoning levels are an EXPLICIT experimental parameter and
#: part of every identity boundary (manifest identity, session id,
#: environment/final records, cost records, bible cache keys). The
#: production decision 2026-07-23 fixes "minimal" for gemini-3.6-flash;
#: the medium artifacts are preserved as exploratory debugging evidence
#: only. "none" remains unsupported and is never sent.
NARRATOR_REASONING_LEVELS = ("minimal", "medium")
#: Verified pricing (ai.google.dev/gemini-api/docs/pricing, 2026-07-23),
#: USD per 1M (input, output); output includes thinking tokens.
PRICE_PER_M: dict[str, tuple[float, float]] = {
    GEMINI_35: (1.50, 9.00),
    GEMINI_36: (1.50, 7.50),
    GEMINI_35_LITE: (0.30, 2.50),
}


def request_payload(
    model_id: str, request: GenerationRequest,
    response_format: dict[str, Any] | None = None,
    reasoning: str = "medium",
) -> dict[str, Any]:
    """The exact non-message payload fields for one call. ``reasoning``
    applies to the NARRATOR models only (the scout is always minimal)
    and must be one of NARRATOR_REASONING_LEVELS — it is an identity-
    bearing experimental parameter, never an ambient default."""
    if model_id not in SUPPORTED_MODELS + SCOUT_MODELS:
        raise ProviderError(f"unsupported model for this lane: {model_id}")
    if reasoning not in NARRATOR_REASONING_LEVELS:
        raise ProviderError(
            f"unsupported narrator reasoning level: {reasoning!r} "
            f"(allowed: {NARRATOR_REASONING_LEVELS}; 'none' is never "
            "sent)")
    max_tokens = request.max_tokens * TOKEN_HEADROOM
    if model_id in SUPPORTED_MODELS:
        # the wire budget must cover thinking + visible output; the
        # allowance is a CEILING, not forced consumption, so it stays
        # identical across reasoning levels (comparable cells)
        max_tokens += REASONING_ALLOWANCE
    payload: dict[str, Any] = {
        "model": model_id,
        "max_tokens": max_tokens,
    }
    if model_id == GEMINI_35:
        payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        payload["reasoning_effort"] = reasoning
        # seed intentionally omitted (hosted APIs ignore it; replicates
        # are repeated generations)
    elif model_id == GEMINI_36:
        # no temperature / top_p / top_k / seed
        payload["reasoning_effort"] = reasoning
    else:  # GEMINI_35_LITE scout: no sampler fields; minimal reasoning
        payload["reasoning_effort"] = "minimal"
    if response_format is not None:
        payload["response_format"] = response_format
    if request.stop:
        payload["stop"] = list(request.stop)
    return payload


class ModelAwareGeminiProvider:
    """Scoped chat-completions adapter honoring the per-model policy."""

    def __init__(self, model_id: str, base_url: str, api_key_env: str,
                 timeout_s: float = 180.0, max_retries: int = 3,
                 min_interval_s: float = 0.0,
                 response_format: dict[str, Any] | None = None,
                 reasoning: str = "medium") -> None:
        if os.environ.get("ALLOW_PAID_API") != "1":
            raise ProviderError("paid API use requires ALLOW_PAID_API=1")
        if reasoning not in NARRATOR_REASONING_LEVELS:
            raise ProviderError(
                f"unsupported reasoning level: {reasoning!r}")
        self.name = f"gemini_model_aware:{model_id}"
        self.model_id = model_id
        self.reasoning = reasoning
        self.base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._rate = RateLimiter(min_interval_s)
        self._response_format = response_format

    def _api_key(self) -> str:
        key = os.environ.get(self._api_key_env, "")
        if not key:
            raise ProviderError(
                f"missing API key env var {self._api_key_env}")
        return key

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return with_retries(lambda: self._generate_once(request),
                            self._max_retries)

    def _generate_once(self, request: GenerationRequest) -> GenerationResult:
        self._rate.wait()
        content: list[dict[str, Any]] = [
            {"type": "text", "text": request.user_text}]
        content.extend(_encode_image(p) for p in request.image_paths)
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": content})
        payload = {**request_payload(self.model_id, request,
                                     self._response_format,
                                     reasoning=self.reasoning),
                   "messages": messages}
        started = time.monotonic()
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions", json=payload,
                headers={"Authorization": f"Bearer {self._api_key()}"},
                timeout=self._timeout_s)
        except httpx.TransportError as exc:
            raise RetryableProviderError(f"transport error: {exc}") from exc
        latency_ms = (time.monotonic() - started) * 1000.0
        if response.status_code in (429, 500, 502, 503, 504):
            raise RetryableProviderError(
                f"HTTP {response.status_code}: {response.text[:200]}")
        if response.status_code != 200:
            raise ProviderError(
                f"HTTP {response.status_code}: {response.text[:500]}")
        body = response.json()
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"malformed response: {body}") from exc
        if not isinstance(text, str):
            finish = body["choices"][0].get("finish_reason")
            raise ProviderError(
                f"response has no text content (finish_reason={finish!r})")
        usage = body.get("usage") or {}
        # BILLED output includes thinking; the endpoint reports visible
        # tokens in completion_tokens and thinking separately under
        # completion_tokens_details.reasoning_tokens. Fold them so every
        # recorded number (and the runner's cost ceiling) is
        # billing-accurate.
        completion = usage.get("completion_tokens")
        details = usage.get("completion_tokens_details") or {}
        thinking = int(details.get("reasoning_tokens") or 0)
        if completion is not None:
            completion = int(completion) + thinking
        return GenerationResult(
            text=text,
            provider=self.name,
            reported_model_id=str(body.get("model", self.model_id)),
            request_id=body.get("id"),
            latency_ms=latency_ms,
            retries=0,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=completion,
            reasoning_tokens=thinking,
            raw_request_redacted={
                **{k: v for k, v in payload.items() if k != "messages"},
                "messages": "[redacted: system+user+images]"},
            raw_response_redacted={k: v for k, v in body.items()
                                   if k != "choices"}
            | {"text": text,
               "finish_reason": body["choices"][0].get("finish_reason")},
        )


class ModelMismatchError(ProviderError):
    """The endpoint answered with an unexplained different model."""


def verify_reported_model(requested: str, reported: str,
                          provider_name: str) -> None:
    """Fail loudly on an unexplained requested/reported mismatch.

    The deterministic fake provider is the one EXPLAINED exception (it
    reports its own fake id by design)."""
    if provider_name == "fake":
        return
    if requested not in reported:
        raise ModelMismatchError(
            f"requested model {requested!r} but endpoint reported "
            f"{reported!r}")
