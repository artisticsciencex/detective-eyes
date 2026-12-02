"""Deterministic fake provider for tests and dry runs.

Output depends only on the request content, so end-to-end runs are reproducible
without calling a model. It can also inject transient failures to exercise the
retry path. Study-specific fakes subclass it and fall back to its generic text.
"""

from __future__ import annotations

import hashlib
import json
import re

from .base import GenerationRequest, GenerationResult, RetryableProviderError

_WORDS = (
    "kettle", "window", "dust", "chair", "clock", "shadow", "cup", "door",
    "lamp", "curtain", "breath", "afternoon", "silence", "thread", "salt",
)


class FakeProvider:
    """Deterministic canned generator implementing the Provider protocol."""

    name = "fake"

    def __init__(self, model_id: str = "fake-vlm-1", fail_first_n: int = 0) -> None:
        self.model_id = model_id
        self._remaining_failures = fail_first_n
        self.calls = 0

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.calls += 1
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise RetryableProviderError("injected transient failure")

        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "system": request.system,
                    "user": request.user_text,
                    "images": [p.name for p in request.image_paths],
                    "seed": request.seed,
                    "temperature": request.temperature,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        picks = [
            _WORDS[int(fingerprint[i : i + 2], 16) % len(_WORDS)] for i in range(0, 10, 2)
        ]
        text = self._respond(request.user_text, picks)
        return GenerationResult(
            text=text,
            provider=self.name,
            reported_model_id=self.model_id,
            request_id=f"fake-{fingerprint[:12]}",
            latency_ms=1.0,
            retries=0,
            prompt_tokens=len(request.user_text.split()),
            completion_tokens=len(text.split()),
            raw_request_redacted={
                "system": request.system,
                "user_text": request.user_text,
                "images": [str(p) for p in request.image_paths],
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "seed": request.seed,
            },
            raw_response_redacted={"text": text, "fingerprint": fingerprint},
        )

    def _respond(self, user_text: str, picks: list[str]) -> str:
        # Rolling summary or plain sentence tick.
        if "Update the running summary" in user_text:
            return (
                f"A quiet room where the {picks[0]} and the {picks[1]} "
                f"hold the residue of unspoken departures."
            )
        return (
            f"The {picks[0]} beside the {picks[1]} held the light like a {picks[2]}, "
            f"and the {picks[3]} answered the {picks[4]} without a sound."
        )
