"""Model providers used by the studies (OpenAI-compatible client and a deterministic fake)."""

from __future__ import annotations

from .base import GenerationRequest, GenerationResult, Provider, ProviderError
from .fake import FakeProvider
from .openai_compat import OpenAICompatProvider

__all__ = [
    "FakeProvider",
    "GenerationRequest",
    "GenerationResult",
    "OpenAICompatProvider",
    "Provider",
    "ProviderError",
]
