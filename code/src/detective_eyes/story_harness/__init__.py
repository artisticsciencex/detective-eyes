"""Isolated story-harness 2x2 refinement lane.

Design + provenance: docs/design/story_harness_2x2_v1.md. This package
never imports from, or writes into, the frozen Study-1 experiment.
"""

from .harness import PARAMS, STATUS_SUCCEEDED, BeatFailure, StoryHarness
from .manifest import build_matrix, validate_matrix, write_manifest
from .models import (
    DEFAULT_MODEL,
    GEMINI_35,
    GEMINI_36,
    SUPPORTED_MODELS,
    ModelAwareGeminiProvider,
    ModelMismatchError,
    request_payload,
    verify_reported_model,
)
from .state import (
    BeatCard,
    DramaticState,
    EditorVerdict,
    LedgerEntry,
    ProseCandidate,
    StateSnapshot,
    StoryBible,
    StoryCanon,
    VisualLedger,
    canonize,
    state_hash,
)
from .timeline import (
    CLIPS,
    CONFIGS,
    OBS_WINDOW_S,
    REPLICATES,
    FutureFrameError,
    beat_schedule,
    build_ledger,
    config_parts,
    ledger_view,
)

__all__ = [
    "CLIPS",
    "CONFIGS",
    "DEFAULT_MODEL",
    "GEMINI_35",
    "GEMINI_36",
    "OBS_WINDOW_S",
    "PARAMS",
    "REPLICATES",
    "STATUS_SUCCEEDED",
    "SUPPORTED_MODELS",
    "BeatCard",
    "BeatFailure",
    "DramaticState",
    "EditorVerdict",
    "FutureFrameError",
    "LedgerEntry",
    "ModelAwareGeminiProvider",
    "ModelMismatchError",
    "ProseCandidate",
    "StateSnapshot",
    "StoryBible",
    "StoryCanon",
    "StoryHarness",
    "VisualLedger",
    "beat_schedule",
    "build_ledger",
    "build_matrix",
    "canonize",
    "config_parts",
    "ledger_view",
    "request_payload",
    "state_hash",
    "validate_matrix",
    "verify_reported_model",
    "write_manifest",
]
