"""Part II isolated lane: in-situ live exploration prototype.

A live, incremental adaptation of the LOCKED Policy G2 narrator
(``detective_eyes.policy_g2``) plus deterministic fake providers for the
offline prototype. Nothing here mutates the canonical G2 lane, the
Study 1 lane, or the legacy Policy F live app.
"""

from .fakes import Part2FakeScanProvider
from .field import (
    FieldIdentityStore,
    completion_checks,
    validate_prolific_identity,
)
from .session import (
    PACE_LABELS,
    PART2_CONSENT_VERSION,
    TEMPO_SETTINGS_MS,
    LiveG2Session,
)

__all__ = [
    "PACE_LABELS",
    "PART2_CONSENT_VERSION",
    "TEMPO_SETTINGS_MS",
    "FieldIdentityStore",
    "LiveG2Session",
    "Part2FakeScanProvider",
    "completion_checks",
    "validate_prolific_identity",
]
