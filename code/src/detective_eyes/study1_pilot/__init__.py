"""Isolated study1-g2mf-pilot-v1 lane (exploratory six-person pilot).

Design record: docs/design/study1_small_pilot_g2mf_v1.md. Nothing in
this package modifies canonical Study 1 or the locked G2 method; the
locked modules are imported READ-ONLY for verified reuse (menu
rendering, display guards, cost infrastructure, demographics
validation).
"""

from .generate import (
    CONDITIONS,
    PILOT_LANE,
    PINNED_G2,
    PINNED_VIDEO_SHA256,
    MonoFakeProvider,
    MonoPilotRunner,
    load_pilot_prompts,
    render_update_prompt,
    verify_pinned_g2,
)
from .study import (
    ORDERS,
    PILOT_CONSENT_SHA256,
    PILOT_CONSENT_VERSION,
    PILOT_PROTOCOL_VERSION,
    RATED_ITEMS_PILOT,
    VERSION_LABELS,
    PilotAssignments,
    build_identity_record,
    build_session_secret,
    grade_pilot_answers,
    load_pilot_bundle,
    pilot_participant_payload,
    pilot_payload_leaks,
    validate_pilot_answers,
    validate_pilot_consent,
    validate_pilot_preference,
)

__all__ = [
    "CONDITIONS",
    "ORDERS",
    "PILOT_CONSENT_SHA256",
    "PILOT_CONSENT_VERSION",
    "PILOT_LANE",
    "PILOT_PROTOCOL_VERSION",
    "PINNED_G2",
    "PINNED_VIDEO_SHA256",
    "RATED_ITEMS_PILOT",
    "VERSION_LABELS",
    "MonoFakeProvider",
    "MonoPilotRunner",
    "PilotAssignments",
    "build_identity_record",
    "build_session_secret",
    "grade_pilot_answers",
    "load_pilot_bundle",
    "load_pilot_prompts",
    "pilot_participant_payload",
    "pilot_payload_leaks",
    "render_update_prompt",
    "validate_pilot_answers",
    "validate_pilot_consent",
    "validate_pilot_preference",
    "verify_pinned_g2",
]
