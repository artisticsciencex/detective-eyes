"""Isolated study1-full-n48-v1 lane (confirmatory N=48 study).

Design record: docs/design/study1_full_n48_v1.md. Nothing here
modifies the completed pilot, its records or analysis, the locked
G2/MONO/FACTUAL definitions, or canonical Study 1.
"""

from .manifest import (
    CONDITIONS,
    N_CLIPS,
    N_REPLICATES,
    N_SLOTS,
    ORDERS,
    REPLICATE_SEEDS,
    Slot,
    build_manifest,
    validate_manifest,
)
from .study import (
    FULL_CONSENT_SHA256,
    FULL_CONSENT_VERSION,
    FULL_LANE,
    FULL_PROTOCOL_VERSION,
    RATED_ITEMS_FULL,
    VERSION_LABELS,
    FullAssignments,
    build_session_secret,
    full_participant_payload,
    grade_full_answers,
    load_full_bundle,
    signed_compare_score,
    validate_full_answers,
    validate_full_consent,
    validate_full_preference,
)

__all__ = [
    "CONDITIONS",
    "FULL_CONSENT_SHA256",
    "FULL_CONSENT_VERSION",
    "FULL_LANE",
    "FULL_PROTOCOL_VERSION",
    "N_CLIPS",
    "N_REPLICATES",
    "N_SLOTS",
    "ORDERS",
    "RATED_ITEMS_FULL",
    "REPLICATE_SEEDS",
    "VERSION_LABELS",
    "FullAssignments",
    "Slot",
    "build_manifest",
    "build_session_secret",
    "full_participant_payload",
    "grade_full_answers",
    "load_full_bundle",
    "signed_compare_score",
    "validate_full_answers",
    "validate_full_consent",
    "validate_full_preference",
    "validate_manifest",
]
