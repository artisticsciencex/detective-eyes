"""Pilot participant delivery: six-order assignment, blinding,
consent, validation, deblinded grading.

Participants see only "Version 1"/"Version 2"/"Version 3" and a
generic scene video. The true G2/M/F mapping lives in server-side
session records; blinded answer files carry Version labels only,
with a SEPARATE server-side deblinded analysis record. Canonical
demographics validation is imported READ-ONLY from
detective_eyes.study1 so the pilot preserves the exact enumerations
and the conditional self-described-gender rule.
"""

from __future__ import annotations

import json
import os
import random
import threading
from pathlib import Path
from typing import Any

from ..study1 import (
    is_preview_pid,
    validate_demographics,
)
from .generate import CONDITIONS, PILOT_LANE

#: The six presentation orders, EXACTLY as specified (1-6). One
#: completed real participant per order; six completed participants
#: total.
ORDERS: tuple[tuple[str, str, str], ...] = (
    ("G2", "MONO", "FACTUAL"),
    ("G2", "FACTUAL", "MONO"),
    ("MONO", "G2", "FACTUAL"),
    ("MONO", "FACTUAL", "G2"),
    ("FACTUAL", "G2", "MONO"),
    ("FACTUAL", "MONO", "G2"),
)
N_PARTICIPANTS = len(ORDERS)
VERSION_LABELS = ("Version 1", "Version 2", "Version 3")
PILOT_PROTOCOL_VERSION = "study1-g2mf-pilot-protocol-v1-2026-07-25"
#: The deployed pilot page's consent version and measured text hash
#: (normalized innerText, client-hashed; measured via the local
#: browser walkthrough). The server refuses any start whose values
#: differ. The canonical Study-1 consent is untouched.
PILOT_CONSENT_VERSION = "study1-pilot-g2mf-consent-v1-2026-07-25"
PILOT_CONSENT_SHA256 = (
    "ebc93143ab6e0cbc7c458beb7236f1bfa2972a6bb5ed29f890eb6525d7d16846")
#: The nine per-version items (1-7; "Strongly disagree" ..
#: "Strongly agree"), in page order. The final two are DIAGNOSTIC
#: additions (correction pass): natural_scene_connection is a
#: perceived-connection diagnostic; beyond_visible_content is a
#: MANIPULATION CHECK ONLY — it must never enter a quality
#: composite or any "winner" score.
RATED_ITEMS_PILOT = (
    "enjoyment",
    "anticipation",
    "followable_story",
    "carryforward",
    "scene_influence",
    "minor_significance",
    "repetitiveness",
    "natural_scene_connection",
    "beyond_visible_content",
)
#: Maximum length of the OPTIONAL qualitative diagnostic.
DISCONNECT_COMMENT_MAX = 2000
#: Substrings that must never appear in a participant payload
#: (narration prose exempt — checked over keys/labels/paths only).
FORBIDDEN_IN_PILOT_PAYLOAD = (
    "G2", "g2", "MONO", "mono", "FACTUAL", "factual", "policy",
    "personal_42", "4216", "gemini", "flash", "contract", "prompt",
    "runs/", "attempt", "sha256", "condition", "storyteller",
    "pilot_full", "secret",
)


def load_pilot_bundle(path: Path) -> dict[str, Any]:
    """Load and structurally validate the pilot bundle."""
    bundle: dict[str, Any] = json.loads(
        path.read_text(encoding="utf-8"))
    if bundle.get("lane") != PILOT_LANE:
        raise ValueError(f"not a {PILOT_LANE} bundle: {path}")
    updates = bundle["updates_by_condition"]
    for cond in CONDITIONS:
        rows = updates.get(cond)
        if not rows or len(rows) != bundle["n_updates"]:
            raise ValueError(
                f"condition {cond}: expected {bundle['n_updates']} "
                f"updates, found {len(rows or [])}")
    check = bundle["attention"]
    if not (isinstance(check.get("options"), list)
            and len(check["options"]) >= 3
            and isinstance(check.get("correct"), int)):
        raise ValueError("bundle attention check malformed")
    return bundle


class PilotAssignments:
    """File-backed six-order assignment (survives restarts).

    Sticky per validated Prolific PID. Preview/PID-less traffic gets
    order 1 flagged preview and never consumes an order. A PID whose
    session completed is politely refused; an incomplete PID resumes
    its original order. After six completed real participants, new
    real starts receive "pilot full"."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {
            "by_pid": {}, "assigned": {}, "completed": {},
            "sessions": {},
        }
        if path.exists():
            self._data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("by_pid", "assigned", "completed", "sessions"):
                self._data.setdefault(key, {})

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def completed_total(self) -> int:
        done = self._data["completed"]
        return sum(int(v) for v in done.values())

    def assign(self, pid: str,
               session_id: str) -> tuple[int, bool, str | None]:
        """Return (order_index 0-5, preview, refusal). refusal is
        None, "pilot_full", or "already_participated"."""
        with self._lock:
            if is_preview_pid(pid):
                self._data["sessions"][session_id] = "0!preview"
                self._write()
                return 0, True, None
            by_pid = self._data["by_pid"]
            if pid in by_pid:
                entry = by_pid[pid]
                if entry.get("completed"):
                    return 0, False, "already_participated"
                idx = int(entry["order"])
                self._data["sessions"][session_id] = str(idx)
                self._write()
                return idx, False, None
            if self.completed_total() >= N_PARTICIPANTS:
                return 0, False, "pilot_full"
            assigned = self._data["assigned"]
            done = self._data["completed"]
            idx = min(range(len(ORDERS)), key=lambda i: (
                done.get(str(i), 0), assigned.get(str(i), 0), i))
            assigned[str(idx)] = assigned.get(str(idx), 0) + 1
            by_pid[pid] = {"order": idx, "completed": False}
            self._data["sessions"][session_id] = str(idx)
            self._write()
            return idx, False, None

    def is_completed(self, pid: str) -> bool:
        """Has any session of this PID already completed?"""
        with self._lock:
            entry = self._data["by_pid"].get(pid)
            return bool(entry and entry.get("completed"))

    def complete(self, session_id: str, pid: str) -> None:
        """Count the first valid submission of a real participant —
        IDEMPOTENT per PID and per session: a resumed second session
        of the same PID, or a replayed call, never double-counts an
        order (adversarial-review fix)."""
        with self._lock:
            cell = self._data["sessions"].get(session_id, "")
            if not cell or cell.endswith("!preview"):
                return
            counted = self._data.setdefault("counted_sessions", [])
            if session_id in counted:
                return
            entry = self._data["by_pid"].get(pid)
            if entry is not None and entry.get("completed"):
                return
            done = self._data["completed"]
            done[cell] = done.get(cell, 0) + 1
            counted.append(session_id)
            if entry is not None:
                entry["completed"] = True
            self._write()


def build_session_secret(
    bundle: dict[str, Any], order_index: int, session_id: str,
    shuffle_seed: str,
) -> dict[str, Any]:
    """Server-side secret: the deblinded mapping and attention key."""
    order = ORDERS[order_index]
    check = bundle["attention"]
    option_ids = list(range(len(check["options"])))
    random.Random(shuffle_seed or session_id).shuffle(option_ids)
    return {
        "lane": PILOT_LANE,
        "order_index": order_index,
        "order": list(order),
        "version_conditions": {
            VERSION_LABELS[i]: cond for i, cond in enumerate(order)},
        "attention_option_ids": option_ids,
        "attention_correct_index": option_ids.index(check["correct"]),
        "attention_n_options": len(option_ids),
    }


def pilot_participant_payload(
    bundle: dict[str, Any], secret: dict[str, Any],
) -> dict[str, Any]:
    """The blinded public payload: version-labelled update lists in
    presentation order, the generic media path, timing — nothing
    else. The attention check is NOT included (own endpoint, gated
    on the preference lock)."""
    updates = bundle["updates_by_condition"]
    versions = [
        {"label": VERSION_LABELS[i],
         "sentences": [
             {"display_from_s": int(u["display_from_s"]),
              "text": str(u["text"])}
             for u in updates[cond]]}
        for i, cond in enumerate(secret["order"])
    ]
    public = {
        "video": f"/study1-pilot/media/{bundle['video']}",
        "tick_seconds": int(bundle["tick_seconds"]),
        "n_sentences": int(bundle["n_updates"]),
        "video_seconds": int(bundle["video_seconds"]),
        "versions": versions,
    }
    leak = pilot_payload_leaks(public)
    if leak:
        raise ValueError(
            f"pilot blinding self-check failed: {leak!r} in payload")
    return public


def pilot_payload_leaks(public: dict[str, Any]) -> str | None:
    """First forbidden substring in the payload's non-prose parts.
    Update prose is arbitrary narration and exempt; every key,
    label, and path must be clean."""
    scrubbed: dict[str, Any] = {
        k: v for k, v in public.items() if k != "versions"}
    scrubbed["version_labels"] = [
        v["label"] for v in public.get("versions", [])]
    text = json.dumps(scrubbed, ensure_ascii=False)
    return next(
        (s for s in FORBIDDEN_IN_PILOT_PAYLOAD if s in text), None)


def attention_payload(bundle: dict[str, Any],
                      secret: dict[str, Any]) -> dict[str, Any]:
    """The attention check with the server-side shuffle applied."""
    check = bundle["attention"]
    return {
        "question": str(check["question"]),
        "options": [str(check["options"][i])
                    for i in secret["attention_option_ids"]],
    }


def validate_pilot_consent(payload: dict[str, Any]) -> str | None:
    """Active consent must arrive WITH the start request; version
    and normalized-text hash must match the deployed pilot consent
    exactly. No session, assignment, identity record, or response
    directory may exist before this passes."""
    consent = payload.get("consent")
    if not (isinstance(consent, dict)
            and consent.get("agreed") is True):
        return "active consent required before the session can start"
    if str(consent.get("version") or "") != PILOT_CONSENT_VERSION:
        return "consent version mismatch"
    if str(consent.get("sha256") or "") != PILOT_CONSENT_SHA256:
        return "consent text hash mismatch"
    return None


def validate_pilot_preference(payload: dict[str, Any]) -> str | None:
    """Best/worst + mandatory explanation + the OPTIONAL qualitative
    diagnostic. Locked write-once BEFORE the attention check is
    delivered."""
    best = payload.get("best")
    worst = payload.get("worst")
    if best not in VERSION_LABELS:
        return "missing best-version choice"
    if worst not in VERSION_LABELS:
        return "missing worst-version choice"
    if best == worst:
        return "best and worst must be different versions"
    if len(str(payload.get("best_why") or "").strip()) < 50:
        return "explanation under 50 characters"
    comment = payload.get("disconnect_comment", "")
    if not isinstance(comment, str):
        return "disconnect comment must be text"
    if len(comment.strip()) > DISCONNECT_COMMENT_MAX:
        return ("disconnect comment over "
                f"{DISCONNECT_COMMENT_MAX} characters")
    return None


def preference_matches(lock: dict[str, Any],
                       payload: dict[str, Any]) -> bool:
    """The final submission must restate the whole locked block —
    including the optional diagnostic (empty string when skipped)."""
    return all(payload.get(k) == lock.get(k)
               for k in ("best", "worst", "best_why",
                         "disconnect_comment"))


def validate_pilot_answers(payload: dict[str, Any],
                           n_attention_options: int) -> str | None:
    """Server-side enforcement of every mandatory pilot answer.
    Booleans are explicitly rejected everywhere an integer is
    required."""
    ratings = payload.get("version_ratings")
    if not isinstance(ratings, dict):
        return "missing version_ratings"
    for label in VERSION_LABELS:
        block = ratings.get(label)
        if not isinstance(block, dict):
            return f"missing ratings for {label}"
        for item in RATED_ITEMS_PILOT:
            value = block.get(item)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not 1 <= value <= 7):
                return f"invalid {item} rating for {label}"
    pref_error = validate_pilot_preference(payload)
    if pref_error:
        return pref_error
    chosen = payload.get("attention_choice")
    if (isinstance(chosen, bool) or not isinstance(chosen, int)
            or not 0 <= chosen < n_attention_options):
        return "attention answer outside the delivered option range"
    return validate_demographics(payload.get("demographics"))


def build_identity_record(
    sid: str, pid: str, preview: bool,
    consent: dict[str, Any], now: str,
    prolific_study_id: str = "", prolific_session_id: str = "",
) -> dict[str, Any]:
    """The consent/linkage record: EXACTLY what the consent text
    enumerates — Prolific PID, Study ID, Session ID, consent choice,
    consent timestamp (+ the consent version/hash proving what was
    shown). Stored under identities/ SEPARATELY from research
    responses; never printed in routine logs. The browser user-agent
    is a technical log and lives in the server-side session record,
    NOT here (adversarial-review fix: the identity record must not
    exceed its consent enumeration)."""
    return {
        "session_id": sid,
        "prolific_pid": pid,
        "prolific_study_id": prolific_study_id,
        "prolific_session_id": prolific_session_id,
        "preview": preview,
        "created": now,
        "consented_at": now,
        "consent_choice": "agreed",
        "consent_version": str(consent.get("version") or "").strip(),
        "consent_sha256": str(consent.get("sha256") or "").strip(),
        "study_version": PILOT_PROTOCOL_VERSION,
    }


#: Keys derived server-side; client-supplied values are dropped so a
#: tampered submission cannot plant analyst-facing fields.
PILOT_SERVER_DERIVED_KEYS = (
    "best_condition", "worst_condition", "attention_passed",
    "version_conditions", "order", "order_index", "prolific_pid",
    "submitted", "preview",
)


def grade_pilot_answers(secret: dict[str, Any],
                        payload: dict[str, Any]) -> dict[str, Any]:
    """The SEPARATE deblinded analysis record: the blinded answers
    plus server-derived condition mappings and attention grading.
    The blinded answers.json never contains these fields."""
    graded = {k: v for k, v in payload.items()
              if k not in PILOT_SERVER_DERIVED_KEYS}
    mapping = secret["version_conditions"]
    if graded.get("best") in mapping:
        graded["best_condition"] = mapping[graded["best"]]
    if graded.get("worst") in mapping:
        graded["worst_condition"] = mapping[graded["worst"]]
    chosen = graded.get("attention_choice")
    graded["attention_passed"] = (
        chosen == secret["attention_correct_index"]
        if isinstance(chosen, int)
        and not isinstance(chosen, bool) else None)
    graded["version_conditions"] = mapping
    graded["order"] = secret["order"]
    graded["order_index"] = secret["order_index"]
    return graded


def blinded_answers(payload: dict[str, Any]) -> dict[str, Any]:
    """The participant answer file: Version 1/2/3 responses only —
    no condition identities, no platform identifiers."""
    return {k: v for k, v in payload.items()
            if k not in PILOT_SERVER_DERIVED_KEYS}
