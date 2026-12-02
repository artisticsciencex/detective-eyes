"""Confirmatory N=48 participant delivery: slot assignment,
blinding, the primary comparative item, validation, deblinded
grading. Isolated from (and read-only over) the pilot lane; the
canonical demographics validator is imported read-only so the exact
enumerations and conditional self-description rule are preserved.
"""

from __future__ import annotations

import fcntl
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

from ..study1 import is_preview_pid, validate_demographics
from .manifest import CONDITIONS, N_SLOTS, ORDERS, Slot, build_manifest

FULL_LANE = "study1-full-n48-v1"
VERSION_LABELS = ("Version 1", "Version 2", "Version 3")
FULL_PROTOCOL_VERSION = "study1-full-n48-protocol-v1-2026-07-25"
#: Deployed full-study consent (measured from the served page's
#: normalized innerText; the server refuses mismatches).
FULL_CONSENT_VERSION = "study1-full-n48-consent-v1-2026-07-25"
FULL_CONSENT_SHA256 = (
    "2b9f4c4593e9db7a9bfcf9746935061a2a0f5e288540e2ba04a301e6adc2b449")
#: The nine mandatory per-version items (unchanged from the pilot;
#: beyond_visible_content is a MANIPULATION CHECK only).
RATED_ITEMS_FULL = (
    "enjoyment", "anticipation", "followable_story", "carryforward",
    "scene_influence", "minor_significance", "repetitiveness",
    "natural_scene_connection", "beyond_visible_content",
)
DISCONNECT_COMMENT_MAX = 2000
FORBIDDEN_IN_FULL_PAYLOAD = (
    "G2", "g2", "MONO", "mono", "FACTUAL", "factual", "policy",
    "gemini", "flash", "contract", "prompt", "sha256", "condition",
    "storyteller", "secret", "slot_id", "clip_id", "replicate",
    "aria_", "runs/", "attempt", "order_index",
)


def load_full_bundle(path: Path) -> dict[str, Any]:
    """Load and structurally validate a full-study bundle: four
    clips x two replicates x three conditions x 20 updates."""
    bundle: dict[str, Any] = json.loads(
        path.read_text(encoding="utf-8"))
    if bundle.get("lane") != FULL_LANE:
        raise ValueError(f"not a {FULL_LANE} bundle: {path}")
    clips = bundle["clips"]
    if len(clips) != 4:
        raise ValueError(f"{len(clips)} clips != 4")
    for clip_id, entry in clips.items():
        reps = entry["replicates"]
        if sorted(reps) != ["0", "1"]:
            raise ValueError(f"{clip_id}: replicates {sorted(reps)}")
        for rep, conds in reps.items():
            for cond in CONDITIONS:
                rows = conds.get(cond)
                if not rows or len(rows) != bundle["n_updates"]:
                    raise ValueError(
                        f"{clip_id} r{rep} {cond}: "
                        f"{len(rows or [])} updates")
        att = entry["attention"]
        for rep in ("0", "1"):
            check = att[rep]
            if not (isinstance(check.get("options"), list)
                    and len(check["options"]) >= 3
                    and isinstance(check.get("correct"), int)):
                raise ValueError(f"{clip_id} r{rep}: attention "
                                 "malformed")
    return bundle


class _FileLock:
    """fcntl-based exclusive lock held for one read-modify-write."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: Any = None

    def __enter__(self) -> _FileLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w")
        fcntl.flock(self._fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc: object) -> None:
        fcntl.flock(self._fh, fcntl.LOCK_UN)
        self._fh.close()


class FullAssignments:
    """Persistent, atomic 48-slot assignment state — NOT an integer
    cap. States per slot: available -> reserved -> completed.
    Preview traffic never touches a slot. Writes are atomic
    (tmp+rename) under a lock; recovery ignores partial temp files;
    reopen is a separate researcher-side operation with an immutable
    audit trail."""

    def __init__(self, path: Path, slots: tuple[Slot, ...]) -> None:
        self.path = path
        self.slots = slots
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        # a stale partial write is never read (atomic rename), but a
        # leftover .tmp must not block future writes
        tmp = path.with_suffix(".tmp")
        if tmp.exists():
            tmp.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._flock():
            self._reload()
            self._write()          # materialize the initial state

    def _flock(self) -> _FileLock:
        """Inter-process exclusive lock: the server AND the local
        reopen CLI both mutate the same state file; every
        read-modify-write cycle holds this lock so neither can
        clobber the other."""
        return _FileLock(self.path.with_suffix(".flock"))

    def _reload(self) -> None:
        """Re-read the persisted state (the reopen CLI may have
        changed it since we last looked); fresh default otherwise."""
        if self.path.exists():
            self._data = json.loads(
                self.path.read_text(encoding="utf-8"))
        else:
            self._data = {"slot_state": {}, "by_pid": {},
                          "sessions": {}}
        for s in self.slots:                     # forward-compatible
            self._data.setdefault("slot_state", {}).setdefault(
                s.slot_id, {"state": "available", "pid": None,
                            "sessions": []})
        self._data.setdefault("by_pid", {})
        self._data.setdefault("sessions", {})

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def _slot(self, slot_id: str) -> Slot:
        for s in self.slots:
            if s.slot_id == slot_id:
                return s
        raise KeyError(slot_id)

    def _counts_locked(self) -> dict[str, int]:
        states = [v["state"]
                  for v in self._data["slot_state"].values()]
        return {"available": states.count("available"),
                "reserved": states.count("reserved"),
                "completed": states.count("completed")}

    def counts(self) -> dict[str, int]:
        with self._lock, self._flock():
            self._reload()
            return self._counts_locked()

    def assign(self, pid: str, session_id: str,
               preview_slot: int | None = None,
               ) -> tuple[Slot, bool, str | None]:
        """Return (slot, preview, refusal). refusal in {None,
        'already_participated', 'displaced', 'temporarily_unavailable',
        'study_full'}. Atomic under concurrent starts."""
        if is_preview_pid(pid):
            idx = (preview_slot if preview_slot is not None
                   and 0 <= preview_slot < N_SLOTS else 0)
            return self.slots[idx], True, None
        with self._lock, self._flock():
            self._reload()
            by_pid = self._data["by_pid"]
            if pid in by_pid:
                entry = by_pid[pid]
                if entry.get("completed"):
                    return self.slots[0], False, "already_participated"
                if entry.get("displaced"):
                    return self.slots[0], False, "displaced"
                slot = self._slot(entry["slot_id"])
                st = self._data["slot_state"][slot.slot_id]
                st["sessions"].append(session_id)
                self._data["sessions"][session_id] = slot.slot_id
                self._write()
                return slot, False, None
            counts = self._counts_locked()
            if counts["available"] == 0:
                if counts["completed"] >= N_SLOTS:
                    return self.slots[0], False, "study_full"
                return self.slots[0], False, "temporarily_unavailable"
            for s in self.slots:                 # lowest available
                st = self._data["slot_state"][s.slot_id]
                if st["state"] == "available":
                    st["state"] = "reserved"
                    st["pid"] = pid
                    st["sessions"].append(session_id)
                    by_pid[pid] = {"slot_id": s.slot_id,
                                   "completed": False,
                                   "displaced": False}
                    self._data["sessions"][session_id] = s.slot_id
                    self._write()
                    return s, False, None
            raise RuntimeError("unreachable: available miscount")

    def is_completed(self, pid: str) -> bool:
        with self._lock, self._flock():
            self._reload()
            entry = self._data["by_pid"].get(pid)
            return bool(entry and entry.get("completed"))

    def is_displaced(self, pid: str) -> bool:
        """True if this PID's slot was reopened by an audited reopen —
        i.e. the participant was confirmed returned on Prolific. A
        displaced PID may never lock a preference, fetch attention,
        submit answers, or receive the completion code."""
        with self._lock, self._flock():
            self._reload()
            entry = self._data["by_pid"].get(pid)
            return bool(entry and entry.get("displaced"))

    def complete(self, session_id: str, pid: str) -> bool:
        """Mark the session's slot completed — idempotent per slot,
        per PID, per session; returns False when nothing counted
        (preview, replayed, displaced, or foreign session)."""
        with self._lock, self._flock():
            self._reload()
            slot_id = self._data["sessions"].get(session_id)
            if not slot_id:
                return False
            st = self._data["slot_state"][slot_id]
            entry = self._data["by_pid"].get(pid)
            if (st["state"] != "reserved" or st["pid"] != pid
                    or entry is None or entry.get("completed")
                    or entry.get("displaced")):
                return False
            st["state"] = "completed"
            entry["completed"] = True
            self._write()
            return True

    def reopen(self, slot_id: str, session_id: str, reason: str,
               audit_path: Path) -> None:
        """Researcher-side reopen of ONE reserved slot whose
        participant is confirmed returned/abandoned on Prolific.
        Exact targets only; completed slots refuse; nothing is
        deleted or overwritten; an immutable audit line is appended
        and the displaced PID can never complete this study."""
        if not reason.strip():
            raise ValueError("a written reason is required")
        with self._lock, self._flock():
            self._reload()
            if slot_id not in self._data["slot_state"]:
                raise KeyError(f"unknown slot id {slot_id!r} "
                               "(exact ids only; no wildcards)")
            st = self._data["slot_state"][slot_id]
            if st["state"] == "completed":
                raise ValueError(f"REFUSING to reopen completed "
                                 f"slot {slot_id}")
            if st["state"] != "reserved":
                raise ValueError(f"slot {slot_id} is not reserved "
                                 f"(state {st['state']!r})")
            if session_id not in st["sessions"]:
                raise ValueError(
                    f"session {session_id!r} does not belong to "
                    f"slot {slot_id} (exact match required)")
            displaced_pid = st["pid"]
            entry = self._data["by_pid"].get(displaced_pid or "")
            if entry is not None:
                entry["displaced"] = True
            st["state"] = "available"
            st["pid"] = None
            # session history is PRESERVED in st["sessions"]
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "action": "reopen", "slot_id": slot_id,
                    "session_id": session_id,
                    "displaced_pid_present": bool(displaced_pid),
                    "reason": reason.strip(),
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }, ensure_ascii=False) + "\n")
            self._write()


def build_session_secret(bundle: dict[str, Any], slot: Slot,
                         session_id: str, shuffle_seed: str,
                         ) -> dict[str, Any]:
    """Server-side secret: the deblinded slot mapping, the
    comparative-item orientation, and the attention key."""
    label_of = {cond: VERSION_LABELS[i]
                for i, cond in enumerate(slot.order)}
    left_cond = "G2" if slot.g2_left else "MONO"
    right_cond = "MONO" if slot.g2_left else "G2"
    check = bundle["clips"][slot.clip_id]["attention"][
        str(slot.replicate_index)]
    option_ids = list(range(len(check["options"])))
    random.Random(shuffle_seed or session_id).shuffle(option_ids)
    return {
        "lane": FULL_LANE,
        "slot": slot.as_record(),
        "version_conditions": {label_of[c]: c for c in CONDITIONS},
        "compare": {"left_condition": left_cond,
                    "right_condition": right_cond,
                    "left_label": label_of[left_cond],
                    "right_label": label_of[right_cond]},
        "attention_option_ids": option_ids,
        "attention_correct_index": option_ids.index(check["correct"]),
        "attention_n_options": len(option_ids),
    }


def full_participant_payload(bundle: dict[str, Any],
                             secret: dict[str, Any],
                             ) -> dict[str, Any]:
    """Blinded public payload: version-labelled update lists in
    presentation order, the generic media path, timing, and the
    comparative item's two Version labels in display order — never
    a condition id or mapping."""
    slot = secret["slot"]
    clip = bundle["clips"][slot["clip_id"]]
    rows = clip["replicates"][str(slot["replicate_index"])]
    versions = [
        {"label": VERSION_LABELS[i],
         "sentences": [
             {"display_from_s": int(u["display_from_s"]),
              "text": str(u["text"])} for u in rows[cond]]}
        for i, cond in enumerate(slot["order"])
    ]
    public = {
        "video": f"/study1-full/media/{clip['video']}",
        "tick_seconds": int(bundle["tick_seconds"]),
        "n_sentences": int(bundle["n_updates"]),
        "video_seconds": int(bundle["video_seconds"]),
        "versions": versions,
        "compare": {"left": secret["compare"]["left_label"],
                    "right": secret["compare"]["right_label"]},
    }
    leak = full_payload_leaks(public)
    if leak:
        raise ValueError(
            f"full-study blinding self-check failed: {leak!r}")
    return public


def full_payload_leaks(public: dict[str, Any]) -> str | None:
    scrubbed: dict[str, Any] = {
        k: v for k, v in public.items() if k != "versions"}
    scrubbed["version_labels"] = [
        v["label"] for v in public.get("versions", [])]
    text = json.dumps(scrubbed, ensure_ascii=False)
    return next(
        (s for s in FORBIDDEN_IN_FULL_PAYLOAD if s in text), None)


def attention_payload(bundle: dict[str, Any],
                      secret: dict[str, Any]) -> dict[str, Any]:
    slot = secret["slot"]
    check = bundle["clips"][slot["clip_id"]]["attention"][
        str(slot["replicate_index"])]
    return {
        "question": str(check["question"]),
        "options": [str(check["options"][i])
                    for i in secret["attention_option_ids"]],
    }


def validate_full_consent(payload: dict[str, Any]) -> str | None:
    consent = payload.get("consent")
    if not (isinstance(consent, dict)
            and consent.get("agreed") is True):
        return "active consent required before the session can start"
    if str(consent.get("version") or "") != FULL_CONSENT_VERSION:
        return "consent version mismatch"
    if str(consent.get("sha256") or "") != FULL_CONSENT_SHA256:
        return "consent text hash mismatch"
    return None


def validate_full_preference(payload: dict[str, Any]) -> str | None:
    """Best/worst + PRIMARY comparative response + explanation +
    optional comment. Locked write-once before attention."""
    best = payload.get("best")
    worst = payload.get("worst")
    if best not in VERSION_LABELS:
        return "missing best-version choice"
    if worst not in VERSION_LABELS:
        return "missing worst-version choice"
    if best == worst:
        return "best and worst must be different versions"
    compare = payload.get("compare_choice")
    if (isinstance(compare, bool) or not isinstance(compare, int)
            or not 1 <= compare <= 7):
        return "missing comparative-preference response"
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
    return all(payload.get(k) == lock.get(k)
               for k in ("best", "worst", "compare_choice",
                         "best_why", "disconnect_comment"))


def validate_full_answers(payload: dict[str, Any],
                          n_attention_options: int) -> str | None:
    ratings = payload.get("version_ratings")
    if not isinstance(ratings, dict):
        return "missing version_ratings"
    for label in VERSION_LABELS:
        block = ratings.get(label)
        if not isinstance(block, dict):
            return f"missing ratings for {label}"
        for item in RATED_ITEMS_FULL:
            value = block.get(item)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not 1 <= value <= 7):
                return f"invalid {item} rating for {label}"
    pref_error = validate_full_preference(payload)
    if pref_error:
        return pref_error
    chosen = payload.get("attention_choice")
    if (isinstance(chosen, bool) or not isinstance(chosen, int)
            or not 0 <= chosen < n_attention_options):
        return "attention answer outside the delivered option range"
    return validate_demographics(payload.get("demographics"))


def signed_compare_score(secret: dict[str, Any], raw: int) -> int:
    """Deblinded signed primary score, centered on zero: POSITIVE
    always means preference for G2, NEGATIVE for MONO. Raw 1-7 is
    relative to the DISPLAYED left/right."""
    if secret["compare"]["left_condition"] == "G2":
        return 4 - raw
    return raw - 4


def build_identity_record(
    sid: str, pid: str, preview: bool, consent: dict[str, Any],
    now: str, prolific_study_id: str = "",
    prolific_session_id: str = "",
) -> dict[str, Any]:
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
        "study_version": FULL_PROTOCOL_VERSION,
    }


FULL_SERVER_DERIVED_KEYS = (
    "best_condition", "worst_condition", "attention_passed",
    "version_conditions", "order", "order_index", "slot_id",
    "clip_id", "replicate_index", "compare_signed_g2",
    "compare_left_condition", "prolific_pid", "submitted", "preview",
)


def grade_full_answers(secret: dict[str, Any],
                       payload: dict[str, Any]) -> dict[str, Any]:
    """SEPARATE deblinded analysis record: condition mappings, slot
    provenance, attention grading, and the signed primary score."""
    graded = {k: v for k, v in payload.items()
              if k not in FULL_SERVER_DERIVED_KEYS}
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
    raw = graded.get("compare_choice")
    if isinstance(raw, int) and not isinstance(raw, bool):
        graded["compare_signed_g2"] = signed_compare_score(secret, raw)
    graded["compare_left_condition"] = (
        secret["compare"]["left_condition"])
    graded["version_conditions"] = mapping
    slot = secret["slot"]
    graded["slot_id"] = slot["slot_id"]
    graded["clip_id"] = slot["clip_id"]
    graded["replicate_index"] = slot["replicate_index"]
    graded["order"] = slot["order"]
    graded["order_index"] = slot["order_index"]
    return graded


def blinded_answers(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items()
            if k not in FULL_SERVER_DERIVED_KEYS}


__all__ = [
    "CONDITIONS",
    "DISCONNECT_COMMENT_MAX",
    "FORBIDDEN_IN_FULL_PAYLOAD",
    "FULL_CONSENT_SHA256",
    "FULL_CONSENT_VERSION",
    "FULL_LANE",
    "FULL_PROTOCOL_VERSION",
    "FULL_SERVER_DERIVED_KEYS",
    "N_SLOTS",
    "ORDERS",
    "RATED_ITEMS_FULL",
    "VERSION_LABELS",
    "FullAssignments",
    "attention_payload",
    "blinded_answers",
    "build_identity_record",
    "build_manifest",
    "build_session_secret",
    "full_participant_payload",
    "full_payload_leaks",
    "grade_full_answers",
    "load_full_bundle",
    "preference_matches",
    "signed_compare_score",
    "validate_full_answers",
    "validate_full_consent",
    "validate_full_preference",
]
