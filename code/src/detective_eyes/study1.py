"""Study-1 participant delivery: assignment, blinding, payload shaping.

The participant-facing page must never see condition names, policy tokens,
clip ids, or the attention-check answer (author decision 2026-07-22:
generic stimulus + condition names only). The server keeps the true
mapping in a per-session secret record; the public payload speaks only of
"Version 1"/"Version 2" and a scene video file named scene-N.mp4.

Counterbalancing: 8 cells = 4 scenes x 2 orders (AB/BA). Cells are
assigned least-COMPLETED-first (assigned count as tiebreak), so dropouts
self-heal: an abandoned session inflates only the tiebreak, and top-up
recruits flow to the cells that still lack completed submissions. A
returning PROLIFIC_PID keeps its original cell. Starts without a real
PROLIFIC_PID (researcher previews, the literal {{%PROLIFIC_PID%}}
template, stripped query strings) get a fixed preview cell and are never
counted.
"""

from __future__ import annotations

import json
import os
import random
import threading
from pathlib import Path
from typing import Any

ORDERS = ("AB", "BA")
VERSION_LABELS = ("Version 1", "Version 2")
PID_PLACEHOLDER = "{{%PROLIFIC_PID%}}"
STUDY1_PROTOCOL_VERSION = "study1-protocol-v2-2026-07-22"
RATED_ITEMS = ("enjoyment", "noticing", "progression", "groundedness",
               "repetitiveness")
#: The exact consent the deployed page displays. The server refuses any
#: start whose (version, sha256) differ — editing the consent text in
#: study1.html therefore REQUIRES bumping the version and re-measuring the
#: hash here (the page hashes its normalized innerText client-side).
STUDY1_CONSENT_VERSION = "study1-consent-v3-2026-07-23"
STUDY1_CONSENT_SHA256 = (
    "ef55638a80f52a7d9f6a078e408296c9ce1913f0c24d323f2b4459ff41f613c0")
#: Permitted demographic values (protocol v2). The EN DASHES are
#: deliberate: values must byte-match the deployed page's options.
DEMOGRAPHIC_OPTIONS = {
    "age": ("18–24", "25–34", "35–44", "45–54",  # noqa: RUF001
            "55+", "Prefer not to say"),
    "gender": ("Woman", "Man", "Non-binary", "Self-described",
               "Prefer not to say"),
    "commute": ("No regular commute", "Under 15 min",
                "15–45 min", "Over 45 min",  # noqa: RUF001
                "Prefer not to say"),
}

#: Substrings that must never appear in a participant payload. Used by the
#: blinding self-check (and the test suite) against the serialized JSON.
FORBIDDEN_IN_PAYLOAD = (
    "OBS_", "mono", "policy", "personal_42", "aria_g2", "f3",
    "dramatized", "case file", "correct",
)


def load_bundle(path: Path) -> dict[str, Any]:
    bundle: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    scenes = bundle["scenes"]
    for key, scene in scenes.items():
        for cond in ("A", "B"):
            if not scene.get(cond):
                raise ValueError(f"{key}: condition {cond} has no sentences")
        if len(scene["A"]) != len(scene["B"]):
            raise ValueError(f"{key}: A/B sentence counts differ")
    return bundle


def is_preview_pid(pid: str) -> bool:
    """Empty, whitespace, or the unsubstituted Prolific URL template."""
    return not pid.strip() or pid.strip() == PID_PLACEHOLDER


class Study1Assignments:
    """File-backed balanced cell assignment (survives server restarts)."""

    def __init__(self, path: Path, scene_keys: list[str]) -> None:
        self.path = path
        self.cells = [
            f"{scene}:{order}" for scene in sorted(scene_keys)
            for order in ORDERS
        ]
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {
            "counts": {}, "completed": {}, "by_pid": {}, "sessions": {},
        }
        if path.exists():
            self._data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("counts", "completed", "by_pid", "sessions"):
                self._data.setdefault(key, {})

    def _write(self) -> None:
        """Atomic persist: a crash mid-write must never corrupt the file
        (a truncated JSON would block the next server start)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def assign(self, pid: str, session_id: str) -> tuple[str, str, bool]:
        """Return (scene_key, order, preview). Sticky per PROLIFIC_PID;
        preview traffic gets a fixed cell and never touches the counts."""
        with self._lock:
            if is_preview_pid(pid):
                cell = self.cells[0]
                self._data["sessions"][session_id] = f"{cell}!preview"
                self._write()
                scene, order = cell.rsplit(":", 1)
                return scene, order, True
            if pid in self._data["by_pid"]:
                cell = self._data["by_pid"][pid]
            else:
                counts = self._data["counts"]
                done = self._data["completed"]
                cell = min(self.cells, key=lambda c: (
                    done.get(c, 0), counts.get(c, 0), c))
                counts[cell] = counts.get(cell, 0) + 1
                self._data["by_pid"][pid] = cell
            self._data["sessions"][session_id] = cell
            self._write()
        scene, order = cell.rsplit(":", 1)
        return scene, order, False

    def complete(self, session_id: str) -> None:
        """Count a finished submission toward its cell (idempotence is the
        caller's job: call only on the first answers.json write)."""
        with self._lock:
            cell = self._data["sessions"].get(session_id, "")
            if not cell or cell.endswith("!preview"):
                return
            done = self._data["completed"]
            done[cell] = done.get(cell, 0) + 1
            self._write()


def participant_payload(
    bundle: dict[str, Any], scene_key: str, order: str, session_id: str,
    shuffle_seed: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build (public payload, server-side secret) for one participant.

    The public half carries version-labelled sentence lists in presentation
    order, the generic video path, and the attention check with its options
    shuffled. Pass a server-held salt via shuffle_seed so the permutation
    is NOT computable from client-visible values once the code is public.
    The secret half records the true mapping and the correct option index
    after shuffling.
    """
    scene = bundle["scenes"][scene_key]
    conds = ("A", "B") if order == "AB" else ("B", "A")
    versions = [
        {"label": VERSION_LABELS[i], "sentences": list(scene[cond])}
        for i, cond in enumerate(conds)
    ]
    check = scene["attention"]
    option_ids = list(range(len(check["options"])))
    random.Random(shuffle_seed or session_id).shuffle(option_ids)
    options = [check["options"][i] for i in option_ids]
    public = {
        "video": f"/study1/media/{scene['video']}",
        "tick_seconds": bundle["tick_seconds"],
        "n_sentences": len(scene["A"]),
        "versions": versions,
        "attention": {"question": check["question"], "options": options},
    }
    secret = {
        "scene": scene_key,
        "clip_id": scene["clip_id"],
        "order": order,
        "version_conditions": {VERSION_LABELS[i]: c
                               for i, c in enumerate(conds)},
        "attention_correct_index": option_ids.index(check["correct"]),
        "attention_n_options": len(options),
    }
    leak = payload_leaks(public)
    if leak:
        raise ValueError(f"blinding self-check failed: {leak!r} in payload")
    return public, secret


def payload_leaks(public: dict[str, Any]) -> str | None:
    """Return the first forbidden substring found in the payload, if any.

    Narration sentences legitimately contain arbitrary prose, so they are
    exempt; everything else (keys, labels, paths, the attention check) must
    be clean of internal names.
    """
    scrubbed = {k: v for k, v in public.items() if k != "versions"}
    scrubbed["version_labels"] = [v["label"] for v in public["versions"]]
    text = json.dumps(scrubbed, ensure_ascii=False)
    return next((s for s in FORBIDDEN_IN_PAYLOAD if s in text), None)


def validate_consent(payload: dict[str, Any]) -> str | None:
    """Active consent must arrive WITH the start request — no session,
    assignment, or telemetry may exist before it. The version and text
    hash must match the deployed consent EXACTLY. Returns an error string
    for the 400 response, or None when consent is valid."""
    consent = payload.get("consent")
    if not (isinstance(consent, dict) and consent.get("agreed") is True):
        return "active consent required before the session can start"
    if str(consent.get("version") or "") != STUDY1_CONSENT_VERSION:
        return "consent version mismatch"
    if str(consent.get("sha256") or "") != STUDY1_CONSENT_SHA256:
        return "consent text hash mismatch"
    return None


def validate_preference_lock(payload: dict[str, Any]) -> str | None:
    """The primary preference block, locked server-side BEFORE the
    attention check or any transcript text is available."""
    if payload.get("preference") not in VERSION_LABELS:
        return "missing preference"
    strength = payload.get("preference_strength")
    if isinstance(strength, bool) or strength not in (1, 2, 3):
        return "preference strength must be an integer from 1 to 3"
    if len(str(payload.get("preference_why") or "").strip()) < 50:
        return "preference explanation under 50 characters"
    return None


def preference_lock_matches(lock: dict[str, Any],
                            payload: dict[str, Any]) -> bool:
    """The final submission must restate exactly the locked primary."""
    return all(payload.get(k) == lock.get(k) for k in (
        "preference", "preference_strength", "preference_why"))


def build_session_record(
    sid: str, pid: str, preview: bool, participant: str | None,
    user_agent: str, secret: dict[str, Any], consent: dict[str, Any],
    now: str, prolific_study_id: str = "", prolific_session_id: str = "",
) -> dict[str, Any]:
    """The consent/linkage record, written at (and only at) active
    consent: Prolific PID + Study ID + Session ID + consent choice +
    consent timestamp live HERE — platform identifiers are stored
    separately from the research responses (answers.json)."""
    return {
        "session_id": sid,
        "prolific_pid": pid,
        "prolific_study_id": prolific_study_id,
        "prolific_session_id": prolific_session_id,
        "preview": preview,
        "participant": participant,
        "user_agent": user_agent,
        "created": now,
        "consented_at": now,
        "consent_choice": "agreed",
        "consent_version": str(consent.get("version") or "").strip(),
        "consent_sha256": str(consent.get("sha256") or "").strip(),
        "study_version": STUDY1_PROTOCOL_VERSION,
        "secret": secret,
    }


def validate_demographics(demo: Any) -> str | None:
    """Every demographic field checked against its permitted values;
    gender_self required for Self-described and rejected otherwise."""
    if not isinstance(demo, dict):
        return "missing or malformed demographics"
    for field in ("age", "gender", "commute"):
        if demo.get(field) not in DEMOGRAPHIC_OPTIONS[field]:
            return f"invalid demographic value for {field}"
    fam = demo.get("ai_familiarity")
    if fam != "Prefer not to say" and (
            isinstance(fam, bool) or not isinstance(fam, int)
            or not 1 <= fam <= 7):
        return "invalid demographic value for ai_familiarity"
    gender_self = str(demo.get("gender_self") or "").strip()
    if demo.get("gender") == "Self-described":
        if not gender_self:
            return "gender_self required for Self-described"
    elif gender_self:
        return "gender_self only allowed for Self-described"
    return None


def validate_answers(payload: dict[str, Any],
                     n_attention_options: int) -> str | None:
    """Server-side enforcement of the revised answer requirements
    (protocol v2). Returns an error string for the 400 response, or None."""
    ratings = payload.get("version_ratings")
    if not isinstance(ratings, dict):
        return "missing version_ratings"
    for label in VERSION_LABELS:
        block = ratings.get(label)
        if not isinstance(block, dict):
            return f"missing ratings for {label}"
        for item in RATED_ITEMS:
            value = block.get(item)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not 1 <= value <= 7):
                return f"invalid {item} rating for {label}"
    lock_error = validate_preference_lock(payload)
    if lock_error:
        return lock_error
    if payload.get("post_preference") not in VERSION_LABELS:
        return "missing post-reading preference"
    chosen = payload.get("attention_choice")
    if (isinstance(chosen, bool) or not isinstance(chosen, int)
            or not 0 <= chosen < n_attention_options):
        return "attention answer outside the delivered option range"
    return validate_demographics(payload.get("demographics"))


def start_response(public: dict[str, Any]) -> dict[str, Any]:
    """The payload served at start/resume: the attention check is delivered
    only later (own endpoint, after the primary preference) so neither its
    options nor any transcript-derived hint precedes that point."""
    return {k: v for k, v in public.items() if k != "attention"}


#: Keys grade_answers derives server-side. Client-supplied values for
#: these are dropped before grading so a tampered submission cannot plant
#: fields an analyst would read as server-derived.
SERVER_DERIVED_KEYS = (
    "preference_condition", "post_preference_condition", "attention_passed",
    "version_conditions", "scene", "clip_id", "order", "prolific_pid",
    "participant", "submitted",
)


def grade_answers(secret: dict[str, Any], payload: dict[str, Any],
                  ) -> dict[str, Any]:
    """Attach the de-blinded fields to a submitted answer set."""
    graded = {k: v for k, v in payload.items()
              if k not in SERVER_DERIVED_KEYS}
    pref = graded.get("preference")
    if pref in ("Version 1", "Version 2"):
        graded["preference_condition"] = secret["version_conditions"][pref]
    post = graded.get("post_preference")
    if post in ("Version 1", "Version 2"):
        graded["post_preference_condition"] = (
            secret["version_conditions"][post])
    chosen = graded.get("attention_choice")
    graded["attention_passed"] = (
        chosen == secret["attention_correct_index"]
        if isinstance(chosen, int) and not isinstance(chosen, bool) else None
    )
    graded["version_conditions"] = secret["version_conditions"]
    graded["scene"] = secret["scene"]
    graded["clip_id"] = secret["clip_id"]
    graded["order"] = secret["order"]
    return graded
