"""Part II production field lane: recruitment-identifier validation,
identity separation, sticky one-session-per-submission, and completion
integrity.

This reuses the AUDITED Study-1 approach (``detective_eyes.study1``'s
placeholder rule, the ``identities/`` -vs- research-record split, the
fcntl-locked atomic read-modify-write, and the
persist-before-releasing-the-code ordering) with one deliberate
difference: Study 1 treats an empty or unsubstituted ``PROLIFIC_PID`` as
*preview* traffic, whereas the Part II field lane is real and paid, so a
missing / placeholder / malformed identifier is **refused** before any
session is created and before any provider is constructed or called.

Separation contract
-------------------
* Recruitment identifiers live ONLY under ``<root>/identities/`` (0700,
  files 0600), keyed by a salted hash of the submission.
* Research records (session directories: narrative, frames, recordings,
  survey answers, manifests, exports) carry ONLY the internal random
  session id. ``strip_identifiers`` is applied to anything a client
  could influence, so a tampered client cannot plant an identifier into
  a research record.
* No IP address is ever recorded.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import secrets
import threading
from pathlib import Path
from typing import Any

#: The unsubstituted Prolific URL template (canonical Study-1 literal).
PID_PLACEHOLDER = "{{%PROLIFIC_PID%}}"
#: Prolific identifiers as they actually arrive (Study-1 audited rule).
PROLIFIC_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
#: Values that are obviously not a real submission identity.
_PLACEHOLDER_TOKENS = frozenset({
    "", "na", "n/a", "none", "null", "undefined", "test", "testing",
    "prolific_pid", "study_id", "session_id", "xxx", "xxxx",
    "placeholder", "your_pid", "debug", "preview", "example",
})
#: Keys a client must never be able to write into a research record.
IDENTIFIER_KEYS = (
    "prolific_pid", "PROLIFIC_PID", "study_id", "STUDY_ID",
    "prolific_study_id", "prolific_session_id", "participant",
    "external_id", "pid", "ip", "ip_address", "remote_addr",
)


def looks_like_placeholder(value: str) -> bool:
    """Missing, whitespace-only, an unsubstituted template, or an
    obvious stand-in. Study 1 routed these to preview; the paid field
    lane refuses them."""
    v = (value or "").strip()
    if not v or v == PID_PLACEHOLDER:
        return True
    if v.lower() in _PLACEHOLDER_TOKENS:
        return True
    # any residual templating markers
    return any(m in v for m in ("{{", "}}", "%%", "<", ">"))


def validate_prolific_identity(
        prolific_pid: str, study_id: str,
        session_id: str) -> str | None:
    """Return an error reason, or ``None`` when the submission identity
    is usable. Called BEFORE a session is created or admitted, so an
    invalid identity can never cause a paid call."""
    fields = (("PROLIFIC_PID", prolific_pid), ("STUDY_ID", study_id),
              ("SESSION_ID", session_id))
    for name, raw in fields:
        value = (raw or "").strip()
        if not value:
            return f"missing {name}"
        if looks_like_placeholder(value):
            return f"placeholder {name}"
        if not PROLIFIC_ID_RE.fullmatch(value):
            return f"malformed {name}"
    return None


def submission_key(prolific_pid: str, study_id: str, session_id: str,
                   salt: str) -> str:
    """A salted, non-reversible key for one Prolific SUBMISSION. Used as
    the identity filename so that a directory listing leaks nothing, and
    so the same submission always resolves to the same internal
    session."""
    blob = "\x1f".join((prolific_pid.strip(), study_id.strip(),
                        session_id.strip(), salt))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def strip_identifiers(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove every recruitment identifier from a client-supplied
    payload before it is stored as a research record."""
    return {k: v for k, v in payload.items()
            if k not in IDENTIFIER_KEYS}


class _FileLock:
    """fcntl-based exclusive lock held for one read-modify-write, so the
    server and any local operations CLI cannot clobber each other."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: Any = None

    def __enter__(self) -> _FileLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w")
        fcntl.flock(self._fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fh is not None:
            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()
            self._fh = None


class FieldIdentityStore:
    """The ONLY place recruitment identifiers are stored.

    ``resolve`` is the sticky one-session-per-submission primitive: it
    atomically returns the internal session id already bound to a
    submission, or binds a freshly minted one. Because binding happens
    under an exclusive lock, a double-submit / reload / parallel tab can
    never create two paid sessions for one submission."""

    def __init__(self, root: Path) -> None:
        self.dir = root / "identities"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dir.chmod(0o700)          # owner-only, never HTTP-served
        self._lock = threading.Lock()
        self._flock_path = self.dir / ".lock"
        salt_path = self.dir / "salt"
        if not salt_path.exists():
            salt_path.write_text(secrets.token_hex(16),
                                 encoding="utf-8")
            salt_path.chmod(0o600)
        self.salt = salt_path.read_text(encoding="utf-8").strip()

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def peek(self, prolific_pid: str, study_id: str,
             session_id: str) -> str | None:
        """READ-ONLY: the internal session already bound to this
        submission, or None. Binds nothing, so a capacity check can
        run before any identity record is created. Fails closed on an
        unreadable binding exactly like :meth:`resolve`."""
        key = submission_key(prolific_pid, study_id, session_id,
                             self.salt)
        path = self._path(key)
        with self._lock, _FileLock(self._flock_path):
            if not path.exists():
                return None
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "unreadable identity binding; refusing to "
                    "rebind this submission") from exc
            existing = str(rec.get("internal_session") or "")
            if not existing:
                raise RuntimeError(
                    "identity binding has no internal session; "
                    "refusing to rebind this submission")
            return existing

    def resolve(self, prolific_pid: str, study_id: str,
                session_id: str, mint_sid: Any,
                extra: dict[str, Any] | None = None,
                ) -> tuple[str, bool]:
        """Return ``(internal_session_id, created)``.

        ``created`` is False when this submission already had a session
        (a resume), so the caller must NOT consume another admission and
        must NOT start a new paid session."""
        key = submission_key(prolific_pid, study_id, session_id,
                             self.salt)
        path = self._path(key)
        with self._lock, _FileLock(self._flock_path):
            if path.exists():
                # FAIL CLOSED: an unreadable binding must NOT silently
                # rebind the submission to a second paid session.
                try:
                    rec = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        "unreadable identity binding; refusing to "
                        "rebind this submission") from exc
                existing = str(rec.get("internal_session") or "")
                if not existing:
                    raise RuntimeError(
                        "identity binding has no internal session; "
                        "refusing to rebind this submission")
                return existing, False
            sid = str(mint_sid())
            record = {
                "internal_session": sid,
                "prolific_pid": prolific_pid.strip(),
                "prolific_study_id": study_id.strip(),
                "prolific_session_id": session_id.strip(),
                **(extra or {}),
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False,
                                      indent=2) + "\n",
                           encoding="utf-8")
            tmp.chmod(0o600)
            tmp.replace(path)          # atomic bind
            return sid, True

    def rebind(self, prolific_pid: str, study_id: str,
               session_id: str, mint_sid: Any,
               reason: str) -> str:
        """Release a binding whose internal session can no longer be
        continued and bind a fresh one, PRESERVING the previous session
        ids in the record. Used only when a bound session cannot be
        resumed (e.g. the server restarted), so a real participant is
        never permanently dead-ended."""
        key = submission_key(prolific_pid, study_id, session_id,
                             self.salt)
        path = self._path(key)
        with self._lock, _FileLock(self._flock_path):
            record: dict[str, Any] = {}
            if path.exists():
                try:
                    record = json.loads(
                        path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    record = {}
            previous = list(record.get("previous_sessions") or [])
            old_sid = str(record.get("internal_session") or "")
            if old_sid:
                previous.append({"session": old_sid,
                                 "released_reason": reason})
            sid = str(mint_sid())
            record.update({
                "internal_session": sid,
                "prolific_pid": prolific_pid.strip(),
                "prolific_study_id": study_id.strip(),
                "prolific_session_id": session_id.strip(),
                "previous_sessions": previous,
            })
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False,
                                      indent=2) + "\n",
                           encoding="utf-8")
            tmp.chmod(0o600)
            tmp.replace(path)
            return sid

    def counts(self) -> dict[str, int]:
        """Identifier-free operational counts."""
        return {"bound_submissions": len(list(self.dir.glob("*.json")))}


def completion_checks(session_dir: Path, main_target: int,
                      ) -> dict[str, Any]:
    """Evidence that a session is genuinely complete. Every check must
    pass BEFORE a completion record is written and BEFORE any completion
    redirect is released."""
    meta_path = session_dir / "session.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    survey = session_dir / "survey.json"
    manifest = session_dir / "replay_manifest.json"
    displayed = int(meta.get("main_update_count") or 0)
    recording_ok = False
    recording_verified = False
    if manifest.is_file():
        try:
            man = json.loads(manifest.read_text(encoding="utf-8"))
            video = man.get("video") or {}
            segs = video.get("segments") or []
            recording_ok = bool(segs)
            # a truncated / unplayable upload must not count as a
            # complete recording: the finalizer's own verification
            # signals are authoritative
            recording_verified = bool(
                segs and video.get("playback_verified") is not False
                and video.get("no_audio_verified") is not False
                and all(sg.get("bytes", 1) for sg in segs
                        if isinstance(sg, dict)))
        except (OSError, json.JSONDecodeError):
            recording_ok = False
    checks = {
        "survey_present": survey.is_file(),
        "replay_manifest_present": manifest.is_file(),
        "recording_present": recording_ok,
        "recording_verified": recording_verified,
        "formal_updates_displayed": displayed,
        "formal_updates_required": int(main_target),
        "formal_updates_complete": displayed >= int(main_target),
        "not_withdrawn": not meta.get("withdrawn_at"),
    }
    checks["complete"] = bool(
        checks["survey_present"] and checks["replay_manifest_present"]
        and checks["recording_present"]
        and checks["recording_verified"]
        and checks["formal_updates_complete"]
        and checks["not_withdrawn"])
    return checks
