"""Persistent, atomic BOUNDED ACTIVE-SESSION POOL for the Part II
live lane.

Incident basis (failed field soft launch, root
``runs/part2_prolific_softlaunch_n6_v2``, preserved read-only):
uncontrolled concurrent admission over a fully serialized paid
pipeline multiplied per-round server time from the single-user
~5-10 s to ~18-40 s (queueing, not model latency), five of six
sessions hit the 180 s formal-exploration ceiling before 15 displays,
and none produced a valid completion.

Correction, generalized after the validated one-participant lease: at
most ``max_active`` participants (default **1** — the validated
behavior; the bounded field configuration permits at most **3**) may
hold active generation slots at a time. The pool is

* checked and acquired BEFORE an over-capacity participant creates a
  session, binds a recruitment identity, consumes an admission place,
  stores a frame, invokes any model, or incurs any cost;
* persisted to disk (``active_lease.json`` under the run root) so
  every holder survives a server restart;
* guarded by an OS-level exclusive file lock (``flock``) around every
  read-modify-write, so simultaneous requests — including from
  different processes — can never exceed the bound;
* per-holder: each active participant has an independent persistent
  heartbeat and lifecycle, and completion / withdrawal / technical
  failure releases ONLY that participant's slot;
* released ONLY after a DURABLE terminal record exists: a validated
  completion (``valid_completion`` — persisted ``completion.json`` and
  completion accounting first), a withdrawal, a technical failure
  (including a persisted completion-integrity failure), the
  preview-only end of a fake-provider QA flow
  (``preview_flow_finished``), or an explicit, locally audited
  stale-session recovery that targets ONE named holder, REFUSES while
  that holder's heartbeat is recent, and never disturbs the other
  active participants. A stored survey is NOT itself a terminal
  event: a survey whose completion-integrity check fails must first
  persist an explicit technical-failure record, and a crash that
  leaves a survey with no terminal record HOLDS that slot at restart
  for operator recovery;
* fully audited: every acquire / release / refusal / recovery appends
  a row to ``lease_audit.jsonl``.

The pool never deletes or converts anything: an abandoned session's
data stays exactly where it was.
"""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

#: default minimum heartbeat age before stale recovery may proceed
DEFAULT_STALE_S = 180.0


class LeaseNotStale(RuntimeError):
    """Stale recovery refused: the holder heartbeated too recently."""

    def __init__(self, holder: str, age_s: float,
                 min_stale_s: float) -> None:
        super().__init__(
            f"lease holder heartbeated {age_s:.1f}s ago "
            f"(< {min_stale_s:.0f}s); refusing recovery")
        self.holder = holder
        self.age_s = age_s
        self.min_stale_s = min_stale_s


class ActiveSessionLease:
    """Bounded capacity pool, disk-backed and flock-guarded.

    ``max_active=1`` (the default) reproduces the validated
    one-participant lease exactly."""

    def __init__(self, root: Path, max_active: int = 1) -> None:
        if max_active < 1:
            raise ValueError("max_active must be >= 1")
        self.root = root
        self.max_active = int(max_active)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_path = root / "active_lease.lock"
        self.state_path = root / "active_lease.json"
        self.audit_path = root / "lease_audit.jsonl"
        self.lock_path.touch(exist_ok=True)

    # ── locked primitive I/O ────────────────────────────────────────
    @contextmanager
    def _locked(self) -> Iterator[None]:
        with open(self.lock_path, "r+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _read(self) -> dict[str, dict[str, Any]]:
        """The holders map. Transparently migrates the validated
        single-holder schema (``{"holder": sid, ...}``)."""
        try:
            data = json.loads(self.state_path.read_text(
                encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        if "holders" in data and isinstance(data["holders"], dict):
            return {str(k): dict(v)
                    for k, v in data["holders"].items()
                    if isinstance(v, dict)}
        if data.get("holder"):          # legacy single-holder schema
            return {str(data["holder"]): {
                "acquired_epoch": data.get("acquired_epoch"),
                "last_heartbeat_epoch":
                    data.get("last_heartbeat_epoch"),
            }}
        return {}

    def _write(self, holders: dict[str, dict[str, Any]]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {"max_active": self.max_active, "holders": holders},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(self.state_path)   # atomic on POSIX

    def _audit(self, record: dict[str, Any]) -> None:
        record = {"t_epoch": round(time.time(), 3), **record}
        with open(self.audit_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.audit_path.chmod(0o600)

    # ── public operations ───────────────────────────────────────────
    def holders(self) -> dict[str, dict[str, Any]]:
        with self._locked():
            return self._read()

    def holder(self) -> str | None:
        """Single-participant view: None when empty, else the first
        holder in sort order. Pool-aware callers use ``holders()``."""
        hs = self.holders()
        return sorted(hs)[0] if hs else None

    def available(self) -> bool:
        with self._locked():
            return len(self._read()) < self.max_active

    def state(self) -> dict[str, Any]:
        with self._locked():
            return {"max_active": self.max_active,
                    "holders": self._read()}

    def acquire(self, sid: str) -> bool:
        """Atomically take one slot for ``sid``.

        True when ``sid`` now holds a slot (idempotent for an existing
        holder — a refresh keeps its own slot); False when the pool is
        full of OTHER sessions, in which case NOTHING was written."""
        now = round(time.time(), 3)
        with self._locked():
            hs = self._read()
            if sid in hs:
                hs[sid]["last_heartbeat_epoch"] = now
                self._write(hs)
                return True
            if len(hs) >= self.max_active:
                return False
            self._audit({"op": "acquire", "holder": sid,
                         "active_after": len(hs) + 1,
                         "max_active": self.max_active})
            hs[sid] = {"acquired_epoch": now,
                       "last_heartbeat_epoch": now}
            self._write(hs)
            return True

    def heartbeat(self, sid: str) -> None:
        """Record ONE holder's liveness; non-holders are a no-op."""
        with self._locked():
            hs = self._read()
            if sid in hs:
                hs[sid]["last_heartbeat_epoch"] = round(
                    time.time(), 3)
                self._write(hs)

    def release(self, sid: str, reason: str) -> bool:
        """Release ONE holder's slot after a recorded terminal event;
        the other active participants are untouched. Audited."""
        with self._locked():
            hs = self._read()
            if sid not in hs:
                return False
            self._audit({"op": "release", "holder": sid,
                         "reason": reason,
                         "held_s": round(
                             time.time()
                             - float(hs[sid].get("acquired_epoch")
                                     or 0.0), 1),
                         "active_after": len(hs) - 1})
            del hs[sid]
            self._write(hs)
            return True

    def recover_stale(self, min_stale_s: float = DEFAULT_STALE_S,
                      operator_note: str = "",
                      sid: str | None = None) -> dict[str, Any]:
        """EXPLICIT, locally audited stale-session recovery of ONE
        holder.

        With several active holders the target ``sid`` MUST be named —
        recovery never guesses, and never disturbs the other
        participants. Refuses (``LeaseNotStale``) while the target's
        heartbeat is recent. The abandoned session's data is
        untouched; only that slot clears, fully audited."""
        with self._locked():
            hs = self._read()
            if not hs:
                return {"recovered": False, "reason": "lease_not_held"}
            if sid is None:
                if len(hs) > 1:
                    return {"recovered": False,
                            "reason": "multiple_holders_target_"
                                      "required",
                            "holders": sorted(hs)}
                sid = next(iter(hs))
            if sid not in hs:
                return {"recovered": False,
                        "reason": "not_a_holder", "target": sid}
            age = time.time() - float(
                hs[sid].get("last_heartbeat_epoch") or 0.0)
            if age < min_stale_s:
                self._audit({"op": "recovery_refused", "holder": sid,
                             "heartbeat_age_s": round(age, 1),
                             "min_stale_s": min_stale_s})
                raise LeaseNotStale(sid, age, min_stale_s)
            self._audit({"op": "stale_recovery", "holder": sid,
                         "heartbeat_age_s": round(age, 1),
                         "min_stale_s": min_stale_s,
                         "operator_note": operator_note,
                         "session_preserved": True,
                         "other_holders_untouched": sorted(
                             h for h in hs if h != sid)})
            del hs[sid]
            self._write(hs)
            return {"recovered": True, "previous_holder": sid,
                    "heartbeat_age_s": round(age, 1)}

    def reconcile_startup(
            self, is_terminal_on_disk: Callable[[str], bool],
            needs_attention: Callable[[str], str | None] | None = None,
    ) -> str | None:
        """Restart reconstruction, per holder: keep every live
        holder's slot exactly as persisted; release (audited) only
        holders whose OWN durable records show an explicit terminal
        state. Non-terminal holders flagged by ``needs_attention``
        (e.g. a survey with no completion or technical-failure record)
        are HELD, audited (``startup_reconcile_hold``), and reported
        so the operator knows recovery or deterministic completion
        reconciliation is required."""
        notes: list[str] = []
        with self._locked():
            hs = self._read()
            changed = False
            for cur in sorted(hs):
                if is_terminal_on_disk(cur):
                    self._audit({"op": "startup_reconcile_release",
                                 "holder": cur,
                                 "reason": "holder terminal on disk"})
                    del hs[cur]
                    changed = True
                elif needs_attention is not None:
                    note = needs_attention(cur)
                    if note:
                        self._audit({"op": "startup_reconcile_hold",
                                     "holder": cur, "reason": note})
                        notes.append(f"{cur[:8]}…: {note}")
            if changed:
                self._write(hs)
        return "; ".join(notes) if notes else None
