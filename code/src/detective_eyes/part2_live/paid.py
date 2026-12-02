"""Guarded real-Gemini provider bundle for the Part II live server.

This is the ONLY place the Part II server is allowed to reach a paid
endpoint, and it reuses the audited Study-1 paid infrastructure rather
than adding a new adapter:

* ``CostLedger`` / ``GuardedProvider`` / ``BudgetExceededError`` /
  ``ModelIdentityError`` from :mod:`detective_eyes.opening_compare`;
* ``ModelAwareGeminiProvider`` + ``PRICE_PER_M`` from
  :mod:`detective_eyes.story_harness.models`.

Every paid role (scan, chooser, writer/opening/state) is wrapped in a
``GuardedProvider`` — so every attempt, including pipeline retries and
transport failures, is budget-checked BEFORE it begins and ledgered
AFTER — and then in a :class:`SerializedGuardedProvider`, which runs the
whole check→call→record sequence under one server-wide lock so the
single shared ``CostLedger`` is safe under the threading HTTP server and
at most one paid call is ever in flight (one active paid session).

The frozen model allocation matches
:data:`detective_eyes.part2_live.session.FROZEN_PAID_MODELS`
(scan/chooser ``gemini-3.5-flash-lite``; writer/opening/state
``gemini-3.6-flash``; ``minimal`` reasoning). The API key is read from
the environment only at call time inside ``ModelAwareGeminiProvider`` and
is never stored on, logged by, or returned from any object here.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Protocol, cast

from detective_eyes.opening_compare import (
    BudgetExceededError,
    CostLedger,
    GuardedProvider,
)
from detective_eyes.part2_live.fakes import Part2FakeScanProvider
from detective_eyes.part2_live.session import FROZEN_PAID_MODELS
from detective_eyes.policy_g2 import PolicyG2FakeProvider
from detective_eyes.providers.base import RetryableProviderError
from detective_eyes.story_harness.models import (
    PRICE_PER_M,
    ModelAwareGeminiProvider,
)

# ── frozen model allocation (single source of truth) ────────────────
SCAN_MODEL: str = FROZEN_PAID_MODELS["scan"]
CHOOSER_MODEL: str = FROZEN_PAID_MODELS["chooser"]
WRITER_MODEL: str = FROZEN_PAID_MODELS["writer_opening_state"]
REASONING: str = FROZEN_PAID_MODELS["reasoning"]

# ── conservative per-call worst-case charges ────────────────────────
# The amount RESERVED by CostLedger.check_before before every paid
# attempt. Chosen far above measured maxima (writer ~$0.006, chooser
# ~$0.0003, scan ~$0.002 in prior paid runs) so the ceiling is a genuine
# hard stop, never a tight estimate that could be overshot.
SCAN_CALL_MAX_USD = 0.02
CHOOSER_CALL_MAX_USD = 0.002
WRITER_CALL_MAX_USD = 0.055

DEFAULT_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai")
DEFAULT_KEY_ENV = "GEMINI_API_KEY"
DEFAULT_MAX_PAID_SESSIONS = 3


class SessionAdmission(Protocol):
    """Admits (or refuses) a session's paid participation.

    ``admit`` MUST be idempotent for an already-admitted session id so a
    refresh/resume never consumes another admission, and it MUST refuse
    before any provider is constructed or any paid call is made."""

    max_sessions: int

    def admit(self, sid: str) -> bool: ...

    def note_completion(self, sid: str) -> None: ...

    def note_terminal(self, sid: str) -> None: ...

    def snapshot(self) -> dict[str, Any] | None: ...


class ProviderBundle(Protocol):
    """The three provider roles a Part II session needs, plus the
    shared cost ledger and the session-admission controller."""

    kind: str
    ledger: CostLedger | None
    controller: SessionAdmission

    def scan_provider(self) -> Any: ...

    def writer_provider(self) -> Any: ...

    def chooser_provider(self) -> Any: ...


class SerializedGuardedProvider:
    """Wrap a :class:`GuardedProvider` so its budget check, network
    call, and ledger write happen atomically under a server-wide lock.

    This gives two properties the threading HTTP server needs and the
    batch scripts got for free by being single-threaded: the one shared
    ``CostLedger`` is only ever touched by one thread at a time (safe),
    and at most one paid call is in flight across all sessions (single
    active paid session)."""

    def __init__(self, guarded: GuardedProvider,
                 call_lock: threading.Lock) -> None:
        self._guarded = guarded
        self._call_lock = call_lock
        self.name: str = guarded.name

    def generate(self, request: Any) -> Any:
        with self._call_lock:
            return self._guarded.generate(request)


class LockedLedger:
    """Thread-safe proxy around the shared :class:`CostLedger` for the
    bounded-concurrency pool: every ledger METHOD runs atomically under
    one shared re-entrant lock, while the network call itself happens
    BETWEEN method calls, outside the lock. Accounting semantics are
    unchanged — this adds mutual exclusion only."""

    def __init__(self, inner: CostLedger,
                 lock: threading.RLock) -> None:
        self._inner = inner
        self._lock = lock

    def check_before(self, label: str, call_max_usd: float) -> None:
        with self._lock:
            self._inner.check_before(label, call_max_usd)

    def record(self, *a: Any, **k: Any) -> float:
        with self._lock:
            return self._inner.record(*a, **k)

    def record_flat(self, *a: Any, **k: Any) -> float:
        with self._lock:
            return self._inner.record_flat(*a, **k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class BudgetReservations:
    """Atomic reservation/settlement so CONCURRENT paid calls can never
    collectively overshoot the ceiling.

    Before a network call begins, a conservative projected amount is
    reserved under the SAME lock the ledger uses: the call is refused
    when settled spend + outstanding reservations + this reservation
    would exceed the ceiling. The network request runs OUTSIDE the
    lock; the reservation is settled afterwards against the ledger's
    actual recorded charge (success, failed-attempt flat charge, and
    missing-usage flat charge all follow the existing ledger policy).

    Outstanding reservations are PERSISTED atomically: a crash never
    silently erases one and re-arms the budget — they keep counting
    until an EXPLICIT, audited operator recovery
    (``part2_field_ops.py recover-reservations``). An unreadable state
    file fails closed."""

    def __init__(self, path: Path, lock: threading.RLock,
                 ledger: Any) -> None:
        self.path = path
        self.audit_path = path.with_name("reservations_audit.jsonl")
        self._lock = lock
        self._ledger = ledger
        self._outstanding: dict[str, float] = {}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self._outstanding = {
                    str(k): float(v) for k, v in raw.items()}
            except (OSError, json.JSONDecodeError,
                    TypeError, ValueError) as exc:
                raise SystemExit(
                    f"REFUSING: budget reservation state {path} "
                    f"exists but is unreadable ({exc}); refusing to "
                    "start rather than silently re-arm the budget"
                ) from exc

    def _persist(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._outstanding, sort_keys=True)
                       + "\n", encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(self.path)

    def outstanding_usd(self) -> float:
        with self._lock:
            return sum(self._outstanding.values())

    def reserve(self, rid: str, amount_usd: float) -> bool:
        with self._lock:
            projected = (float(self._ledger.spent_usd)
                         + sum(self._outstanding.values())
                         + amount_usd)
            if projected > float(self._ledger.ceiling_usd):
                return False
            self._outstanding[rid] = amount_usd
            self._persist()
            return True

    def settle(self, rid: str) -> None:
        with self._lock:
            if self._outstanding.pop(rid, None) is not None:
                self._persist()

    def recover_all(self, operator_note: str) -> dict[str, Any]:
        """EXPLICIT, audited recovery of crash-orphaned reservations."""
        with self._lock:
            recovered = dict(self._outstanding)
            with open(self.audit_path, "a", encoding="utf-8") as fh:
                for rid, amt in sorted(recovered.items()):
                    fh.write(json.dumps({
                        "t_epoch": round(time.time(), 3),
                        "op": "reservation_recovered", "rid": rid,
                        "amount_usd": amt,
                        "operator_note": operator_note}) + "\n")
            self.audit_path.chmod(0o600)
            self._outstanding = {}
            self._persist()
            return {"recovered": len(recovered),
                    "released_usd": round(sum(recovered.values()), 6)}


class RateLimitExhausted(RuntimeError):
    """A verified 429/503 persisted through the bounded retries. The
    caller marks ONLY that participant as a technical failure; no
    fallback output is ever invented."""

    def __init__(self, status: str, attempts: int,
                 detail: str) -> None:
        super().__init__(
            f"rate limit ({status}) persisted after {attempts} "
            f"bounded retries: {detail[:160]}")
        self.status = status
        self.attempts = attempts


#: per-request-thread call context: session attribution for pool
#: metrics + backoff bookkeeping the server folds into the session's
#: pause accounting (a verified API backoff is a documented
#: system-side pause, excluded from the exploration ceiling)
_CALL_CTX = threading.local()


def set_call_session(sid: str) -> None:
    _CALL_CTX.sid = sid
    _CALL_CTX.backoff_intended_ms = 0.0
    _CALL_CTX.backoff_actual_ms = 0.0


def consume_backoff_ms() -> tuple[float, float]:
    """(intended_ms, actual_ms) accumulated since set_call_session."""
    intended = float(getattr(_CALL_CTX, "backoff_intended_ms", 0.0))
    actual = float(getattr(_CALL_CTX, "backoff_actual_ms", 0.0))
    _CALL_CTX.backoff_intended_ms = 0.0
    _CALL_CTX.backoff_actual_ms = 0.0
    return intended, actual


class PooledGuardedProvider:
    """Bounded cross-session parallelism for guarded paid calls.

    * a shared semaphore caps TOTAL in-flight paid calls at the active
      pool size (per-session pipelines are already sequential under
      the session lock, so no participant can monopolize the pool);
    * scan → chooser → writer/state ordering inside one participant is
      untouched — this wrapper changes WHO may call concurrently, not
      any call order;
    * every attempt is budget-reserved atomically before the network
      request and settled afterwards; the inner ``GuardedProvider``
      still performs its own per-attempt check + ledger record, so
      raw-attempt preservation, conservative failure charges, and
      model-identity verification are unchanged;
    * verified 429/503 responses get at most TWO recorded retries with
      bounded exponential backoff + jitter (each failed attempt is
      ledgered per existing policy); exhaustion raises
      :class:`RateLimitExhausted` — never invented output."""

    MAX_RETRIES = 2
    BASE_DELAY_S = 1.5
    MAX_DELAY_S = 8.0

    def __init__(self, guarded: GuardedProvider,
                 semaphore: threading.Semaphore,
                 reservations: BudgetReservations,
                 call_max_usd: float, model: str,
                 rates: dict[str, tuple[float, float]],
                 metrics_path: Path, retry_path: Path,
                 inflight: dict[str, int],
                 inflight_lock: threading.Lock) -> None:
        self._guarded = guarded
        self._sem = semaphore
        self._res = reservations
        self._call_max = call_max_usd
        self._model = model
        self._rates = rates
        self._metrics_path = metrics_path
        self._retry_path = retry_path
        self._inflight = inflight
        self._inflight_lock = inflight_lock
        self.name: str = guarded.name

    def _jsonl(self, path: Path, row: dict[str, Any]) -> None:
        with self._inflight_lock:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            path.chmod(0o600)

    @staticmethod
    def _retry_status(exc: Exception) -> str | None:
        msg = str(exc)
        if "HTTP 429" in msg:
            return "429"
        if "HTTP 503" in msg:
            return "503"
        return None

    def generate(self, request: Any) -> Any:
        q0 = time.monotonic()
        with self._sem:
            queue_ms = round((time.monotonic() - q0) * 1000, 1)
            with self._inflight_lock:
                self._inflight["now"] += 1
                self._inflight["peak"] = max(self._inflight["peak"],
                                             self._inflight["now"])
                in_flight = self._inflight["now"]
            try:
                return self._attempts(request, queue_ms, in_flight)
            finally:
                with self._inflight_lock:
                    self._inflight["now"] -= 1

    def _attempts(self, request: Any, queue_ms: float,
                  in_flight: int) -> Any:
        sid = str(getattr(_CALL_CTX, "sid", "") or "")
        for attempt in range(1 + self.MAX_RETRIES):
            rid = uuid.uuid4().hex
            if not self._res.reserve(rid, self._call_max):
                raise BudgetExceededError(
                    f"refusing call on {self._model}: settled spend "
                    "plus outstanding concurrent reservations would "
                    "exceed the ceiling")
            t0 = time.monotonic()
            try:
                result = self._guarded.generate(request)
            except RetryableProviderError as exc:
                self._res.settle(rid)
                status = self._retry_status(exc)
                if status is None:
                    raise
                if attempt >= self.MAX_RETRIES:
                    raise RateLimitExhausted(
                        status, attempt, str(exc)) from exc
                delay = min(self.MAX_DELAY_S,
                            self.BASE_DELAY_S * (2 ** attempt)
                            + random.uniform(0.0, 0.5))
                s0 = time.monotonic()
                time.sleep(delay)
                actual = time.monotonic() - s0
                _CALL_CTX.backoff_intended_ms = float(getattr(
                    _CALL_CTX, "backoff_intended_ms", 0.0)) \
                    + delay * 1000
                _CALL_CTX.backoff_actual_ms = float(getattr(
                    _CALL_CTX, "backoff_actual_ms", 0.0)) \
                    + actual * 1000
                self._jsonl(self._retry_path, {
                    "t_epoch": round(time.time(), 3),
                    "session": sid, "model": self._model,
                    "status": status, "attempt": attempt + 1,
                    "intended_delay_ms": round(delay * 1000, 1),
                    "actual_delay_ms": round(actual * 1000, 1)})
                continue
            except Exception:
                self._res.settle(rid)
                raise
            self._res.settle(rid)
            call_ms = round((time.monotonic() - t0) * 1000, 1)
            rate_in, rate_out = self._rates.get(self._model,
                                                (0.0, 0.0))
            pt = int(result.prompt_tokens or 0)
            ct = int(result.completion_tokens or 0)
            rt = int(result.reasoning_tokens or 0)
            self._jsonl(self._metrics_path, {
                "t_epoch": round(time.time(), 3), "session": sid,
                "model": self._model, "queue_wait_ms": queue_ms,
                "call_ms": call_ms, "in_flight": in_flight,
                "prompt_tokens": pt, "completion_tokens": ct,
                "reasoning_tokens": rt,
                "cost_est_usd": round(pt / 1e6 * rate_in
                                      + ct / 1e6 * rate_out, 6),
                "retries": attempt})
            return result
        raise AssertionError("unreachable")


class _PermissiveAdmission:
    """Fake-provider admission: unlimited, no ledger snapshot."""

    max_sessions = 0

    def admit(self, sid: str) -> bool:
        return True

    def note_completion(self, sid: str) -> None:
        return None

    def note_terminal(self, sid: str) -> None:
        return None

    def snapshot(self) -> dict[str, Any] | None:
        return None


class PaidController:
    """Server-level paid-session admission + budget snapshot.

    Enforces an explicit ``max_sessions`` START limit that is refused
    WITHOUT making any call, and persists the started-session count next
    to the ledger so a server restart reloads it and never re-arms the
    limit (mirroring how the ``CostLedger`` reloads prior spend)."""

    def __init__(self, ledger: CostLedger | LockedLedger,
                 call_lock: threading.Lock,
                 max_sessions: int, count_path: Path) -> None:
        self.ledger = ledger
        self.call_lock = call_lock
        self.max_sessions = max_sessions
        self.count_path = count_path
        self._lock = threading.Lock()
        self._admitted: set[str] = set()
        #: the admitted session ids are persisted next to the count, so
        #: a RESUME after a restart is still idempotent and never
        #: consumes another admission
        self._ids_path = count_path.with_name(
            count_path.name + "_ids.json")
        self._started = 0
        if self._ids_path.exists():
            try:
                ids = json.loads(
                    self._ids_path.read_text(encoding="utf-8"))
                self._admitted = set(ids.get("admitted") or [])
                self._started = len(self._admitted)
            except (OSError, json.JSONDecodeError, TypeError):
                self._admitted = set()
        if count_path.exists():
            # the count file remains authoritative for the ceiling: an
            # unreadable/absent id list must never LOWER it
            with contextlib.suppress(ValueError, OSError):
                self._started = max(self._started, int(
                    count_path.read_text(encoding="utf-8").strip()
                    or "0"))

    def _persist(self) -> None:
        tmp = self.count_path.with_suffix(".tmp")
        tmp.write_text(str(self._started) + "\n", encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(self.count_path)          # atomic
        itmp = self._ids_path.with_suffix(".tmp")
        itmp.write_text(json.dumps(
            {"admitted": sorted(self._admitted)}) + "\n",
            encoding="utf-8")
        itmp.chmod(0o600)
        itmp.replace(self._ids_path)          # atomic

    def admit(self, sid: str) -> bool:
        with self._lock:
            if sid in self._admitted:
                return True
            if self._started >= self.max_sessions:
                return False
            self._admitted.add(sid)
            self._started += 1
            self._persist()
            return True

    def note_completion(self, sid: str) -> None:
        return None          # a hard START cap ignores completions

    def note_terminal(self, sid: str) -> None:
        return None          # a start is consumed regardless of outcome

    def snapshot(self) -> dict[str, Any] | None:
        # spent_usd / calls are read without the call lock (GIL-atomic);
        # the AUTHORITATIVE pre-call check runs inside every guarded
        # call via CostLedger.check_before under the call lock.
        spent = float(self.ledger.spent_usd)
        ceiling = float(self.ledger.ceiling_usd)
        return {
            "provider_kind": "paid",
            "spent_usd": round(spent, 6),
            "ceiling_usd": round(ceiling, 6),
            "remaining_usd": round(max(0.0, ceiling - spent), 6),
            "calls": int(self.ledger.calls),
            "sessions_started": self._started,
            "max_sessions": self.max_sessions,
        }


#: Conservative default ceiling on how many field sessions may START
#: (completions plus replacements for returns/withdrawals/failures).
#: It exists only so abnormal traffic cannot create unlimited paid
#: sessions — the real target is ``max_completed``.
DEFAULT_FIELD_MAX_STARTED = 24


class FieldAdmission:
    """Completion-target admission for the Prolific soft launch.

    A rigid start cap would let a returned, withdrawn, or technically
    failed session permanently consume one of the six places, so
    admission is governed by **valid completions**: new sessions are
    admitted while ``completed < max_completed``. Two conservative
    bounds keep abnormal traffic finite — ``max_started`` (starts
    including replacements) and the shared ``CostLedger`` ceiling.

    ``admit`` is idempotent for an already-admitted session id, so a
    refresh/resume (and a sticky Prolific submission resolving to its
    existing session) never consumes another place, and an already
    running session can still finish after the target is reached.
    All state is persisted so a restart never re-arms either bound."""

    def __init__(self, ledger: CostLedger | LockedLedger,
                 call_lock: threading.Lock,
                 max_completed: int, max_started: int,
                 state_path: Path) -> None:
        self.ledger = ledger
        self.call_lock = call_lock
        self.max_completed = max_completed
        self.max_started = max_started
        #: satisfies the SessionAdmission protocol; the START ceiling is
        #: the conservative bound, not the participation target
        self.max_sessions = max_started
        self.state_path = state_path
        self._lock = threading.Lock()
        self._started: set[str] = set()
        self._completed: set[str] = set()
        self._terminal: set[str] = set()
        if state_path.exists():
            try:
                st = json.loads(state_path.read_text(encoding="utf-8"))
                self._started = set(st.get("started") or [])
                self._completed = set(st.get("completed") or [])
                self._terminal = set(st.get("terminal") or [])
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                # FAIL CLOSED: silently re-arming the completion target
                # and the start ceiling would let abnormal traffic buy
                # unlimited paid sessions after one corrupt write.
                raise SystemExit(
                    f"REFUSING: field admission state {state_path} "
                    f"exists but is unreadable ({exc}); refusing to "
                    "start rather than silently re-arm the completion "
                    "target and start ceiling") from exc

    def _persist(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "started": sorted(self._started),
            "completed": sorted(self._completed),
            "terminal": sorted(self._terminal),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(self.state_path)      # atomic

    def admit(self, sid: str) -> bool:
        with self._lock:
            if sid in self._started:
                return True               # resume/refresh: no new place
            if len(self._completed) >= self.max_completed:
                return False              # target reached, before any call
            if len(self._started) >= self.max_started:
                return False              # conservative start ceiling
            self._started.add(sid)
            self._persist()
            return True

    def note_completion(self, sid: str) -> None:
        with self._lock:
            if sid in self._completed:
                return                    # idempotent
            self._completed.add(sid)
            self._terminal.discard(sid)
            self._persist()

    def note_terminal(self, sid: str) -> None:
        """A withdrawal or technical failure. It never consumes a
        completion place — only the conservative start ceiling."""
        with self._lock:
            if sid in self._completed or sid in self._terminal:
                return
            self._terminal.add(sid)
            self._persist()

    def snapshot(self) -> dict[str, Any] | None:
        spent = float(self.ledger.spent_usd)
        ceiling = float(self.ledger.ceiling_usd)
        with self._lock:
            started = len(self._started)
            completed = len(self._completed)
            terminal = len(self._terminal)
        return {
            "provider_kind": "paid",
            "mode": "field",
            "spent_usd": round(spent, 6),
            "ceiling_usd": round(ceiling, 6),
            "remaining_usd": round(max(0.0, ceiling - spent), 6),
            "calls": int(self.ledger.calls),
            "sessions_started": started,
            "sessions_completed": completed,
            "sessions_terminal": terminal,
            "sessions_in_progress": max(
                0, started - completed - terminal),
            "max_completed": self.max_completed,
            "max_started": self.max_started,
            "admitting": (completed < self.max_completed
                          and started < self.max_started),
        }


class FakeProviderBundle:
    """Deterministic offline bundle (unchanged prototype behaviour)."""

    kind = "fake"

    def __init__(self) -> None:
        self.ledger: CostLedger | None = None
        self.controller: SessionAdmission = _PermissiveAdmission()
        self._scan = Part2FakeScanProvider()

    def scan_provider(self) -> Any:
        return self._scan

    def writer_provider(self) -> Any:
        # fresh per lane, matching the prior direct construction so fake
        # sessions stay byte-identical
        return PolicyG2FakeProvider()

    def chooser_provider(self) -> Any:
        return PolicyG2FakeProvider()


class PaidProviderBundle:
    """Real-Gemini bundle: one pooled guarded provider per role,
    SHARED across the calibration and formal lanes and across all
    admitted sessions. ``max_active=1`` (default) keeps the validated
    fully-serialized behavior (a 1-permit semaphore); the bounded
    field configuration may run up to 3 cross-session calls in flight
    while each participant's own pipeline stays sequential."""

    kind = "paid"

    def __init__(self, ledger: CostLedger,
                 ledger_lock: threading.RLock,
                 controller: SessionAdmission, base_url: str,
                 key_env: str, *, max_active: int = 1,
                 reservations: BudgetReservations | None = None,
                 pool_dir: Path | None = None) -> None:
        locked = LockedLedger(ledger, ledger_lock)
        self.ledger: Any = locked
        self.controller: SessionAdmission = controller
        pool_dir = pool_dir or Path(".")
        self.reservations = reservations or BudgetReservations(
            pool_dir / "budget_reservations.json", ledger_lock,
            locked)
        self._sem = threading.Semaphore(max(1, int(max_active)))
        self._inflight = {"now": 0, "peak": 0}
        self._inflight_lock = threading.Lock()
        metrics = pool_dir / "provider_pool_metrics.jsonl"
        retries = pool_dir / "provider_retry_events.jsonl"
        rates = {
            WRITER_MODEL: PRICE_PER_M[WRITER_MODEL],
            CHOOSER_MODEL: PRICE_PER_M[CHOOSER_MODEL],
            SCAN_MODEL: PRICE_PER_M[SCAN_MODEL],
        }

        def _pooled(model: str, timeout_s: float,
                    call_max: float) -> PooledGuardedProvider:
            return PooledGuardedProvider(
                GuardedProvider(
                    ModelAwareGeminiProvider(
                        model_id=model, base_url=base_url,
                        api_key_env=key_env, timeout_s=timeout_s,
                        max_retries=0, reasoning=REASONING),
                    # the locked proxy is attribute-compatible with
                    # CostLedger; the cast is type-only
                    model, cast(CostLedger, locked), call_max),
                self._sem, self.reservations, call_max, model,
                rates, metrics, retries, self._inflight,
                self._inflight_lock)

        self._scan = _pooled(SCAN_MODEL, 90.0, SCAN_CALL_MAX_USD)
        self._writer = _pooled(WRITER_MODEL, 120.0,
                               WRITER_CALL_MAX_USD)
        self._chooser = _pooled(CHOOSER_MODEL, 60.0,
                                CHOOSER_CALL_MAX_USD)

    def scan_provider(self) -> Any:
        return self._scan

    def writer_provider(self) -> Any:
        return self._writer

    def chooser_provider(self) -> Any:
        return self._chooser


def build_provider_bundle(
        provider: str, confirm_paid: bool,
        max_cost_usd: float | None, env: dict[str, str],
        ledger_path: Path, *, base_url: str | None = None,
        key_env: str = DEFAULT_KEY_ENV,
        max_sessions: int = DEFAULT_MAX_PAID_SESSIONS,
        preview: bool = False, field: bool = False,
        max_completed: int | None = None,
        max_started: int = DEFAULT_FIELD_MAX_STARTED,
        max_active: int = 1,
        ) -> ProviderBundle:
    """Single paid gate. ``--provider fake`` returns the deterministic
    bundle. ``--provider gemini`` requires ALL of: ``ALLOW_PAID_API=1``
    in the process environment, ``--confirm-paid``, ``--max-cost-usd>0``,
    and EITHER researcher-preview mode (``preview``) OR production field
    mode (``field``); otherwise it raises ``SystemExit`` and NO provider
    is constructed and NO network call is made.

    Preview/coauthor lanes use a hard START cap (``max_sessions``);
    field mode uses :class:`FieldAdmission` (completion target plus a
    conservative start/replacement ceiling)."""
    if provider == "fake":
        return FakeProviderBundle()
    if provider != "gemini":
        raise SystemExit(f"unknown provider {provider!r}")
    if env.get("ALLOW_PAID_API") != "1":
        raise SystemExit(
            "REFUSING: --provider gemini requires ALLOW_PAID_API=1 in "
            "the environment (paid gate 1 of 4)")
    if not confirm_paid:
        raise SystemExit(
            "REFUSING: --provider gemini requires --confirm-paid "
            "(paid gate 2 of 4)")
    if (not max_cost_usd or max_cost_usd <= 0
            or not math.isfinite(float(max_cost_usd))):
        raise SystemExit(
            "REFUSING: --provider gemini requires a positive FINITE "
            "--max-cost-usd (paid gate 3 of 4)")
    if preview and field:
        raise SystemExit(
            "REFUSING: --preview and --field are mutually exclusive "
            "modes")
    if not preview and not field:
        raise SystemExit(
            "REFUSING: --provider gemini requires --preview "
            "(researcher-preview mode) or --field (production field "
            "mode) (paid gate 4 of 4)")
    if field and not (max_completed and max_completed > 0):
        raise SystemExit(
            "REFUSING: --field requires an explicit positive "
            "--max-completed-sessions target")
    ledger_lock = threading.RLock()
    ledger = CostLedger(
        ceiling_usd=float(max_cost_usd),
        rates_per_m={
            WRITER_MODEL: PRICE_PER_M[WRITER_MODEL],
            CHOOSER_MODEL: PRICE_PER_M[CHOOSER_MODEL],
            SCAN_MODEL: PRICE_PER_M[SCAN_MODEL],
        },
        path=ledger_path)
    locked = LockedLedger(ledger, ledger_lock)
    controller: SessionAdmission
    if field:
        controller = FieldAdmission(
            locked, threading.Lock(), int(max_completed or 0),
            max_started,
            ledger_path.with_name("field_admission.json"))
    else:
        controller = PaidController(
            locked, threading.Lock(), max_sessions,
            ledger_path.with_name("paid_sessions_started"))
    reservations = BudgetReservations(
        ledger_path.with_name("budget_reservations.json"),
        ledger_lock, locked)
    return PaidProviderBundle(
        ledger, ledger_lock, controller,
        base_url or DEFAULT_BASE_URL, key_env,
        max_active=max(1, int(max_active)),
        reservations=reservations,
        pool_dir=ledger_path.parent)
