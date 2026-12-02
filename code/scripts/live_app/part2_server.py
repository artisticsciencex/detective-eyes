#!/usr/bin/env python3
"""Part II prototype server: in-situ live G2 exploration with
participant-selected narrative tempo. LOCAL OFFLINE PROTOTYPE —
loopback-only (hard-coded 127.0.0.1), deterministic fake providers,
draft consent, no hosting, no Prolific, no paid calls.

Serves ONLY:
  GET  /part2                       the participant page
  POST /api/part2/start             consent -> new session
  POST /api/part2/scan              one guided-scan JPEG frame (max 3)
  POST /api/part2/init              calibration opening update 1
  POST /api/part2/tick              CALIBRATION update (practice)
  POST /api/part2/pace              pace change (pre-save only)
  POST /api/part2/save_pace         lock the pace; pause -> ready
  POST /api/part2/start_main        explicit Begin: fresh 15-round lane
  POST /api/part2/main_tick         one FORMAL round (of 15)
  POST /api/part2/end               auto-end after 15 displayed rounds
  POST /api/part2/withdraw          Stop participation (withdrawal)
  POST /api/part2/survey            post-experience survey
  POST /api/part2/audio             optional voice response (webm)
  POST /api/part2/rec_chunk         chunked camera video upload
  POST /api/part2/event             display/interaction telemetry
  GET  /api/part2/resume            refresh recovery
  GET  /part2-replay, /api/part2r/* researcher-only session review

Recording (disclosed in consent): the rear-camera VIDEO (no audio)
and the exact sampled JPEG frames are RETAINED; only derived crops are
deleted after use. Session directories are owner-only (0700) and never
HTTP-exposed; audio + video + frames are associated only through the
opaque session identifier; the researcher review surface needs a
separate token.

Providers are supplied by a ProviderBundle (see part2_live/paid.py):
the default deterministic FAKE bundle, or — only when every paid gate is
satisfied — a guarded real-Gemini bundle (writer/opening/state
gemini-3.6-flash, chooser + scan gemini-3.5-flash-lite, minimal
reasoning) with a shared cost ledger, an explicit session-start limit,
and single-active-call concurrency. The API key is read only at call
time inside the guarded provider and is never stored, logged, or
returned here.

Run (fake, default):
  uv run python scripts/live_app/part2_server.py --port 8890
Run (guarded paid researcher preview) requires ALL of:
  ALLOW_PAID_API=1 uv run python scripts/live_app/part2_server.py \\
    --provider gemini --confirm-paid --max-cost-usd 1.50 --preview \\
    --max-paid-sessions 3 --port 8890 ...tokens...
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))

from detective_eyes.observe.pipeline import FrameObservation  # noqa: E402
from detective_eyes.observe.scan_llm import (  # noqa: E402
    observation_from_record,
)
from detective_eyes.opening_compare import (  # noqa: E402
    BudgetExceededError,
    ModelIdentityError,
)
from detective_eyes.part2_live import (  # noqa: E402
    PACE_LABELS,
    PART2_CONSENT_VERSION,
    TEMPO_SETTINGS_MS,
    LiveG2Session,
)
from detective_eyes.part2_live.field import (  # noqa: E402
    FieldIdentityStore,
    completion_checks,
    strip_identifiers,
    validate_prolific_identity,
)
from detective_eyes.part2_live.lease import (  # noqa: E402
    ActiveSessionLease,
)
from detective_eyes.part2_live.live_scan import (  # noqa: E402
    PREFLIGHT_VERSION,
    Part2ScanEmpty,
    Part2ScanFailed,
    frame_preflight,
    part2_scan_frame,
)
from detective_eyes.part2_live.paid import (  # noqa: E402
    DEFAULT_FIELD_MAX_STARTED,
    ProviderBundle,
    RateLimitExhausted,
    build_provider_bundle,
    consume_backoff_ms,
    set_call_session,
)
from detective_eyes.part2_live.prolific_api import (  # noqa: E402
    DEFAULT_BASE_URL as PROLIFIC_API_BASE,
)
from detective_eyes.part2_live.prolific_api import (  # noqa: E402
    DEFAULT_TOKEN_ENV as PROLIFIC_TOKEN_ENV,
)
from detective_eyes.part2_live.prolific_api import (  # noqa: E402
    ProlificClient,
    verify_submission_for_admission,
)
from detective_eyes.part2_live.recording import (  # noqa: E402
    SessionRecording,
    build_replay_manifest,
    safe_frame_name,
    sha256_bytes,
)
from detective_eyes.part2_live.session import DEFAULT_TEMPO  # noqa: E402
from detective_eyes.prompts import PromptRegistry  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
PAGE = STATIC / "part2.html"
#: Participant-surface build/implementation version, stamped into every
#: new session's metadata so the researcher replay can distinguish
#: sessions run on this build from earlier ones. Bumped when the
#: participant surface changes materially. v3 = input-usability guard
#: (per-frame preflight, one-call empty-scene contract, 422 recovery
#: with the dark-view guidance) + the calibration-only pace
#: instruction placed above the practice passage.
PART2_BUILD_VERSION = "part2-ui-v3-2026-08-03-input-usability-guard"
# opaque UUIDv4 hex — externally visible ids carry no timestamp;
# creation time is stored only in the 0600 session.json metadata
SESSION_RE = re.compile(r"[0-9a-f]{32}")
N_SCAN_FRAMES = 3
SURVEY_ITEMS = ("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8")
MAX_TEST_DELAY_MS = 15000
#: The formal main exploration is a FIXED NUMBER OF DISPLAYED
#: environment-responsive narrative rounds — not a wall-clock timer.
#: One round = capture a clue -> generate+accept a G2 update ->
#: DISPLAY it -> keep it visible for the saved pace interval.
PART2_MAIN_TARGET_UPDATES = 15
#: A conservative absolute safety ceiling after the formal start. If
#: all 15 rounds cannot be displayed before it (technical failure),
#: the session takes a clearly-labelled failure path and is NOT stored
#: as a successfully completed 15-round exploration.
PART2_MAIN_CEILING_S = 180
#: The FIXED formal guided scan after the explicit Begin (participant-
#: facing: a non-numerical filling bar, never a countdown). One scan,
#: no extension, no algorithmic gate in this GUI-first revision.
FORMAL_SCAN_MS = 8000


class _RequestHandled(Exception):
    """A complete HTTP response was already written."""


# The paid gate lives in part2_live/paid.py (build_provider_bundle).
# The participant surface shows NO preview/provider banner; provider
# provenance is exposed only on the researcher side (session metadata,
# launch manifest, ledger, researcher replay, researcher budget
# endpoint).


#: A genuine Prolific completion redirect. Anything that is not an
#: https app.prolific.com/.co completion URL carrying a real-looking
#: completion code is refused, so a placeholder can never be shipped to
#: a real participant.
PROLIFIC_COMPLETION_RE = re.compile(
    r"^https://app\.prolific\.(?:com|co)/submissions/complete"
    r"\?cc=[A-Za-z0-9_-]{4,}$")
#: Obvious placeholder markers, checked case-insensitively anywhere in
#: the supplied completion URL.
PLACEHOLDER_MARKERS = (
    "placeholder", "xxxx", "your_", "your-", "replace", "todo", "fixme",
    "example", "changeme", "<", ">", "{{", "}}", "%%",
)
#: A field session directory marker: written the first time a root is
#: used in field mode, so a restart can legitimately reuse the SAME
#: field root while a preview/coauthor root can never be reused as one.
FIELD_MARKER = "field_mode.json"


def _looks_like_placeholder(value: str) -> bool:
    low = value.lower()
    return any(m in low for m in PLACEHOLDER_MARKERS)


def resolve_field_launch(args: argparse.Namespace,
                         env: dict[str, str]) -> None:
    """PRODUCTION FIELD GATE (pure; no side effects beyond reading the
    root). Refuses to start — before any bind, provider construction, or
    paid call — unless EVERY field launch requirement is supplied. Does
    nothing when ``--field`` is absent, so preview behaviour is
    unchanged."""
    if not args.field:
        # a non-field run must not carry field-only settings silently
        if args.prolific_completion_url:
            raise SystemExit(
                "REFUSING: --prolific-completion-url requires --field")
        if args.max_completed_sessions is not None:
            raise SystemExit(
                "REFUSING: --max-completed-sessions requires --field")
        if getattr(args, "prolific_study_id", None):
            raise SystemExit(
                "REFUSING: --prolific-study-id requires --field")
        # ...and must never be pointed at a FIELD data root, which would
        # mix preview/coauthor records into real participant data
        if (Path(args.runs_dir) / FIELD_MARKER).is_file():
            raise SystemExit(
                f"REFUSING: {args.runs_dir} is a FIELD data root — a "
                "preview/coauthor run must never write into it")
        return
    if args.preview:
        raise SystemExit(
            "REFUSING: --field and --preview are mutually exclusive "
            "modes (field gate 1)")
    if env.get("ALLOW_PAID_API") != "1":
        raise SystemExit(
            "REFUSING: --field requires ALLOW_PAID_API=1 in the "
            "environment (field gate 2)")
    if args.provider != "gemini":
        raise SystemExit(
            "REFUSING: --field requires --provider gemini — a field "
            "run must never serve fake content (field gate 3)")
    if not args.confirm_paid:
        raise SystemExit(
            "REFUSING: --field requires --confirm-paid (field gate 4)")
    if (not args.max_cost_usd or args.max_cost_usd <= 0
            or not math.isfinite(float(args.max_cost_usd))):
        raise SystemExit(
            "REFUSING: --field requires a positive FINITE "
            "cumulative --max-cost-usd ceiling (field gate 5)")
    if not args.access_token:
        raise SystemExit(
            "REFUSING: --field requires a participant --access-token "
            "(field gate 6)")
    url = str(args.prolific_completion_url or "")
    if not url:
        raise SystemExit(
            "REFUSING: --field requires a genuine "
            "--prolific-completion-url (field gate 7)")
    if _looks_like_placeholder(url) \
            or not PROLIFIC_COMPLETION_RE.match(url):
        raise SystemExit(
            "REFUSING: --prolific-completion-url is not a genuine "
            "Prolific completion redirect "
            "(https://app.prolific.com/submissions/complete?cc=...) "
            "(field gate 7)")
    if not args.max_completed_sessions \
            or args.max_completed_sessions <= 0:
        raise SystemExit(
            "REFUSING: --field requires an explicit positive "
            "--max-completed-sessions target (field gate 8)")
    if args.researcher_token:
        raise SystemExit(
            "REFUSING: the public field server must NOT expose the "
            "researcher replay surface — drop --researcher-token and "
            "review offline or on a separate loopback process "
            "(field gate 9)")
    if getattr(args, "enable_test_hooks", False) \
            or getattr(args, "test_main_duration_s", None) is not None:
        raise SystemExit(
            "REFUSING: test hooks must never be enabled in field mode "
            "(field gate 10)")
    if getattr(args, "disable_capacity_lease", False):
        raise SystemExit(
            "REFUSING: the one-participant capacity lease can never "
            "be disabled in field mode (field gate 11)")
    mas = getattr(args, "max_active_sessions", None)
    if mas is None or not isinstance(mas, int) or not 1 <= mas <= 3:
        raise SystemExit(
            "REFUSING: --field requires an EXPLICIT "
            "--max-active-sessions between 1 and 3 — the bounded "
            "pool was validated only up to three simultaneous "
            "participants (field gate 12)")
    if getattr(args, "prolific_study_id", None):
        tok_env = str(getattr(args, "prolific_api_token_env", None)
                      or "PROLIFIC_API_TOKEN")
        if not env.get(tok_env):
            raise SystemExit(
                f"REFUSING: --prolific-study-id requires the "
                f"{tok_env} environment variable so live submissions "
                "can be verified; set it for this process only "
                "(field gate 13)")
    # a FRESH field root: either new, or already a field root (so a
    # restart legitimately resumes). A preview/coauthor root can never
    # be reused for field data.
    root = Path(args.runs_dir)
    if (root.exists() and any(root.iterdir())
            and not (root / FIELD_MARKER).is_file()):
        raise SystemExit(
            f"REFUSING: {args.runs_dir} already holds non-field "
            "data — --field requires a FRESH field-data root "
            "(field gate 11)")


def _ledger_provenance(ledger_path: Path,
                       kind: str) -> dict[str, Any] | None:
    """READ-ONLY provider provenance for the researcher replay: the
    frozen model allocation (requested) plus the DISTINCT reported model
    identities, call count, cost, and latency summary read from the
    shared cost ledger. ``None`` for the fake bundle. Never writes."""
    if kind != "paid":
        return None
    from detective_eyes.part2_live.paid import (
        CHOOSER_MODEL,
        REASONING,
        SCAN_MODEL,
        WRITER_MODEL,
    )
    reported: set[str] = set()
    calls = 0
    cost = 0.0
    latencies: list[float] = []
    if ledger_path.is_file():
        for line in ledger_path.read_text(
                encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            calls += 1
            cost += float(row.get("cost_usd") or 0.0)
            rep = row.get("reported_model_id")
            if rep and rep != "(no response)":
                reported.add(str(rep))
            lat = row.get("latency_ms")
            if isinstance(lat, (int, float)) and lat > 0:
                latencies.append(float(lat))
    lat_summary = None
    if latencies:
        lat_summary = {
            "count": len(latencies),
            "mean_ms": round(sum(latencies) / len(latencies), 1),
            "max_ms": round(max(latencies), 1)}
    return {
        "provider": "gemini (real, paid)",
        "requested_models": {
            "scan": SCAN_MODEL, "chooser": CHOOSER_MODEL,
            "writer_opening_state": WRITER_MODEL,
            "reasoning": REASONING},
        "reported_models": sorted(reported),
        "calls": calls,
        "spent_usd": round(cost, 6),
        "latency": lat_summary,
    }


class Part2Session:
    """Server-side session wrapper: LiveG2Session + flow state."""

    def __init__(self, sid: str, root: Path, prompts: PromptRegistry,
                 seed: int, bundle: ProviderBundle) -> None:
        self.sid = sid
        self.dir = root / sid
        self.dir.mkdir(parents=True, exist_ok=False)
        self.dir.chmod(0o700)
        self.frames_dir = self.dir / "frames"
        self.obs_dir = self.dir / "obs"
        self.audio_dir = self.dir / "audio"
        for d in (self.frames_dir, self.obs_dir, self.audio_dir):
            d.mkdir()
        self.audio_dir.chmod(0o700)
        #: the provider bundle (fake or guarded-paid) supplies the
        #: writer/opening/state + chooser for BOTH the calibration lane
        #: (here) and the formal main lane (created at Begin); for the
        #: paid bundle these are the SAME guarded providers sharing one
        #: cost ledger.
        self.bundle = bundle
        self.live = LiveG2Session(
            prompts, bundle.writer_provider(),
            bundle.chooser_provider(), self.dir, seed=seed)
        self.rec = SessionRecording(self.dir)
        self.lock = threading.Lock()          # one tick in flight
        self.io_lock = threading.Lock()       # small-file writes
        self.scan_obs: list[FrameObservation] = []
        self.prev_labels: list[str] | None = None
        self.pace = DEFAULT_TEMPO
        self.pace_saved_at: str | None = None
        #: FORMAL main exploration = a fresh G2 narrative lane started
        #: only at the explicit Begin, plus round accounting. The
        #: calibration lane is ``self.live`` (attempt-001); the formal
        #: main lane is ``self.main_live`` (main/attempt-001), so
        #: practice sentences never enter the analyzed main state.
        self.main_live: LiveG2Session | None = None
        self.main_prev_labels: list[str] | None = None
        self.main_started_epoch: float | None = None
        self.main_target = PART2_MAIN_TARGET_UPDATES
        #: rounds whose update the participant has actually SEEN
        self.main_update_count = 0
        self.calibration_update_count = 0
        self.ceiling_reached = False
        self.main_final_displayed_at: str | None = None
        #: highest formal round the client REPORTED displaying (display
        #: evidence for withdrawal reconciliation; the authoritative
        #: confirmed count remains main_update_count)
        self.main_displayed_hint = 0
        #: start of the current unusable-input interval (covered/dark
        #: camera), or None while input is usable
        self.unusable_since: float | None = None
        #: durable completion-integrity failure (also persisted in
        #: session.json as completion_integrity_failed)
        self.completion_failed = False
        #: STRICT SAVE BOUNDARY. Every calibration tick captures the
        #: epoch before it generates; Save increments it under the
        #: session lock. A tick whose epoch is stale is preserved as
        #: generated-but-UNDISPLAYED evidence and never returned for
        #: display, so no calibration passage can appear after Save.
        self.boundary_lock = threading.Lock()   # short-held only
        self.calibration_epoch = 0
        self.calibration_closed = False
        self.calibration_displayed = 0
        self.calibration_suppressed = 0
        #: FORMAL GUIDED SCAN (after the explicit Begin)
        self.formal_scan_attempt = 0
        self.formal_scan_extended = False
        self.formal_scan_frames: list[bytes] = []
        self.formal_scan_paths: list[str] = []
        self.formal_scan_started_at: str | None = None
        self.formal_begin_epoch: float | None = None
        self.low_scan_diversity = False
        self.formal_initialized = False
        self.withdrawn_at: str | None = None
        # scan|explore|ready_to_start|main_exploration|survey|
        # done|withdrawn
        self.phase = "scan"
        self.frame_i = 0
        self.audio_uploaded = False
        self.survey_done = False

    def update_meta(self, **fields: object) -> None:
        with self.io_lock:
            meta = json.loads((self.dir / "session.json").read_text(
                encoding="utf-8"))
            meta.update(fields)
            (self.dir / "session.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2)
                + "\n", encoding="utf-8")

    # ── EXACT pipeline frames are RETAINED (disclosed in consent;
    # ── needed for replay + failure analysis). Derived crops are
    # ── deleted after use — reconstructable from frame + stored boxes.
    def discard_images(self, obs: FrameObservation) -> None:
        for cand in obs.candidates:
            cand.crop.unlink(missing_ok=True)

    def cleanup_frame(self, fp: Path) -> None:
        """EXCEPTION-PATH cleanup: crops of a failed tick are
        removed; the sampled frame itself is RETAINED as evidence of
        a failed/misleading sample (scientific purpose)."""
        for crop in (self.obs_dir / "crops").glob(f"{fp.stem}_cand_*"):
            crop.unlink(missing_ok=True)

    def append_jsonl(self, name: str, record: dict[str, Any]) -> None:
        with self.io_lock, (self.dir / name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def start_image_janitor(root: Path, ttl_s: int = 900) -> None:
    """Backstop sweep for ABANDONED sessions' derived CROPS (frames
    and recordings are retained by design and disclosed in consent).
    Text records are never touched."""

    def sweep() -> None:
        while True:
            time.sleep(60)
            cutoff = time.time() - ttl_s
            for pattern in ("*/obs/crops/*",):
                for img in root.glob(pattern):
                    try:
                        if (img.is_file()
                                and img.stat().st_mtime < cutoff):
                            img.unlink(missing_ok=True)
                    except OSError:
                        pass

    threading.Thread(target=sweep, daemon=True,
                     name="part2-image-janitor").start()


def build_handler(args: argparse.Namespace,
                  bundle: ProviderBundle | None = None,
                  ) -> type[BaseHTTPRequestHandler]:
    prompts = PromptRegistry.load(REPO / "prompts", "policy-g2-live-v1")
    if bundle is None:
        # the paid gate (build_provider_bundle) raises SystemExit if any
        # required paid flag is missing, before binding or any call.
        # getattr defaults keep the fake path working for test harnesses
        # that build a minimal args namespace.
        bundle = build_provider_bundle(
            getattr(args, "provider", "fake"),
            getattr(args, "confirm_paid", False),
            getattr(args, "max_cost_usd", None),
            dict(os.environ),
            Path(args.runs_dir) / "cost_ledger.jsonl",
            max_sessions=getattr(args, "max_paid_sessions", 3),
            preview=bool(getattr(args, "preview", False)))
    # ONE scan provider instance (shared fake, or the shared guarded
    # lite provider) used for every session's guided scan + live ticks
    scan_provider = bundle.scan_provider()
    field_mode = bool(getattr(args, "field", False))
    audience = str(getattr(args, "audience", "researcher_preview"))
    completion_url = getattr(args, "prolific_completion_url", None)
    #: recruitment identifiers live ONLY here (0700), never in a session
    #: directory; created only in field mode
    identities: FieldIdentityStore | None = (
        FieldIdentityStore(Path(args.runs_dir)) if field_mode else None)
    root = Path(args.runs_dir) / "sessions"
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    start_image_janitor(root)
    sessions: dict[str, Part2Session] = {}
    sessions_lock = threading.Lock()

    def now_iso() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S")

    # ── ACTIVE-SESSION LEASE (concurrency correction) ───────────────
    # The paid generation pipeline is globally serialized, so at most
    # ONE participant may hold the API-using experience at a time
    # (failed launch evidence: concurrent admission drove per-round
    # server time to 18-40 s and five of six sessions into the 180 s
    # ceiling). The lease is disk-backed and flock-atomic; capacity is
    # checked BEFORE a second participant creates a session, binds an
    # identity, consumes a place, stores a frame, or costs anything.
    # The test-only bypass exists for multi-session harness tests and
    # is transitively impossible in field mode (test-hooks gate).
    #: bounded pool size — default 1 = the validated single-participant
    #: behavior; the field gate requires an EXPLICIT 1..3
    max_active = int(getattr(args, "max_active_sessions", None) or 1)
    lease = ActiveSessionLease(Path(args.runs_dir),
                               max_active=max_active)
    lease_gate = not bool(getattr(args, "disable_capacity_lease",
                                  False))

    def _terminal_on_disk(sid: str) -> bool:
        """Restart reconciliation: is this holder durably terminal?
        ONLY an explicit terminal record counts — a stored survey by
        itself is NOT one (the failed launch showed a survey-present
        session whose completion was refused): valid completion.json,
        persisted withdrawal, persisted main-ceiling failure, or a
        persisted completion-integrity failure."""
        d = root / sid
        if not SESSION_RE.fullmatch(sid) or not d.is_dir():
            return True
        if (d / "completion.json").exists():
            return True
        try:
            meta = json.loads((d / "session.json").read_text(
                encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (meta.get("phase") == "withdrawn"
                or bool(meta.get("ceiling_reached"))
                or bool(meta.get("completion_integrity_failed")))

    def _holder_attention(sid: str) -> str | None:
        """A crash between the survey write and the completion /
        technical-failure record leaves a survey with no terminal
        record: startup must HOLD the lease and ask for operator
        recovery, never silently release it."""
        d = root / sid
        if d.is_dir() and (d / "survey.json").exists():
            return ("survey stored but neither a completion nor a "
                    "technical-failure record exists; operator "
                    "recovery or deterministic completion "
                    "reconciliation is required")
        return None

    _attention = lease.reconcile_startup(_terminal_on_disk,
                                         _holder_attention)
    if _attention:
        print(f"[part2] capacity lease HELD at startup: {_attention}")

    _capacity_log_lock = threading.Lock()

    def _capacity_telemetry(kind: str) -> None:
        # anonymous and minimal: a timestamped kind only — never an
        # identifier, session id, address, or user agent
        with _capacity_log_lock, open(
                Path(args.runs_dir) / "capacity_checks.jsonl", "a",
                encoding="utf-8") as fh:
            fh.write(json.dumps({"t": now_iso(), "kind": kind}) + "\n")

    CAPACITY_RETRY_MS = 15000

    # ── live Prolific submission verification (final lane) ──────────
    # Active only when --prolific-study-id is configured (field mode):
    # a NEW submission is verified against the configured study BEFORE
    # any identity binding, session directory, lease, event, frame, or
    # paid call. Resume paths for existing valid sessions skip it.
    prolific_study_id = str(getattr(args, "prolific_study_id", None)
                            or "") or None
    prolific_client: ProlificClient | None = None
    if prolific_study_id:
        prolific_client = ProlificClient(
            base_url=str(getattr(args, "prolific_api_base", None)
                         or PROLIFIC_API_BASE),
            token_env=str(getattr(args, "prolific_api_token_env",
                                  None) or PROLIFIC_TOKEN_ENV))

    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def log_message(self, fmt: str, *a: object) -> None:
            pass  # nothing participant-derived reaches routine logs

        def _tok_ok(self, q: dict[str, list[str]], key: str,
                    expected: str | None) -> bool:
            if not expected:
                return key == "k"      # unset participant token: open
            return hmac.compare_digest(
                q.get(key, [""])[0], expected)

        def _participant_ok(self, q: dict[str, list[str]]) -> bool:
            return self._tok_ok(q, "k", args.access_token)

        def _researcher_ok(self, q: dict[str, list[str]]) -> bool:
            if not args.researcher_token:
                return False           # replay disabled unless minted
            return self._tok_ok(q, "rk", args.researcher_token)

        def _json(self, code: int, obj: object) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length > args.max_body_mb * 1024 * 1024:
                self._json(413, {"error": "body too large"})
                raise _RequestHandled
            return self.rfile.read(length) if length else b""

        def _session(self, q: dict[str, list[str]]) -> Part2Session:
            sid = q.get("session", [""])[0]
            if not SESSION_RE.fullmatch(sid):
                self._json(404, {"error": "unknown session"})
                raise _RequestHandled
            sess = sessions.get(sid)
            if sess is None:
                self._json(404, {"error": "unknown session"})
                raise _RequestHandled
            # holder liveness: every authenticated request from the
            # admitted participant refreshes the lease heartbeat, so
            # stale recovery can never expire an active participant
            lease.heartbeat(sid)
            # pool-call context: session attribution for provider
            # metrics + per-request backoff bookkeeping
            set_call_session(sid)
            return sess

        def _main_tick(self, sess: Part2Session,
                       q: dict[str, list[str]], now_iso: Any) -> None:
            """One FORMAL main round. Server-authoritative on the saved
            pace and the DISPLAYED round count. The count increments
            ONLY when the client confirms a prior update was displayed
            (confirm_displayed on the NEXT request, or on /end for the
            final round) — never on capture, request, generation, or a
            failed/undisplayed update. Generation is gated on the
            confirmed count, so no update 16 is ever produced. A
            pending un-confirmed update is re-served (reload recovery)
            rather than regenerated, so refresh never duplicates or
            skips a round."""
            if sess.phase != "main_exploration" \
                    or sess.main_live is None:
                self._json(409, {"error": "the exploration has not "
                                          "begun"})
                return
            live = sess.main_live
            # 1) confirm the previously displayed update (idempotent)
            cd = q.get("confirm_displayed", [""])[0]
            if cd.isdigit():
                self._confirm_main_display(sess, int(cd), q, now_iso)
            # 2) formal completion: no request for update 16
            if sess.main_update_count >= sess.main_target:
                self._json(200, {"main_complete": True,
                                 "main_update_count":
                                     sess.main_update_count,
                                 "main_target": sess.main_target})
                return
            # 3) safety ceiling (technical-failure path). An ONGOING
            # unusable-input pause is discounted here for the same
            # reason _usable_resumed shifts the epoch when it closes:
            # the ceiling guards generation stalls, never a covered-
            # lens pause the participant is still recovering from.
            pause_s = (time.time() - sess.unusable_since
                       if sess.unusable_since is not None else 0.0)
            if (sess.main_started_epoch is not None
                    and time.time() - pause_s
                    > (sess.main_started_epoch
                       + PART2_MAIN_CEILING_S)):
                if not sess.ceiling_reached:
                    sess.ceiling_reached = True
                    sess.append_jsonl("events.jsonl", {
                        "type": "main_ceiling_reached", "phase": "main",
                        "displayed": sess.main_update_count,
                        "t_server": now_iso()})
                    sess.update_meta(ceiling_reached=True)
                    # a technical failure never consumes a COMPLETION
                    # place — the place stays open for a replacement
                    bundle.controller.note_terminal(sess.sid)
                    # recorded terminal event -> capacity frees
                    lease.release(sess.sid, "technical_failure")
                self._json(409, {"technical_failure": True,
                                 "main_update_count":
                                     sess.main_update_count,
                                 "main_target": sess.main_target})
                return
            if not sess.lock.acquire(blocking=False):
                self._json(409, {"busy": True})
                return
            try:
                # RE-CHECK under the lock: a withdrawal that landed
                # between the phase gate and acquisition must not be
                # generated over
                if sess.phase != "main_exploration":
                    self._json(409, {"error": "the exploration has "
                                              "not begun"})
                    return
                # 4a) a pending, un-confirmed update exists (reload):
                # re-serve it for display instead of regenerating
                if live.accepted == sess.main_update_count + 1:
                    self._json(200, {
                        "main_index": live.accepted,
                        "text": live.sentences[-1],
                        "main_target": sess.main_target,
                        "resent": True})
                    return
                # 4b) generate the next formal update from a NEWLY
                # captured live frame (the formal opening + every
                # continuation use fresh post-Begin evidence)
                t0 = time.monotonic()
                frame_bytes = self._read_body()
                if not frame_bytes:
                    self._json(400, {"error": "a camera frame is "
                                              "required"})
                    return
                # PREFLIGHT: an obviously unusable image makes ZERO
                # provider calls and changes nothing
                pf = frame_preflight(frame_bytes)
                if not pf["usable"]:
                    self._input_unusable(
                        sess, "main", sess.main_update_count + 1,
                        sha256_bytes(frame_bytes), pf, now_iso)
                    return
                sess.frame_i += 1
                fp = sess.frames_dir / f"frame_{sess.frame_i:04d}.jpg"
                fp.write_bytes(frame_bytes)
                try:
                    try:
                        rec, scan_ms = part2_scan_frame(
                            scan_provider, fp, sess.obs_dir,
                            previous_labels=sess.main_prev_labels)
                    except (Part2ScanEmpty, Part2ScanFailed) as exc:
                        # a VALID empty reply (or a doubly-malformed
                        # one) is the same recovery path, never a 500
                        sess.cleanup_frame(fp)
                        self._input_unusable(
                            sess, "main", sess.main_update_count + 1,
                            sha256_bytes(frame_bytes),
                            {"reason": ("no_visible_content"
                                        if isinstance(exc,
                                                      Part2ScanEmpty)
                                        else "analysis_failed"),
                             "provider_calls": exc.calls}, now_iso)
                        return
                    self._usable_resumed(sess, now_iso, in_main=True)
                    obs = observation_from_record(
                        rec, fp, sess.obs_dir)
                    if args.enable_test_hooks:
                        delay = q.get("test_delay_ms", ["0"])[0]
                        if delay.isdigit() and int(delay) > 0:
                            time.sleep(min(int(delay),
                                           MAX_TEST_DELAY_MS) / 1000.0)
                    out = live.advance(obs)
                except RateLimitExhausted:
                    sess.cleanup_frame(fp)
                    self._rate_limit_failure(sess, "main", now_iso)
                    return
                except Exception:
                    sess.cleanup_frame(fp)
                    raise
                self._consume_backoff(sess, "main", True, now_iso)
                sess.main_prev_labels = [c.label for c in obs.candidates]
                sess.discard_images(obs)
                idx = out["tick"]
                sess.append_jsonl("timing.jsonl", {
                    "kind": "main_tick", "phase": "main",
                    "main_index": idx, "mode": out["mode"],
                    "frame_file": fp.name,
                    "frame_sha256": sha256_bytes(frame_bytes),
                    "cycle_pace": q.get("pace", [None])[0],
                    "saved_pace": sess.pace,
                    "saved_pace_interval_ms":
                        TEMPO_SETTINGS_MS[sess.pace],
                    "t_client_capture": q.get("t_capture", [None])[0],
                    "t_client_request_start": q.get("t_req", [None])[0],
                    "t_server_generated": now_iso(),
                    "scan_ms": round(scan_ms, 1),
                    "chooser_ms": out["chooser_ms"],
                    "writer_ms": out["writer_ms"],
                    "refresh_ms": out["refresh_ms"],
                    "server_ms": round(
                        (time.monotonic() - t0) * 1000, 1),
                })
                self._json(200, {
                    "main_index": idx,
                    "text": out["text"],
                    "main_target": sess.main_target})
            finally:
                sess.lock.release()

        def _input_unusable(self, sess: Part2Session, phase: str,
                            intended_round: int | None, sha: str,
                            pf: dict[str, Any], now_iso: Any) -> None:
            """The current image is obviously unusable (or the model
            validly reported no visible content). ZERO further provider
            calls, no accepted update, no count or story-state change —
            a distinct machine-readable 422 with a local retry hint.
            The continuous consented video keeps recording."""
            if sess.unusable_since is None:
                sess.unusable_since = time.time()
                sess.append_jsonl("events.jsonl", {
                    "type": "unusable_input_started", "phase": phase,
                    "reason": pf.get("reason"),
                    "t_server": now_iso()})
            sess.append_jsonl("timing.jsonl", {
                "kind": "input_unusable", "phase": phase,
                "intended_round": intended_round,
                "frame_sha256": sha,
                "reason": pf.get("reason"),
                "mean_luma": pf.get("mean_luma"),
                "rms_contrast": pf.get("rms_contrast"),
                "preflight_ms": pf.get("preflight_ms"),
                "preflight_version": PREFLIGHT_VERSION,
                "provider_calls": int(pf.get("provider_calls", 0)),
                "t_server": now_iso()})
            self._json(422, {"input_unusable": True,
                             "reason": pf.get("reason"),
                             "retry_ms": 2500})

        def _usable_resumed(self, sess: Part2Session, now_iso: Any,
                            in_main: bool) -> None:
            """Usable input arrived after an unusable interval: close
            the interval record. During the formal exploration the
            safety-ceiling clock is shifted by the pause length — the
            ceiling guards generation stalls, not a covered-lens pause
            the participant recovers from (the pause itself is fully
            recorded)."""
            if sess.unusable_since is None:
                return
            dur = time.time() - sess.unusable_since
            sess.unusable_since = None
            sess.append_jsonl("events.jsonl", {
                "type": "unusable_input_ended",
                "duration_ms": int(dur * 1000),
                "t_server": now_iso()})
            if in_main and sess.main_started_epoch is not None:
                sess.main_started_epoch += dur

        def _consume_backoff(self, sess: Part2Session, phase: str,
                             in_main: bool, now_iso: Any) -> None:
            """Fold any verified-API-backoff pause from this request's
            pooled calls into the session record. Like an unusable
            interval, a documented system-side pause never consumes
            the exploration ceiling; intended and actual durations are
            both recorded."""
            intended, actual = consume_backoff_ms()
            if actual <= 0:
                return
            sess.append_jsonl("events.jsonl", {
                "type": "api_backoff", "phase": phase,
                "intended_ms": round(intended, 1),
                "actual_ms": round(actual, 1),
                "t_server": now_iso()})
            if in_main and sess.main_started_epoch is not None:
                sess.main_started_epoch += actual / 1000.0

        def _prolific_admission_check(
                self, pid: str, psession: str) -> str | None:
            """Live-submission gate for NEW session creation. Returns
            the verified status ('' when verification is not
            configured); None when a refusal or temporary-failure
            response was already sent — in that case NOTHING was
            bound, created, leased, stored, called, or spent."""
            if prolific_client is None or prolific_study_id is None:
                return ""
            ok, why = verify_submission_for_admission(
                prolific_client, prolific_study_id, pid, psession)
            if ok is True:
                return why
            if ok is None:
                # Prolific cannot be consulted right now: fail
                # TEMPORARILY with zero side effects; the client's
                # waiting screen retries automatically
                _capacity_telemetry(f"verify_unavailable_{why}")
                self._json(503, {"capacity_busy": True,
                                 "retry_ms": CAPACITY_RETRY_MS})
                return None
            # definitive refusal (returned/timed-out/rejected/
            # screened-out/mismatched/unknown): participant-safe copy
            _capacity_telemetry(f"verify_refused_{why}")
            self._json(400, {
                "error": "this study link is missing valid "
                         "participation details — please return to "
                         "the recruitment site and use the study "
                         "link there",
                "identity_invalid": True})
            return None

        def _rate_limit_failure(self, sess: Part2Session, phase: str,
                                now_iso: Any) -> None:
            """Bounded 429/503 retries were exhausted: ONLY this
            participant becomes a technical failure. The evidence
            (ledgered attempts + retry events) is preserved, only
            this participant's slot frees, and no completion redirect
            can ever be issued for the session."""
            intended, actual = consume_backoff_ms()
            sess.append_jsonl("events.jsonl", {
                "type": "technical_failure_rate_limit",
                "phase": phase,
                "backoff_intended_ms": round(intended, 1),
                "backoff_actual_ms": round(actual, 1),
                "t_server": now_iso()})
            sess.update_meta(
                technical_failure="rate_limit_exhausted")
            bundle.controller.note_terminal(sess.sid)
            lease.release(sess.sid, "technical_failure")
            self._json(409, {"technical_failure": True})

        def _confirm_main_display(self, sess: Part2Session,
                                  index: int,
                                  q: dict[str, list[str]],
                                  now_iso: Any) -> None:
            """Record that main update ``index`` was actually displayed;
            increment the authoritative count exactly once."""
            live = sess.main_live
            if live is None:
                return
            if index != sess.main_update_count + 1 \
                    or index > live.accepted:
                return                       # stale/duplicate confirm
            sess.main_update_count = index
            is_final = index >= sess.main_target
            when = now_iso()                    # server confirmation time
            t_client = q.get("t_display", [None])[0]
            epoch_ms = (int(t_client)
                        if t_client and str(t_client).isdigit()
                        else None)              # CLIENT display epoch
            sess.append_jsonl("timing.jsonl", {
                "kind": "main_displayed", "phase": "main",
                "main_index": index,
                "t_client_display": t_client,
                "t_server_display_confirmed": when})
            if is_final:
                sess.main_final_displayed_at = when
                # DISTINCT, explicitly-labeled final-update provenance:
                # the participant DISPLAY time (client epoch) is stored
                # separately from the later SERVER confirmation time —
                # server confirmation is NEVER labeled as display time.
                sess.update_meta(
                    main_update_count=index,
                    main_final_update_client_display_epoch_ms=epoch_ms,
                    main_final_update_server_event_at=when,
                    main_final_update_confirmed_at=when)
            else:
                sess.update_meta(main_update_count=index)

        def _release_completion(self, sess: Part2Session,
                                now_iso: Any) -> dict[str, Any]:
            """FIELD ONLY. Validate that the session is genuinely
            complete, PERSIST the completion record atomically, count
            the completion, and only THEN release the recruitment
            completion redirect. Idempotent: a refresh/retry returns the
            same URL without duplicating a record or a completion.

            A technical failure, withdrawal, incomplete recording,
            missing survey, or fewer than the required confirmed formal
            displays never receives the redirect."""
            if not field_mode:
                return {}                # preview/coauthor: no redirect
            done_path = sess.dir / "completion.json"
            if done_path.is_file():      # idempotent replay
                return {"completion_url": completion_url,
                        "already_completed": True}
            checks = completion_checks(sess.dir,
                                       PART2_MAIN_TARGET_UPDATES)
            if not checks["complete"]:
                sess.append_jsonl("events.jsonl", {
                    "type": "completion_refused", "checks": checks,
                    "t_server": now_iso()})
                # checks are for the caller's SERVER-side handling
                # only — _finish_after_survey never sends them to a
                # participant
                return {"completion_blocked": True, "checks": checks}
            record = {
                "session_id": sess.sid,     # internal id ONLY
                "completed_at": now_iso(),
                "checks": checks,
                "build_version": PART2_BUILD_VERSION,
            }
            tmp = done_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False,
                                      indent=2) + "\n",
                           encoding="utf-8")
            tmp.chmod(0o600)
            tmp.replace(done_path)          # ATOMIC persist FIRST
            bundle.controller.note_completion(sess.sid)
            sess.update_meta(completed_at=record["completed_at"])
            return {"completion_url": completion_url}

        def _finish_after_survey(self, sess: Part2Session,
                                 now_iso: Any,
                                 resubmit: bool) -> None:
            """COMPLETION-INTEGRITY ORDER. Field mode, valid path:
            stored survey -> full server-side integrity check ->
            atomic ``completion.json`` -> field-controller completion
            (idempotent) -> completed session metadata -> ONLY THEN
            the capacity lease releases (``valid_completion``) -> the
            recruitment redirect is returned. Integrity-failure path:
            NO completion record, NO completion count, NO redirect; a
            durable technical-failure record and terminal accounting
            are persisted FIRST, the lease releases only afterwards
            (``technical_failure_completion_integrity``), and the
            participant sees an honest technical-error state — never a
            fabricated success. Both paths are idempotent on
            refresh/retry: nothing is counted or released twice."""
            if not field_mode:
                # preview/fake QA: no recruitment completion record
                # exists; the locally valid preview flow ends here.
                # The preview-only reason keeps the production field
                # semantics unmistakably separate.
                lease.release(sess.sid, "preview_flow_finished")
                self._json(200, {"done": True,
                                 **({"resubmit": True} if resubmit
                                    else {})})
                return
            out = self._release_completion(sess, now_iso)
            if out.get("completion_blocked"):
                already = bool(getattr(sess, "completion_failed",
                                       False))
                if not already:
                    # durable failure evidence FIRST — the lease may
                    # only free once the terminal record exists
                    sess.append_jsonl("events.jsonl", {
                        "type": "completion_integrity_failure",
                        "checks": out.get("checks"),
                        "t_server": now_iso()})
                    sess.update_meta(
                        completion_integrity_failed=True,
                        technical_failure="completion_integrity",
                        failed_completion_checks=out.get("checks"))
                    sess.completion_failed = True
                    bundle.controller.note_terminal(sess.sid)
                    lease.release(
                        sess.sid,
                        "technical_failure_completion_integrity")
                # honest participant-facing state; no internal checks,
                # paths, or identifiers cross this boundary
                self._json(200, {"done": False,
                                 "completion_failed": True})
                return
            # valid completion (or an idempotent replay): every
            # durable record already exists — release only now
            lease.release(sess.sid, "valid_completion")
            self._json(200, {"done": True,
                             **({"resubmit": True} if resubmit
                                else {}),
                             **out})

        def _send_file_ranged(self, path: Path, ctype: str) -> None:
            size = path.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng or "")
            partial = bool(rng and m)
            if partial and m:
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                elif m.group(2):
                    start = max(0, size - int(m.group(2)))
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range",
                                     f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if partial else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if partial:
                self.send_header(
                    "Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as fh:
                fh.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            q = parse_qs(url.query)
            # ── researcher-only replay surface (separate rk token) ──
            if (url.path.startswith("/part2-replay")
                    or url.path.startswith("/api/part2r/")):
                if field_mode:
                    # the PUBLIC field server never exposes the
                    # researcher surface; review offline or on a
                    # separate loopback-only process
                    self._json(404, {"error": "not found"})
                    return
                if not self._researcher_ok(q):
                    self._json(403, {"error": "researcher token "
                                              "required"})
                    return
                self._replay_get(url.path, q)
                return
            if url.path in ("/part2", "/part2/"):
                if not self._participant_ok(q):
                    self._json(403, {"error": "missing or bad access "
                                              "token"})
                    return
                # the participant surface carries NO preview/provider
                # banner — it is equivalent to the eventual participant
                # experience; provenance lives only server-side (session
                # metadata, launch manifest, ledger, researcher replay,
                # researcher budget endpoint)
                body = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type",
                                 "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if url.path == "/api/part2/capacity":
                # participant-token-gated availability check for the
                # temporary-capacity screen. Reads nothing else and
                # reveals nothing about the current holder; creates no
                # session, stores nothing, and can never cost anything.
                if not self._tok_ok(q, "k", args.access_token):
                    self._json(403, {"error": "missing or bad access "
                                              "token"})
                    return
                available = (not lease_gate) or lease.available()
                self._json(200, {"available": available})
                return

            if url.path == "/api/part2/resume":
                if not self._participant_ok(q):
                    self._json(403, {"error": "missing or bad access "
                                              "token"})
                    return
                try:
                    sess = self._session(q)
                except _RequestHandled:
                    return
                # a completed FIELD participant refreshing must still be
                # able to reach their completion redirect
                resume_completion: dict[str, Any] = {}
                if field_mode and (sess.dir / "completion.json").is_file():
                    resume_completion = {
                        "completion_url": completion_url}
                self._json(200, {
                    "session": sess.sid,
                    "phase": sess.phase,
                    "pace": sess.pace,
                    "pace_saved": sess.pace_saved_at is not None,
                    "accepted": sess.live.accepted,
                    "scans": len(sess.scan_obs),
                    # calibration text is transmitted ONLY while
                    # calibration is live: after Save the sentences
                    # list may even hold a suppressed
                    # generated-but-undisplayed passage, which must
                    # never reach the client again in any form
                    "current_text": (sess.live.sentences[-1]
                                     if (sess.phase == "explore"
                                         and sess.live.sentences)
                                     else None),
                    "tempos": TEMPO_SETTINGS_MS,
                    "survey_done": sess.survey_done,
                    **resume_completion,
                    "next_rec_segment": sess.rec.next_segment(),
                    # FORMAL main state is ROUND-based (no clock). A
                    # pending (generated-but-unconfirmed) update is
                    # reported so the client re-displays it on reload —
                    # never a duplicated or skipped round.
                    "main_started": sess.main_live is not None,
                    "main_target": sess.main_target,
                    "main_update_count": sess.main_update_count,
                    "saved_pace_interval_ms":
                        TEMPO_SETTINGS_MS[sess.pace],
                    "main_pending_text": (
                        sess.main_live.sentences[-1]
                        if (sess.main_live is not None
                            and sess.main_live.accepted
                            > sess.main_update_count)
                        else None),
                    "withdrawn": sess.phase == "withdrawn",
                    # an integrity-failed session must resume into the
                    # honest technical-error state, never into an
                    # ordinary completion surface
                    "completion_failed": bool(
                        getattr(sess, "completion_failed", False)),
                })
                return
            self._json(404, {"error": "not found"})

        # ── researcher replay: page, session list, manifest, media ──
        def _replay_get(self, path: str,
                        q: dict[str, list[str]]) -> None:
            if path in ("/part2-replay", "/part2-replay/"):
                body = (STATIC / "part2_replay.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type",
                                 "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/part2r/sessions":
                # READ-ONLY classification of EVERY session into
                # completed / withdrawn / incomplete, each carrying its
                # provider_kind + status so the researcher can review
                # incomplete and withdrawn preview sessions too (never
                # writes to any session dir). No external identifiers.
                completed: list[dict[str, Any]] = []
                withdrawn = []
                incomplete: list[dict[str, Any]] = []
                for sj in sorted(root.glob("*/session.json")):
                    try:
                        meta = json.loads(
                            sj.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    sdir_s = sj.parent
                    base = {
                        "session": meta.get("session_id"),
                        "created": meta.get("created"),
                        "provider_kind": meta.get("provider_kind"),
                        "build_version": meta.get("build_version"),
                        "preview": meta.get("preview", False),
                        "saved_pace": meta.get("saved_pace"),
                        "calibration_updates":
                            meta.get("calibration_update_count"),
                        "main_updates": meta.get("main_update_count"),
                        "main_target": meta.get("main_target_updates"),
                    }
                    man_p = sdir_s / "replay_manifest.json"
                    if meta.get("withdrawn_at"):
                        withdrawn.append({
                            **base, "status": "withdrawn",
                            "withdrawn_at": meta.get("withdrawn_at")})
                    elif man_p.is_file():
                        try:
                            man = json.loads(
                                man_p.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            man = {}
                        surv = sdir_s / "survey.json"
                        completed.append({
                            **base, "status": "completed",
                            "n_updates": len(man.get("main_updates",
                                                     [])),
                            "phases": man.get("phases", {}),
                            "survey_done": surv.exists(),
                            "survey_submitted_at": (
                                json.loads(surv.read_text(
                                    encoding="utf-8")).get("submitted")
                                if surv.exists() else None),
                        })
                    else:
                        incomplete.append({
                            **base, "status": "incomplete",
                            "phase": meta.get("phase")})
                self._json(200, {
                    "sessions": completed,
                    "withdrawn": withdrawn,
                    "incomplete": incomplete,
                    "_completed_count": len(completed),
                })
                return
            if path == "/api/part2r/budget":
                # researcher-only shared-ledger snapshot + provider
                # provenance (model allocation, reported model
                # identities, cost, latency); read-only.
                self._json(200, {
                    "provider_kind": bundle.kind,
                    "budget": bundle.controller.snapshot(),
                    "provenance": _ledger_provenance(
                        Path(args.runs_dir) / "cost_ledger.jsonl",
                        bundle.kind),
                })
                return
            sid = q.get("session", [""])[0]
            if not SESSION_RE.fullmatch(sid) \
                    or not (root / sid).is_dir():
                self._json(404, {"error": "unknown session"})
                return
            sdir = root / sid
            if path == "/api/part2r/manifest":
                man = sdir / "replay_manifest.json"
                if not man.is_file():
                    self._json(404, {"error": "session not "
                                              "completed"})
                    return
                self._json(200, json.loads(
                    man.read_text(encoding="utf-8")))
                return
            if path == "/api/part2r/video":
                seg = q.get("seg", ["1"])[0]
                if not seg.isdigit():
                    self._json(400, {"error": "bad segment"})
                    return
                for suffix, ctype in (
                        ("_seekable.webm", "video/webm"),
                        ("_seekable.mp4", "video/mp4"),
                        (".webm", "video/webm"),
                        (".mp4", "video/mp4")):
                    target = (sdir / "recording"
                              / f"segment_{int(seg):02d}{suffix}")
                    if target.is_file():
                        self._send_file_ranged(target, ctype)
                        return
                self._json(404, {"error": "no such segment"})
                return
            if path == "/api/part2r/frame":
                name = q.get("file", [""])[0]
                if not safe_frame_name(name):
                    self._json(400, {"error": "bad frame name"})
                    return
                target = sdir / "frames" / name
                if not target.is_file():
                    self._json(404, {"error": "no such frame"})
                    return
                self._send_file_ranged(target, "image/jpeg")
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if not self._participant_ok(parse_qs(url.query)):
                self._json(403, {"error": "missing or bad access "
                                          "token"})
                return
            try:
                if url.path.startswith("/api/part2/"):
                    self._post(url.path, parse_qs(url.query))
                else:
                    self._json(404, {"error": "not found"})
            except _RequestHandled:
                return
            except (BudgetExceededError, ModelIdentityError) as exc:
                # a paid guard tripped mid-request (budget ceiling or a
                # reported-model mismatch). NEVER falsely complete: the
                # session cannot reach /end's 15-round gate, and the
                # client is told to show the technical-failure page. The
                # detail (which never contains the API key) is logged
                # 0600; the client message is generic.
                kind = ("budget_exceeded"
                        if isinstance(exc, BudgetExceededError)
                        else "model_identity")
                log_path = Path(args.runs_dir) / "server_errors.log"
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"--- {now_iso()} PAID-GUARD {kind} "
                             f"{url.path}: {exc}\n")
                log_path.chmod(0o600)
                self._json(409, {
                    "technical_failure": True, "paid_stop": kind,
                    "error": "a technical issue ended the session"})
            except Exception:
                import traceback
                log_path = Path(args.runs_dir) / "server_errors.log"
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"--- {now_iso()} {url.path}\n"
                             + traceback.format_exc() + "\n")
                log_path.chmod(0o600)   # may embed provider text
                self._json(500, {"error": "internal server error — "
                                          "please retry"})

        # ── endpoint bodies ─────────────────────────────────────────

        def _post(self, path: str, q: dict[str, list[str]]) -> None:
            if path == "/api/part2/start":
                body = json.loads(self._read_body() or b"{}")
                consent = body.get("consent") or {}
                if consent.get("agreed") is not True:
                    self._json(400, {"error": "consent is required"})
                    return
                if consent.get("recording_agreed") is not True:
                    self._json(400, {
                        "error": "explicit consent to camera video "
                                 "and sampled-image recording is "
                                 "required before recording"})
                    return
                if consent.get("version") != PART2_CONSENT_VERSION:
                    self._json(400, {"error": "consent version "
                                              "mismatch"})
                    return
                # ── FIELD MODE: recruitment identity ────────────────
                # Validated BEFORE a session exists and BEFORE any
                # admission, so a missing/placeholder/malformed
                # identifier can never cause a paid call. The submission
                # then resolves STICKILY to one internal session, so a
                # reload / double-submit / parallel tab cannot create a
                # second paid session.
                resumed_sid: str | None = None
                if field_mode:
                    pid = q.get("PROLIFIC_PID", [""])[0]
                    study_id = q.get("STUDY_ID", [""])[0]
                    psession = q.get("SESSION_ID", [""])[0]
                    bad = validate_prolific_identity(
                        pid, study_id, psession)
                    if bad:
                        self._json(400, {
                            "error": "this study link is missing valid "
                                     "participation details — please "
                                     "return to the recruitment site "
                                     "and use the study link there",
                            "identity_invalid": True})
                        return
                    # DECISION (2026-08-04): Prolific manages study
                    # eligibility. The backend records the supplied
                    # STUDY_ID in the identity binding but does NOT
                    # compare it with any researcher-configured value
                    # (exact matching refused legitimate entrants
                    # whose {{%STUDY_ID%}} substitution differed from
                    # the researcher-page id).
                    assert identities is not None
                    # READ-ONLY lookup first: a returning submission
                    # recovers its own session (and its own lease). A
                    # genuinely NEW submission must clear the capacity
                    # lease BEFORE any identity binding, admission,
                    # session, frame, model call, or cost exists.
                    resumed_sid = identities.peek(pid, study_id,
                                                  psession)
                    if resumed_sid is None:
                        # live-submission verification FIRST: before
                        # any identity binding, lease, session, frame,
                        # model call, or cost
                        pstatus = self._prolific_admission_check(
                            pid, psession)
                        if pstatus is None:
                            return
                        candidate = uuid.uuid4().hex
                        if lease_gate and not lease.acquire(candidate):
                            _capacity_telemetry("start_refused_busy")
                            self._json(503, {
                                "capacity_busy": True,
                                "retry_ms": CAPACITY_RETRY_MS})
                            return
                        sid, created = identities.resolve(
                            pid, study_id, psession,
                            lambda: candidate,
                            extra={"created": now_iso(),
                                   "consent_version":
                                       PART2_CONSENT_VERSION,
                                   "consented_at": now_iso(),
                                   "study_version":
                                       PART2_BUILD_VERSION,
                                   # minimal verified binding only —
                                   # never the API response
                                   **({"prolific_verified_status":
                                       pstatus} if pstatus else {})})
                        if not created:
                            # a same-submission tab race bound between
                            # peek and resolve: drop the tentative
                            # lease and resume THEIR session instead
                            lease.release(candidate,
                                          "lost_binding_race")
                            resumed_sid = sid
                else:
                    sid = uuid.uuid4().hex
                    if lease_gate and not lease.acquire(sid):
                        _capacity_telemetry("start_refused_busy")
                        self._json(503, {"capacity_busy": True,
                                         "retry_ms":
                                             CAPACITY_RETRY_MS})
                        return
                if resumed_sid is not None:
                    # the SAME submission returning. Three cases:
                    #  (a) its session is still live      -> resume it
                    #  (b) it already completed           -> re-issue
                    #      the completion redirect
                    #  (c) it was bound to a session this process can no
                    #      longer continue (server restarted) -> release
                    #      that binding, mark it terminal so it never
                    #      consumes a completion place, and bind a FRESH
                    #      session so the participant is not dead-ended
                    with sessions_lock:
                        known = sessions.get(resumed_sid)
                    old_dir = root / resumed_sid
                    if known is not None:
                        # refresh/reconnect: SAME session, SAME lease
                        lease.heartbeat(resumed_sid)
                        self._json(200, {
                            "session": resumed_sid, "resumed": True,
                            "phase": known.phase,
                            "pace": known.pace,
                            "tempos": TEMPO_SETTINGS_MS,
                            "consent_version": PART2_CONSENT_VERSION,
                            "n_scan_frames": N_SCAN_FRAMES,
                        })
                        return
                    if (old_dir / "completion.json").is_file():
                        self._json(200, {
                            "session": resumed_sid, "resumed": True,
                            "phase": "done", "already_completed": True,
                            "completion_url": completion_url,
                            "tempos": TEMPO_SETTINGS_MS,
                            "consent_version": PART2_CONSENT_VERSION,
                            "n_scan_frames": N_SCAN_FRAMES,
                        })
                        return
                    if old_dir.is_dir():
                        # unrecoverable after a restart: a NEW session
                        # will be created, so the live submission must
                        # verify again (a RETURNED old tab must never
                        # create a fresh session)
                        if self._prolific_admission_check(
                                pid, psession) is None:
                            return
                        # The SAME participant retakes the slot their
                        # dead session held; a pool full of OTHER
                        # holders still gates capacity first.
                        pool = lease.holders()
                        if resumed_sid in pool:
                            lease.release(resumed_sid,
                                          "rebound_after_restart")
                        elif lease_gate and not lease.available():
                            _capacity_telemetry("start_refused_busy")
                            self._json(503, {
                                "capacity_busy": True,
                                "retry_ms": CAPACITY_RETRY_MS})
                            return
                        bundle.controller.note_terminal(resumed_sid)
                        assert identities is not None
                        candidate = uuid.uuid4().hex
                        if lease_gate and not lease.acquire(candidate):
                            _capacity_telemetry("start_refused_busy")
                            self._json(503, {
                                "capacity_busy": True,
                                "retry_ms": CAPACITY_RETRY_MS})
                            return
                        sid = identities.rebind(
                            pid, study_id, psession,
                            lambda: candidate,
                            reason="session not resumable after a "
                                   "server restart")
                    else:
                        # bound but its session was never created:
                        # creating one now needs live verification and
                        # the capacity lease like any new session
                        if self._prolific_admission_check(
                                pid, psession) is None:
                            return
                        sid = resumed_sid
                        if lease_gate and not lease.acquire(sid):
                            _capacity_telemetry("start_refused_busy")
                            self._json(503, {
                                "capacity_busy": True,
                                "retry_ms": CAPACITY_RETRY_MS})
                            return
                # paid runs bound how many sessions may START; the
                # over-limit start is refused WITHOUT constructing a
                # session, a provider, or making any call. The fake
                # bundle admits unconditionally.
                if not bundle.controller.admit(sid):
                    # nothing may stay held for a refused start
                    lease.release(sid, "admission_refused")
                    self._json(429, {
                        "error": ("this study has reached its "
                                  "participant target — please return "
                                  "the submission on the recruitment "
                                  "site"
                                  if field_mode else
                                  "the paid preview session limit has "
                                  "been reached for this run"),
                        "session_limit_reached": True})
                    return
                sess = Part2Session(sid, root, prompts,
                                    seed=args.seed, bundle=bundle)
                with sessions_lock:
                    sessions[sid] = sess
                # RESEARCH RECORD: internal session id only. No
                # recruitment identifier and no IP address ever enters
                # a session directory.
                (sess.dir / "session.json").write_text(json.dumps({
                    "session_id": sid,
                    "created": now_iso(),
                    "consent": {"agreed": True,
                                "recording_agreed": True,
                                "version": PART2_CONSENT_VERSION,
                                "at": now_iso()},
                    "preview": bool(args.preview),
                    "mode": "field" if field_mode else "preview",
                    "audience": ("field_participant" if field_mode
                                 else audience),
                    "provider_kind": bundle.kind,
                    "build_version": PART2_BUILD_VERSION,
                    "user_agent": self.headers.get("User-Agent", ""),
                    "tempo_settings_ms": TEMPO_SETTINGS_MS,
                    "initial_pace": DEFAULT_TEMPO,
                    "records_camera_video": True,
                    "stores_sampled_frames": True,
                    "records_camera_audio": False,
                    "main_target_updates": PART2_MAIN_TARGET_UPDATES,
                }, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                (sess.dir / "session.json").chmod(0o600)
                self._json(200, {
                    "session": sid,
                    "pace": DEFAULT_TEMPO,
                    "tempos": TEMPO_SETTINGS_MS,
                    "consent_version": PART2_CONSENT_VERSION,
                    "n_scan_frames": N_SCAN_FRAMES,
                })
                return

            sess = self._session(q)

            if path == "/api/part2/scan":
                if sess.phase != "scan":
                    self._json(409, {"error": "scan phase is over"})
                    return
                if len(sess.scan_obs) >= N_SCAN_FRAMES:
                    self._json(400, {"error": "scan already complete"})
                    return
                frame_bytes = self._read_body()
                if not frame_bytes:
                    self._json(400, {"error": "empty frame"})
                    return
                pf = frame_preflight(frame_bytes)
                if not pf["usable"]:
                    self._input_unusable(
                        sess, "scan", None,
                        sha256_bytes(frame_bytes), pf, now_iso)
                    return
                sess.frame_i += 1
                fp = sess.frames_dir / f"frame_{sess.frame_i:04d}.jpg"
                fp.write_bytes(frame_bytes)
                t0 = time.monotonic()
                try:
                    try:
                        rec, scan_ms = part2_scan_frame(
                            scan_provider, fp, sess.obs_dir,
                            previous_labels=sess.prev_labels)
                    except (Part2ScanEmpty, Part2ScanFailed) as exc:
                        sess.cleanup_frame(fp)
                        self._input_unusable(
                            sess, "scan", None,
                            sha256_bytes(frame_bytes),
                            {"reason": ("no_visible_content"
                                        if isinstance(exc,
                                                      Part2ScanEmpty)
                                        else "analysis_failed"),
                             "provider_calls": exc.calls}, now_iso)
                        return
                    self._usable_resumed(sess, now_iso, in_main=False)
                    obs = observation_from_record(
                        rec, fp, sess.obs_dir)
                except RateLimitExhausted:
                    sess.cleanup_frame(fp)
                    self._rate_limit_failure(sess, "scan", now_iso)
                    return
                except Exception:
                    sess.cleanup_frame(fp)   # no imagery on failure
                    raise
                self._consume_backoff(sess, "scan", False, now_iso)
                sess.prev_labels = [c.label for c in obs.candidates]
                sess.scan_obs.append(obs)
                sess.append_jsonl("timing.jsonl", {
                    "kind": "scan_frame",
                    "scan_index": len(sess.scan_obs),
                    "frame_file": fp.name,
                    "frame_sha256": sha256_bytes(frame_bytes),
                    "t_server_received": now_iso(),
                    "scan_ms": round(scan_ms, 1),
                    "server_ms": round(
                        (time.monotonic() - t0) * 1000, 1),
                })
                self._json(200, {"scanned": len(sess.scan_obs),
                                 "of": N_SCAN_FRAMES})
                return

            if path == "/api/part2/init":
                if len(sess.scan_obs) < N_SCAN_FRAMES:
                    self._json(409, {
                        "error": f"need {N_SCAN_FRAMES} scan frames, "
                                 f"have {len(sess.scan_obs)}"})
                    return
                if sess.live.accepted > 0:
                    self._json(409, {"error": "already initialized"})
                    return
                if not sess.lock.acquire(blocking=False):
                    self._json(409, {"busy": True})
                    return
                try:
                    t0 = time.monotonic()
                    obs = sess.scan_obs[0]
                    try:
                        out = sess.live.advance(obs,
                                                after_pace_save=False)
                    except RateLimitExhausted:
                        self._rate_limit_failure(sess, "init",
                                                 now_iso)
                        return
                    self._consume_backoff(sess, "init", False,
                                          now_iso)
                    sess.discard_images(obs)
                    sess.phase = "explore"
                    sess.append_jsonl("timing.jsonl", {
                        "kind": "tick", "tick": out["tick"],
                        "accepted": out["accepted"],
                        "source": "scan_obs_1",
                        "frame_file": obs.frame.name,
                        "t_server_received": now_iso(),
                        "scan_ms": None,
                        "chooser_ms": out["chooser_ms"],
                        "writer_ms": out["writer_ms"],
                        "refresh_ms": out["refresh_ms"],
                        "server_ms": round(
                            (time.monotonic() - t0) * 1000, 1),
                        "after_pace_save": False,
                    })
                finally:
                    sess.lock.release()
                self._json(200, out)
                return

            if path == "/api/part2/main_tick":
                self._main_tick(sess, q, now_iso)
                return

            if path == "/api/part2/tick":
                with sess.boundary_lock:
                    closed_now = sess.calibration_closed
                if closed_now or sess.phase != "explore":
                    # Save has closed calibration: no further practice
                    # passage may be generated OR displayed
                    self._json(409, {"error": "calibration is closed",
                                     "calibration_closed": True})
                    return
                if not sess.lock.acquire(blocking=False):
                    self._json(409, {"busy": True})
                    return
                suppressed = False
                try:
                    t0 = time.monotonic()
                    with sess.boundary_lock:
                        tick_epoch = sess.calibration_epoch
                    accepted = sess.live.accepted
                    frame_bytes = self._read_body()
                    scan_ms: float | None = None
                    source: str
                    live_fp: Path | None = None
                    after_save = sess.pace_saved_at is not None
                    try:
                        if accepted < N_SCAN_FRAMES:
                            # opening ticks 2-3: the guided scan
                            # supplies the scene material; an extra
                            # uploaded frame is ignored. Scan images
                            # persist until THEIR tick succeeds.
                            obs = sess.scan_obs[accepted]
                            source = f"scan_obs_{accepted + 1}"
                        else:
                            if not frame_bytes:
                                self._json(400, {
                                    "error": "a camera frame is "
                                             "required"})
                                return
                            pf = frame_preflight(frame_bytes)
                            if not pf["usable"]:
                                self._input_unusable(
                                    sess, "calibration", None,
                                    sha256_bytes(frame_bytes), pf,
                                    now_iso)
                                return
                            sess.frame_i += 1
                            fp = (sess.frames_dir
                                  / f"frame_{sess.frame_i:04d}.jpg")
                            fp.write_bytes(frame_bytes)
                            live_fp = fp
                            try:
                                rec, scan_ms = part2_scan_frame(
                                    scan_provider, fp, sess.obs_dir,
                                    previous_labels=sess.prev_labels)
                            except (Part2ScanEmpty,
                                    Part2ScanFailed) as exc:
                                sess.cleanup_frame(fp)
                                self._input_unusable(
                                    sess, "calibration", None,
                                    sha256_bytes(frame_bytes),
                                    {"reason": (
                                        "no_visible_content"
                                        if isinstance(exc,
                                                      Part2ScanEmpty)
                                        else "analysis_failed"),
                                     "provider_calls": exc.calls},
                                    now_iso)
                                return
                            self._usable_resumed(sess, now_iso,
                                                 in_main=False)
                            obs = observation_from_record(
                                rec, fp, sess.obs_dir)
                            sess.prev_labels = [
                                c.label for c in obs.candidates]
                            source = "live_frame"
                        if args.enable_test_hooks:
                            delay = q.get("test_delay_ms", ["0"])[0]
                            if delay.isdigit() and int(delay) > 0:
                                time.sleep(
                                    min(int(delay), MAX_TEST_DELAY_MS)
                                    / 1000.0)
                        out = sess.live.advance(
                            obs, after_pace_save=after_save)
                    except RateLimitExhausted:
                        if live_fp is not None:
                            sess.cleanup_frame(live_fp)
                        self._rate_limit_failure(sess, "calibration",
                                                 now_iso)
                        return
                    except Exception:
                        # no-store-frames holds on EVERY path: a
                        # failed scan or a loud guard failure must not
                        # leave this tick's uploaded imagery behind
                        if live_fp is not None:
                            sess.cleanup_frame(live_fp)
                        raise
                    self._consume_backoff(sess, "calibration", False,
                                          now_iso)
                    sess.discard_images(obs)
                    sess.append_jsonl("timing.jsonl", {
                        "kind": "tick", "tick": out["tick"],
                        "accepted": out["accepted"],
                        "source": source,
                        "frame_file": (live_fp.name if live_fp
                                       else obs.frame.name),
                        "frame_sha256": (
                            sha256_bytes(frame_bytes)
                            if live_fp else None),
                        "cycle_pace": q.get("pace", [None])[0],
                        "target_interval_ms":
                            q.get("target_ms", [None])[0],
                        "estimated_latency_ms":
                            q.get("est_ms", [None])[0],
                        "t_prev_display":
                            q.get("t_prev_display", [None])[0],
                        "t_scheduled_capture":
                            q.get("t_sched_capture", [None])[0],
                        "t_client_capture":
                            q.get("t_capture", [None])[0],
                        "t_client_request_start":
                            q.get("t_req", [None])[0],
                        "t_server_received": now_iso(),
                        "scan_ms": (round(scan_ms, 1)
                                    if scan_ms is not None else None),
                        "chooser_ms": out["chooser_ms"],
                        "writer_ms": out["writer_ms"],
                        "refresh_ms": out["refresh_ms"],
                        "server_ms": round(
                            (time.monotonic() - t0) * 1000, 1),
                        "after_pace_save": after_save,
                        "calibration_epoch": tick_epoch,
                    })
                    # STRICT BOUNDARY: if Save landed while this tick
                    # was generating, the passage is PRESERVED as
                    # generated-but-undisplayed evidence and is never
                    # returned for display. It can therefore never
                    # appear after Save, and never reaches the formal
                    # lane (which is a separate narrative identity).
                    with sess.boundary_lock:
                        suppressed = (
                            sess.calibration_closed
                            or tick_epoch != sess.calibration_epoch)
                    if suppressed:
                        sess.calibration_suppressed += 1
                        sess.append_jsonl("events.jsonl", {
                            "type": "calibration_response_suppressed",
                            "tick": out["tick"],
                            "generated_but_undisplayed": True,
                            "tick_epoch": tick_epoch,
                            "epoch_now": sess.calibration_epoch,
                            "t_server": now_iso()})
                        sess.update_meta(
                            calibration_suppressed=(
                                sess.calibration_suppressed))
                finally:
                    sess.lock.release()
                if suppressed:
                    self._json(409, {
                        "calibration_closed": True,
                        "suppressed": True,
                        "error": "calibration is closed"})
                    return
                self._json(200, out)
                return

            if path == "/api/part2/rec_chunk":
                # recording spans scan -> pace setup -> ready period
                # -> main exploration; it closes at automatic end /
                # withdrawal
                if sess.phase not in ("scan", "explore",
                                      "ready_to_start",
                                      "formal_scan", "formal_init",
                                      "main_exploration"):
                    self._json(409, {"error": "recording is closed"})
                    return
                data = self._read_body()
                def qi(name: str, default: str = "") -> str:
                    return q.get(name, [default])[0]
                seg_s, n_s = qi("seg", "1"), qi("n", "-1")
                if not seg_s.isdigit() or not n_s.lstrip("-").isdigit():
                    self._json(400, {"error": "bad chunk "
                                              "coordinates"})
                    return
                res = sess.rec.add_chunk(
                    int(seg_s), int(n_s), data, qi("mime"),
                    qi("t_start"), qi("t_end"),
                    qi("final") == "1")
                if "error" in res:
                    code = int(res.pop("code", 400))
                    self._json(code, res)
                    return
                self._json(200, res)
                return

            if path == "/api/part2/pace":
                body = json.loads(self._read_body() or b"{}")
                pace = str(body.get("pace", ""))
                if sess.pace_saved_at is not None:
                    self._json(409, {"error": "pace already saved"})
                    return
                if pace not in TEMPO_SETTINGS_MS:
                    self._json(400, {"error": "unknown pace"})
                    return
                sess.pace = pace
                sess.append_jsonl("events.jsonl", {
                    "type": "pace_change", "pace": pace,
                    "interval_ms": TEMPO_SETTINGS_MS[pace],
                    "t_server": now_iso()})
                self._json(200, {"pace": pace,
                                 "interval_ms": TEMPO_SETTINGS_MS[pace]})
                return

            if path == "/api/part2/save_pace":
                body = json.loads(self._read_body() or b"{}")
                pace = str(body.get("pace", ""))
                if sess.pace_saved_at is not None:
                    self._json(409, {"error": "pace already saved"})
                    return
                if pace not in TEMPO_SETTINGS_MS:
                    self._json(400, {"error": "unknown pace"})
                    return
                # STRICT BOUNDARY, taken under the SAME lock a tick
                # holds: bump the epoch so any in-flight calibration
                # generation is suppressed, close calibration, and
                # finalize the practice lane at the passages that were
                # ACTUALLY DISPLAYED before this moment.
                with sess.boundary_lock:
                    # instant: an in-flight tick will now see a stale
                    # epoch and be suppressed
                    sess.calibration_epoch += 1
                    sess.calibration_closed = True
                with sess.lock:
                    # now that any in-flight generation has settled,
                    # finalize the practice lane atomically at exactly
                    # the passages the participant actually SAW
                    displayed = min(sess.calibration_displayed,
                                    sess.live.accepted)
                    if not sess.live.ended:
                        sess.live.end(displayed=displayed)
                sess.pace = pace
                sess.pace_saved_at = now_iso()
                # saving the pace PAUSES the task (ready_to_start): the
                # formal exploration starts ONLY at the explicit
                # Begin action, never here
                sess.phase = "ready_to_start"
                min_ms = TEMPO_SETTINGS_MS[pace]
                label = PACE_LABELS[pace]
                sess.append_jsonl("events.jsonl", {
                    "type": "pace_saved", "pace": pace,
                    "saved_pace_label": label,
                    "minimum_display_duration_ms": min_ms,
                    "t_server": sess.pace_saved_at})
                sess.update_meta(
                    saved_pace=pace,                 # internal enum
                    saved_pace_label=label,          # participant label
                    minimum_display_duration_ms=min_ms,
                    # kept for compatibility; it is a MINIMUM display
                    # duration, not a promised inter-passage interval
                    saved_pace_interval_ms=min_ms,
                    pace_saved_at=sess.pace_saved_at,
                    ready_to_start_at=sess.pace_saved_at,
                    calibration_epoch_at_save=sess.calibration_epoch,
                    calibration_displayed_at_save=(
                        sess.calibration_displayed),
                    calibration_generated=sess.live.accepted,
                )
                self._json(200, {"saved": True, "pace": pace,
                                 "phase": "ready_to_start",
                                 "calibration_closed": True})
                return

            if path == "/api/part2/start_main":
                # explicit Begin: IDEMPOTENT against double taps and
                # refresh — a second press only reports current state.
                # Begin enters the FIXED ~8 s formal guided scan; the
                # fresh story lane is created later by /formal_init so
                # every formal frame is captured AFTER this press.
                if sess.phase in ("formal_scan", "formal_init",
                                  "main_exploration"):
                    self._json(200, {
                        "already": True, "phase": sess.phase,
                        "main_target": sess.main_target,
                        "main_update_count": sess.main_update_count,
                        "formal_scan_ms": FORMAL_SCAN_MS,
                    })
                    return
                # check-and-transition under the session lock so a
                # concurrent withdrawal (or double Begin) can never be
                # silently overwritten
                with sess.lock:
                    if sess.phase != "ready_to_start":
                        self._json(409, {"error": "save your pace "
                                                  "before beginning"})
                        return
                    sess.calibration_update_count = sess.live.accepted
                    sess.phase = "formal_scan"
                sess.formal_begin_epoch = time.time()
                begin_iso = now_iso()
                sess.formal_scan_started_at = begin_iso
                sess.formal_scan_attempt = 1     # ONE fixed scan
                sess.append_jsonl("events.jsonl", {
                    "type": "formal_scan_started", "phase":
                        "formal_scan", "t_server": begin_iso})
                sess.update_meta(
                    calibration_update_count=(
                        sess.calibration_update_count),
                    formal_begin_at=begin_iso,
                    formal_begin_epoch_ms=int(
                        sess.formal_begin_epoch * 1000),
                    formal_scan_attempt=1,
                )
                self._json(200, {
                    "phase": "formal_scan",
                    "formal_scan_ms": FORMAL_SCAN_MS,
                    "main_target": sess.main_target,
                    "saved_pace_interval_ms":
                        TEMPO_SETTINGS_MS[sess.pace],
                })
                return

            if path == "/api/part2/formal_frame":
                # one sampled frame of the FIXED formal guided scan.
                # Phase-gated, so every stored formal frame is
                # necessarily captured after the explicit Begin.
                if sess.phase != "formal_scan":
                    self._json(409, {"error": "the guided scan is not "
                                              "running"})
                    return
                if len(sess.formal_scan_paths) >= 24:
                    # 3 frames per scan pass + replacement collection
                    # when the initial frames were unusable; the client
                    # only posts locally-visible candidates at >=2.5 s
                    # spacing, so this bound is never met in practice
                    self._json(200, {"stored": False, "full": True})
                    return
                frame_bytes = self._read_body()
                if not frame_bytes:
                    self._json(400, {"error": "a camera frame is "
                                              "required"})
                    return
                n = len(sess.formal_scan_paths) + 1
                fp = sess.frames_dir / f"formal_scan_{n:02d}.jpg"
                fp.write_bytes(frame_bytes)
                sess.formal_scan_paths.append(str(fp))
                sha = sha256_bytes(frame_bytes)
                sess.append_jsonl("timing.jsonl", {
                    "kind": "formal_scan_frame",
                    "phase": "formal_scan",
                    "n": n, "frame_file": fp.name,
                    "frame_sha256": sha,
                    "t_client_capture": q.get("t_capture", [None])[0],
                    "t_server_received": now_iso(),
                })
                self._json(200, {"stored": True, "n": n})
                return

            if path == "/api/part2/formal_init":
                # STORY INITIALIZATION: create the completely fresh
                # formal narrative identity and generate formal passage
                # 1 IN THIS SAME STAGE, grounded in the MOST RECENT
                # formal-scan frame. Idempotent: a refresh or retry
                # re-serves the pending passage instead of regenerating.
                if sess.phase == "main_exploration" \
                        and sess.main_live is not None \
                        and sess.main_live.accepted >= 1:
                    self._json(200, {
                        "main_index": 1,
                        "text": sess.main_live.sentences[0],
                        "main_target": sess.main_target,
                        "saved_pace_interval_ms":
                            TEMPO_SETTINGS_MS[sess.pace],
                        "resent": True})
                    return
                if sess.phase not in ("formal_scan", "formal_init"):
                    self._json(409, {"error": "the guided scan has "
                                              "not run"})
                    return
                if not sess.formal_scan_paths:
                    self._json(409, {"error": "no scan image is "
                                              "available yet"})
                    return
                if not sess.lock.acquire(blocking=False):
                    self._json(409, {"busy": True})
                    return
                try:
                    # RE-CHECK under the lock: a withdrawal may have
                    # completed between the gate check and acquisition
                    # — it must never be overwritten, and no paid
                    # generation may run after it
                    if sess.phase not in ("formal_scan",
                                          "formal_init"):
                        self._json(409, {"error": "the session is no "
                                                  "longer scanning"})
                        return
                    sess.phase = "formal_init"
                    t0 = time.monotonic()
                    if sess.main_live is None:
                        # the fresh identity: empty memory, empty clue
                        # and label history, default narrative state, a
                        # separate main/ attempt directory — nothing
                        # from calibration is carried across
                        sess.main_live = LiveG2Session(
                            prompts, sess.bundle.writer_provider(),
                            sess.bundle.chooser_provider(),
                            sess.dir / "main", seed=args.seed)
                        sess.main_prev_labels = None
                        sess.main_update_count = 0
                    live = sess.main_live
                    if live.accepted == 0:
                        # classify the stored scan frames INDEPENDENTLY
                        # (per-frame usability only — no movement or
                        # diversity judgement) and initialize from the
                        # MOST RECENT USABLE one
                        usable_src = None
                        flags = []
                        for pth in sess.formal_scan_paths:
                            f_ = Path(pth)
                            pf_ = frame_preflight(f_.read_bytes())
                            flags.append({
                                "frame": f_.name,
                                "usable": pf_["usable"],
                                "reason": pf_["reason"],
                                "mean_luma": pf_["mean_luma"],
                                "rms_contrast": pf_["rms_contrast"]})
                            if pf_["usable"]:
                                usable_src = f_
                        sess.append_jsonl("timing.jsonl", {
                            "kind": "formal_scan_usability",
                            "preflight_version": PREFLIGHT_VERSION,
                            "frames": flags,
                            "t_server": now_iso()})
                        if usable_src is None:
                            # NO provider call: return to the scan
                            # phase so the participant can point at a
                            # visible area and a replacement frame can
                            # be collected; init then re-runs
                            sess.phase = "formal_scan"
                            last = Path(sess.formal_scan_paths[-1])
                            self._input_unusable(
                                sess, "formal_scan", None,
                                sha256_bytes(last.read_bytes()),
                                {"reason": (flags[-1]["reason"]
                                            or "camera_dark")},
                                now_iso)
                            return
                        src = usable_src
                        try:
                            rec, scan_ms = part2_scan_frame(
                                scan_provider, src, sess.obs_dir,
                                previous_labels=None)
                        except (Part2ScanEmpty,
                                Part2ScanFailed) as exc:
                            sess.phase = "formal_scan"
                            self._input_unusable(
                                sess, "formal_init", None,
                                sha256_bytes(src.read_bytes()),
                                {"reason": ("no_visible_content"
                                            if isinstance(
                                                exc, Part2ScanEmpty)
                                            else "analysis_failed"),
                                 "provider_calls": exc.calls},
                                now_iso)
                            return
                        except RateLimitExhausted:
                            self._rate_limit_failure(
                                sess, "formal_init", now_iso)
                            return
                        self._usable_resumed(sess, now_iso,
                                             in_main=False)
                        obs = observation_from_record(
                            rec, src, sess.obs_dir)
                        sess.main_prev_labels = [
                            c.label for c in obs.candidates]
                        try:
                            out = live.advance(obs)
                        except RateLimitExhausted:
                            self._rate_limit_failure(
                                sess, "formal_init", now_iso)
                            return
                        self._consume_backoff(sess, "formal_init",
                                              False, now_iso)
                        sess.discard_images(obs)
                        init_ms = round(
                            (time.monotonic() - t0) * 1000, 1)
                        begin_to_p1_ms = (
                            int((time.time()
                                 - sess.formal_begin_epoch) * 1000)
                            if sess.formal_begin_epoch else None)
                        src_sha = sha256_bytes(src.read_bytes())
                        # (src_sha before the round-1 provenance row)
                        # round-1 provenance in the SAME shape as
                        # every later round, so the researcher replay
                        # joins rounds 1..15 uniformly — its source is
                        # the most recent formal-scan frame
                        sess.append_jsonl("timing.jsonl", {
                            "kind": "main_tick", "phase": "main",
                            "main_index": 1, "mode": out["mode"],
                            "frame_file": src.name,
                            "frame_sha256": src_sha,
                            "cycle_pace": sess.pace,
                            "saved_pace": sess.pace,
                            "saved_pace_interval_ms":
                                TEMPO_SETTINGS_MS[sess.pace],
                            "t_client_capture": None,
                            "t_client_request_start": None,
                            "t_server_generated": now_iso(),
                            "scan_ms": (round(scan_ms, 1)
                                        if scan_ms is not None
                                        else None),
                            "chooser_ms": out["chooser_ms"],
                            "writer_ms": out["writer_ms"],
                            "refresh_ms": out["refresh_ms"],
                            "server_ms": init_ms,
                            "source": "formal_scan_frame",
                        })
                        sess.append_jsonl("timing.jsonl", {
                            "kind": "formal_init", "phase":
                                "formal_init",
                            "source_frame": src.name,
                            "source_frame_sha256": src_sha,
                            "scan_ms": (round(scan_ms, 1)
                                        if scan_ms is not None
                                        else None),
                            "writer_ms": out["writer_ms"],
                            "init_server_ms": init_ms,
                            "begin_to_passage1_ms": begin_to_p1_ms,
                            "t_server": now_iso()})
                        done_iso = now_iso()
                        if sess.main_started_epoch is None:
                            sess.main_started_epoch = time.time()
                        sess.update_meta(
                            formal_scan_completed_at=done_iso,
                            formal_scan_frames=len(
                                sess.formal_scan_paths),
                            formal_init_at=done_iso,
                            formal_init_server_ms=init_ms,
                            begin_to_passage1_server_ms=begin_to_p1_ms,
                            first_passage_source_frame=src.name,
                            first_passage_source_sha256=src_sha,
                            main_started_at=done_iso,
                            main_started_epoch_ms=int(
                                sess.main_started_epoch * 1000),
                            main_target_updates=sess.main_target,
                            main_update_count=0,
                            saved_pace=sess.pace,
                            saved_pace_interval_ms=(
                                TEMPO_SETTINGS_MS[sess.pace]),
                            main_ceiling_s=PART2_MAIN_CEILING_S,
                        )
                        sess.append_jsonl("events.jsonl", {
                            "type": "main_exploration_started",
                            "phase": "main", "t_server": done_iso})
                    if (live.accepted >= 1
                            and sess.main_started_epoch is None):
                        # SELF-HEAL: passage 1 was generated but a
                        # failure interrupted the bookkeeping — a
                        # retry completes the exploration start
                        # instead of leaving the clock unset
                        heal_iso = now_iso()
                        sess.main_started_epoch = time.time()
                        sess.update_meta(
                            main_started_at=heal_iso,
                            main_started_epoch_ms=int(
                                sess.main_started_epoch * 1000),
                            main_target_updates=sess.main_target,
                            main_update_count=sess.main_update_count,
                            saved_pace=sess.pace,
                            saved_pace_interval_ms=(
                                TEMPO_SETTINGS_MS[sess.pace]),
                            main_ceiling_s=PART2_MAIN_CEILING_S,
                            formal_init_recovered=True,
                        )
                    sess.phase = "main_exploration"
                finally:
                    sess.lock.release()
                self._json(200, {
                    "main_index": 1,
                    "text": sess.main_live.sentences[0],
                    "main_target": sess.main_target,
                    "saved_pace_interval_ms":
                        TEMPO_SETTINGS_MS[sess.pace],
                    "ceiling_ms": PART2_MAIN_CEILING_S * 1000,
                })
                return

            if path == "/api/part2/withdraw":
                # Stop participation: a WITHDRAWAL action, available
                # in any pre-survey phase; never becomes completed
                if sess.phase not in ("scan", "explore",
                                      "ready_to_start", "formal_scan",
                                      "formal_init",
                                      "main_exploration"):
                    self._json(409, {"error": "cannot withdraw now"})
                    return
                with sess.lock:      # let an in-flight tick settle
                    if not sess.live.ended:
                        # the participant-facing practice prefix is
                        # what was actually DISPLAYED — an in-flight
                        # generated-but-unseen sentence stays in
                        # ticks.jsonl as provenance only
                        sess.live.end(displayed=min(
                            sess.calibration_displayed,
                            sess.live.accepted))
                    if sess.main_live is not None \
                            and not sess.main_live.ended:
                        # reconcile with display evidence: a pending
                        # round the participant SAW (confirm was due on
                        # the next request) counts as displayed
                        sess.main_live.end(displayed=min(
                            sess.main_live.accepted,
                            max(sess.main_update_count,
                                sess.main_displayed_hint)))
                    sess.phase = "withdrawn"
                    sess.withdrawn_at = now_iso()
                # preserve uploaded recording chunks per the approved
                # policy (integrity-finalized, clearly withdrawn)
                if sess.rec.total_chunks and not sess.rec.finalized:
                    sess.rec.finalize()
                sess.append_jsonl("events.jsonl", {
                    "type": "withdrawn",
                    "t_server": sess.withdrawn_at})
                sess.update_meta(phase="withdrawn",
                                 withdrawn_at=sess.withdrawn_at)
                # a withdrawal never consumes a COMPLETION place — the
                # place stays open for a replacement participant
                bundle.controller.note_terminal(sess.sid)
                # recorded terminal event -> capacity frees
                lease.release(sess.sid, "withdrawn")
                self._json(200, {"withdrawn": True})
                return

            if path == "/api/part2/end":
                if sess.phase == "withdrawn":
                    self._json(409, {"error": "session withdrawn"})
                    return
                if sess.phase != "main_exploration" \
                        or sess.main_live is None:
                    self._json(409, {"error": "the exploration has "
                                              "not begun"})
                    return
                # confirm the FINAL displayed round (update 15) after
                # its full pace-interval dwell
                cd = q.get("confirm_displayed", [""])[0]
                if cd.isdigit():
                    self._confirm_main_display(sess, int(cd), q,
                                               now_iso)
                if sess.main_update_count < sess.main_target:
                    self._json(409, {
                        "error": "the formal exploration is not "
                                 "complete",
                        "main_update_count": sess.main_update_count,
                        "main_target": sess.main_target})
                    return
                auto_end_at = now_iso()
                sess.append_jsonl("events.jsonl", {
                    "type": "automatic_end_started", "phase": "main",
                    "t_client": q.get("t_end_requested", [None])[0],
                    "t_server": auto_end_at})
                actual_ms = (int((time.time()
                                  - sess.main_started_epoch) * 1000)
                             if sess.main_started_epoch is not None
                             else None)
                with sess.lock:      # wait out any in-flight tick
                    if not sess.main_live.ended:
                        sess.main_live.end(
                            displayed=sess.main_update_count)
                    if not sess.live.ended:
                        sess.live.end(displayed=sess.live.accepted)
                    sess.phase = "survey"
                completed_at = now_iso()
                sess.append_jsonl("events.jsonl", {
                    "type": "main_completed", "phase": "main",
                    "main_update_count": sess.main_update_count,
                    "t_server": completed_at})
                rec_final = (sess.rec.finalize()
                             if sess.rec.total_chunks else None)
                survey_started = now_iso()
                sess.update_meta(
                    automatic_end_started_at=auto_end_at,
                    main_completed_at=completed_at,
                    actual_main_duration_ms=actual_ms,
                    ended_at=completed_at,
                    recording_finalized_at=(
                        rec_final["finalized_at"]
                        if rec_final else None),
                    survey_started_at=survey_started,
                )
                build_replay_manifest(sess.dir)
                self._json(200, {
                    "ended": True,
                    "main_update_count": sess.main_update_count,
                    "actual_main_duration_ms": actual_ms,
                    "recording": ({
                        "segments": len(rec_final["segments"]),
                        "playback_verified":
                            rec_final["playback_verified"],
                        "no_audio_verified":
                            rec_final["no_audio_verified"],
                    } if rec_final else None)})
                return

            if path == "/api/part2/audio":
                if sess.phase != "survey":
                    self._json(409, {"error": "audio is accepted only "
                                              "during the survey"})
                    return
                if sess.survey_done:
                    self._json(409, {"error": "survey already "
                                              "submitted"})
                    return
                blob = self._read_body()
                if len(blob) < 200:
                    self._json(400, {"error": "empty audio"})
                    return
                target = sess.audio_dir / "response.webm"
                target.write_bytes(blob)     # re-record replaces
                target.chmod(0o600)
                sess.audio_uploaded = True
                self._json(200, {"audio_ref": "audio/response.webm",
                                 "bytes": len(blob)})
                return

            if path == "/api/part2/survey":
                if sess.phase == "withdrawn":
                    self._json(409, {"error": "session withdrawn — "
                                              "no survey"})
                    return
                if sess.survey_done:
                    # checked BEFORE the phase gate: a completed field
                    # participant refreshing/retrying must still reach
                    # their completion redirect (idempotent — no second
                    # record and no second completion is counted)
                    if field_mode:
                        # idempotent replay through the SAME ordered
                        # path: a completed session re-receives its
                        # redirect; a failed one stays terminally
                        # failed — nothing counts or releases twice
                        self._finish_after_survey(sess, now_iso,
                                                  resubmit=True)
                        return
                    self._json(409, {"error": "already submitted"})
                    return
                if sess.phase != "survey":
                    self._json(409, {"error": "survey not open"})
                    return
                # a session may NEVER appear complete without its
                # required camera recording
                if (sess.rec.total_chunks == 0
                        or not sess.rec.finalized):
                    self._json(409, {
                        "error": "the required camera recording is "
                                 "missing — this session cannot be "
                                 "completed"})
                    return
                body = json.loads(self._read_body() or b"{}")
                ratings = body.get("ratings") or {}
                bad = [k for k in SURVEY_ITEMS
                       if not (isinstance(ratings.get(k), int)
                               and 1 <= ratings[k] <= 7)]
                if bad:
                    self._json(400, {"error": "missing or invalid "
                                              "ratings",
                                     "items": bad})
                    return
                method = body.get("open_method")
                open_text = str(body.get("open_text") or "").strip()
                if method == "typed":
                    if not open_text:
                        self._json(400, {"error": "a typed response "
                                                  "is required"})
                        return
                elif method == "recorded":
                    if not sess.audio_uploaded:
                        self._json(400, {"error": "no recording was "
                                                  "uploaded"})
                        return
                    open_text = ""
                else:
                    self._json(400, {"error": "choose one response "
                                              "method"})
                    return
                survey_path = sess.dir / "survey.json"
                # a tampered client can never plant a recruitment
                # identifier into a research record
                survey_path.write_text(json.dumps(strip_identifiers({
                    "ratings": {k: ratings[k] for k in SURVEY_ITEMS},
                    "open_method": method,
                    "open_text": open_text,
                    "audio_ref": ("audio/response.webm"
                                  if method == "recorded" else None),
                    "submitted": now_iso(),
                }), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                survey_path.chmod(0o600)
                sess.survey_done = True
                sess.phase = "done"
                # COMPLETION-INTEGRITY ORDER: the stored survey is NOT
                # itself a terminal event. _finish_after_survey runs
                # the full integrity check and persists either the
                # completion record or a durable technical failure
                # BEFORE the capacity lease may release.
                self._finish_after_survey(sess, now_iso,
                                          resubmit=False)
                return

            if path == "/api/part2/event":
                events_path = sess.dir / "events.jsonl"
                if (events_path.exists()
                        and events_path.stat().st_size > 1_000_000):
                    self._json(200, {"ok": False})
                    return
                event = strip_identifiers(
                    json.loads(self._read_body() or b"{}"))
                event["t_server"] = now_iso()
                # the server tracks how many CALIBRATION passages were
                # actually displayed, so Save can finalize the practice
                # lane at exactly that point
                if (event.get("type") == "display"
                        and not sess.calibration_closed):
                    sess.calibration_displayed = max(
                        sess.calibration_displayed,
                        int(event.get("accepted") or 0))
                if event.get("type") == "main_display":
                    with contextlib.suppress(TypeError, ValueError):
                        sess.main_displayed_hint = max(
                            sess.main_displayed_hint,
                            int(event.get("round") or 0))
                line = json.dumps(event, ensure_ascii=False)
                if len(line) > 2000:
                    line = json.dumps({"type": "oversized_event",
                                       "t_server": event["t_server"]})
                with sess.io_lock, events_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                self._json(200, {"ok": True})
                return

            self._json(404, {"error": "not found"})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--runs-dir", default="runs/part2_proto")
    ap.add_argument("--provider", default="fake",
                    choices=["fake", "gemini"],
                    help="'gemini' is a guarded paid path requiring "
                         "ALLOW_PAID_API=1 + --confirm-paid + "
                         "--max-cost-usd + --preview")
    ap.add_argument("--confirm-paid", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--max-paid-sessions", type=int, default=3,
                    help="paid runs: hard cap on sessions that may "
                         "START (the next is refused without a call); "
                         "persisted so a restart never re-arms it")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--max-body-mb", type=int, default=8)
    ap.add_argument("--access-token", default=None,
                    help="participant-preview access token (?k=); "
                         "unset = open localhost testing")
    ap.add_argument("--researcher-token", default=None,
                    help="SEPARATE researcher replay token (?rk=); "
                         "unset = replay surface disabled")
    ap.add_argument("--preview", action="store_true",
                    help="mark every session preview:true "
                         "(researcher preview, not participant data)")
    ap.add_argument("--audience", default="researcher_preview",
                    choices=["researcher_preview", "coauthor_review"],
                    help="who the preview is for; recorded server-side "
                         "only. 'coauthor_review' gets the plain "
                         "participant interface (no banner), refuses "
                         "recruitment identifiers, and issues no "
                         "completion code or redirect")
    # ── production field mode (Prolific) — distinct from preview ──
    ap.add_argument("--field", action="store_true",
                    help="PRODUCTION field mode: real participants via "
                         "a recruitment platform. Mutually exclusive "
                         "with --preview and refuses to start unless "
                         "every field launch requirement is supplied")
    ap.add_argument("--prolific-completion-url", default=None,
                    help="FIELD ONLY: the genuine Prolific completion "
                         "redirect URL, released only to a validated "
                         "completed participant")
    ap.add_argument("--max-completed-sessions", type=int, default=None,
                    help="FIELD ONLY: the explicit target number of "
                         "VALID COMPLETIONS (soft launch: 6). Returned/"
                         "withdrawn/failed sessions never consume a "
                         "completion place")
    ap.add_argument("--max-started-sessions", type=int,
                    default=DEFAULT_FIELD_MAX_STARTED,
                    help="FIELD ONLY: conservative ceiling on total "
                         "session STARTS (completions + replacements) "
                         "so abnormal traffic cannot create unlimited "
                         "paid sessions")
    ap.add_argument("--test-main-duration-s", type=float,
                    default=None,
                    help="AUTOMATED TESTS ONLY; honored only with "
                         "--enable-test-hooks — the clean preview "
                         "always uses the 120 s production duration")
    ap.add_argument("--enable-test-hooks", action="store_true",
                    help="AUTOMATED TESTS ONLY: allows the "
                         "test_delay_ms query on /tick to emulate "
                         "slow generation")
    ap.add_argument("--disable-capacity-lease", action="store_true",
                    help="AUTOMATED TESTS ONLY (multi-session "
                         "harnesses); honored only with "
                         "--enable-test-hooks and always refused in "
                         "field mode")
    ap.add_argument("--max-active-sessions", type=int, default=None,
                    help="bounded active-participant pool size. "
                         "Default 1 (the validated single-participant "
                         "behavior). Field mode REQUIRES an explicit "
                         "value between 1 and 3.")
    ap.add_argument("--prolific-study-id", default=None,
                    help="FIELD ONLY: verify every NEW submission "
                         "against this Prolific study (live API) "
                         "before any identity binding, session, "
                         "lease, frame, model call, or cost")
    ap.add_argument("--prolific-api-base", default=None,
                    help="AUTOMATED TESTS ONLY: override the Prolific "
                         "API base URL (fake local server)")
    ap.add_argument("--prolific-api-token-env",
                    default=PROLIFIC_TOKEN_ENV,
                    help="environment variable holding the Prolific "
                         "API token (read at call time; never "
                         "printed, logged, or persisted)")
    args = ap.parse_args()

    if args.disable_capacity_lease and not args.enable_test_hooks:
        raise SystemExit(
            "REFUSING: --disable-capacity-lease is an automated-test "
            "bypass and requires --enable-test-hooks")

    # the single paid gate: SystemExit before any bind/call if a paid
    # flag is missing. Building the bundle here (not lazily) also loads
    # any prior spend from the ledger so the ceiling can never re-arm.
    # PRODUCTION FIELD GATE first: refuses before any bind/provider/call
    resolve_field_launch(args, dict(os.environ))

    bundle = build_provider_bundle(
        args.provider, args.confirm_paid, args.max_cost_usd,
        dict(os.environ),
        Path(args.runs_dir) / "cost_ledger.jsonl",
        base_url=os.environ.get("GEMINI_OPENAI_BASE") or None,
        max_sessions=args.max_paid_sessions,
        preview=bool(args.preview), field=bool(args.field),
        max_completed=args.max_completed_sessions,
        max_started=args.max_started_sessions,
        max_active=int(args.max_active_sessions or 1))

    if args.field:
        # stamp the root as a FIELD root so a restart may resume it and
        # no preview/coauthor root can ever be reused as one
        root = Path(args.runs_dir)
        root.mkdir(parents=True, exist_ok=True)
        marker = root / FIELD_MARKER
        if not marker.is_file():
            marker.write_text(json.dumps({
                "mode": "field",
                "build_version": PART2_BUILD_VERSION,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            marker.chmod(0o600)

    # loopback-only by construction: there is no bind argument
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 build_handler(args, bundle))
    snap = bundle.controller.snapshot() or {}
    if args.field:
        print("PART II — PRODUCTION FIELD MODE (real Gemini, real "
              "participants, loopback origin)")
        print(f"  ceiling ${snap.get('ceiling_usd')} | already spent "
              f"${snap.get('spent_usd')} | completions "
              f"{snap.get('sessions_completed')}/"
              f"{snap.get('max_completed')} | starts "
              f"{snap.get('sessions_started')}/"
              f"{snap.get('max_started')}")
        print("  researcher replay is DISABLED on this server")
    elif bundle.kind == "paid":
        print(f"PART II — GUARDED PAID PREVIEW ({args.audience}, "
              "real Gemini, loopback only)")
        print(f"  ceiling ${snap.get('ceiling_usd')} | already spent "
              f"${snap.get('spent_usd')} | sessions "
              f"{snap.get('sessions_started')}/{snap.get('max_sessions')}")
    else:
        print(f"PART II PROTOTYPE ({args.audience}, fake providers, "
              "loopback only)")
    print(f"  http://127.0.0.1:{args.port}/part2")
    import contextlib
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
