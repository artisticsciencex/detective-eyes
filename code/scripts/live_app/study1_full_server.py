#!/usr/bin/env python3
"""Standalone confirmatory N=48 study server (study1-full-n48-v1),
isolated from the pilot server and every canonical namespace.

Serves ONLY:
  GET  /study1-full                       the participant page
  GET  /study1-full/media/<name>          pre-encoded study video
  POST /api/study1-full/start|resume|preference|attention|event|answers

48-slot manifest assignment (atomic; preview never consumes a slot;
preview records live in an ISOLATED preview subtree). No researcher
controls, no reopen endpoint (reopen is a local-only CLI), no live
generation, nothing else served. Consent gates all record creation.

Local preview:
  uv run python scripts/live_app/study1_full_server.py \
      --bundle runs/study1_full/n48-v1/fake_bundle/bundle.json \
      --prolific-code [redacted-code] --access-token <token>
"""

from __future__ import annotations

import argparse
import hmac
import json
import re
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))

from detective_eyes.study1_full.manifest import build_manifest  # noqa: E402
from detective_eyes.study1_full.study import (  # noqa: E402
    FullAssignments,
    attention_payload,
    blinded_answers,
    build_identity_record,
    build_session_secret,
    full_participant_payload,
    grade_full_answers,
    load_full_bundle,
    preference_matches,
    validate_full_answers,
    validate_full_consent,
    validate_full_preference,
)

STATIC = Path(__file__).resolve().parent / "static"
PAGE = STATIC / "study1_full.html"
SESSION_ID_RE = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
PID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
POLITE_UNAVAILABLE = (
    "Thank you for your interest! All study places are currently in "
    "progress with other participants, so a new session cannot be "
    "started right now. Please return your submission on Prolific "
    "(\"Stop without completing\" then \"Return submission\") — you "
    "will not be penalized.")
POLITE_FULL = (
    "Thank you for your interest! This study has already reached its "
    "full number of participants, so no further sessions can be "
    "started. Please return your submission on Prolific — you will "
    "not be penalized.")
POLITE_DUPLICATE = (
    "Our records show this Prolific ID has already completed this "
    "study, so a second session cannot be started. If you believe "
    "this is an error, please message the researcher on Prolific.")
POLITE_DISPLACED = (
    "This session can no longer be completed because it was recorded "
    "as returned on Prolific. Your earlier answers are preserved. "
    "Please message the researcher on Prolific if you believe this "
    "is an error.")


class _RequestHandled(Exception):
    """A complete HTTP response was already written."""


def build_handler(args: argparse.Namespace,
                  ) -> type[BaseHTTPRequestHandler]:
    bundle = load_full_bundle(Path(args.bundle))
    clip_ids = tuple(sorted(bundle["clips"]))
    assert len(clip_ids) == 4
    manifest = build_manifest(clip_ids)  # validates every invariant
    root = Path(args.bundle).resolve().parent / "participants"

    def tree(base: Path) -> dict[str, Path]:
        dirs = {"identities": base / "identities",
                "sessions": base / "sessions",
                "responses": base / "responses"}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    live = tree(root)
    preview = tree(root / "preview")   # isolated preview subtree
    assignments = FullAssignments(root / "assignments.json", manifest)
    salt_path = root / "shuffle_salt.txt"
    if not salt_path.exists():
        salt_path.write_text(secrets.token_hex(16), encoding="utf-8")
    salt = salt_path.read_text(encoding="utf-8").strip()
    test_rate = (float(args.test_accelerate)
                 if args.test_accelerate
                 and bundle["provider_kind"] != "paid" else None)
    write_lock = threading.Lock()
    media_names = {bundle["clips"][c]["video"] for c in bundle["clips"]}

    def dirs_for(sid: str) -> dict[str, Path] | None:
        if not SESSION_ID_RE.fullmatch(sid):
            return None
        for t in (live, preview):
            if (t["sessions"] / sid / "record.json").exists():
                return t
        return None

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, fmt: str, *a: object) -> None:
            pass  # identifiers never reach routine logs

        def _authorized(self) -> bool:
            if not args.access_token:
                return True
            supplied = parse_qs(
                urlparse(self.path).query).get("k", [""])[0]
            return hmac.compare_digest(supplied, args.access_token)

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
            self.send_header("Cache-Control",
                             "private, max-age=86400")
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
            if not self._authorized():
                self._json(403, {"error": "missing or bad access "
                                          "token"})
                return
            url = urlparse(self.path)
            if url.path in ("/study1-full", "/study1-full/"):
                body = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type",
                                 "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if url.path.startswith("/study1-full/media/"):
                name = Path(url.path.rsplit("/", 1)[1]).name
                target = (Path(args.bundle).resolve().parent
                          / "media" / name)
                if name in media_names and target.is_file():
                    self._send_file_ranged(target, "video/mp4")
                else:
                    self._json(404, {"error": "not found"})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._json(403, {"error": "missing or bad access "
                                          "token"})
                return
            url = urlparse(self.path)
            try:
                if url.path.startswith("/api/study1-full/"):
                    self._full_post(url)
                else:
                    self._json(404, {"error": "not found"})
            except _RequestHandled:
                return
            except Exception:
                import traceback
                with (root / "server_errors.log").open(
                        "a", encoding="utf-8") as fh:
                    fh.write(
                        f"--- {time.strftime('%Y-%m-%dT%H:%M:%S')} "
                        f"{url.path}\n" + traceback.format_exc()
                        + "\n")
                self._json(500, {"error": "internal server error — "
                                          "please retry"})

        def _start_payload(self, secret: dict) -> dict:
            public = full_participant_payload(bundle, secret)
            if test_rate:
                public["test_rate"] = test_rate
            return public

        def _full_post(self, url: object) -> None:
            q = parse_qs(url.query)  # type: ignore[attr-defined]
            path = url.path  # type: ignore[attr-defined]
            if path == "/api/study1-full/start":
                body = json.loads(self._read_body() or b"{}")
                consent_error = validate_full_consent(body)
                if consent_error:
                    self._json(400, {"error": consent_error})
                    return
                pid = q.get("PROLIFIC_PID", [""])[0]
                if pid.strip() and pid != "{{%PROLIFIC_PID%}}" \
                        and not PID_RE.fullmatch(pid):
                    self._json(400, {"error": "invalid participant "
                                              "identifier"})
                    return
                preview_slot = None
                if q.get("preview_slot", [""])[0].isdigit():
                    preview_slot = int(q["preview_slot"][0])
                sid = (time.strftime("%Y%m%d-%H%M%S")
                       + f"-{uuid.uuid4().hex[:6]}")
                slot, is_preview, refusal = assignments.assign(
                    pid, sid, preview_slot=preview_slot)
                if refusal == "temporarily_unavailable":
                    self._json(409, {"refusal": "unavailable",
                                     "message": POLITE_UNAVAILABLE})
                    return
                if refusal == "study_full":
                    self._json(409, {"refusal": "full",
                                     "message": POLITE_FULL})
                    return
                if refusal == "already_participated":
                    self._json(409, {"refusal": "duplicate",
                                     "message": POLITE_DUPLICATE})
                    return
                if refusal == "displaced":
                    self._json(409, {"refusal": "displaced",
                                     "message": POLITE_DISPLACED})
                    return
                secret = build_session_secret(
                    bundle, slot, sid, f"{salt}:{sid}")
                t = preview if is_preview else live
                sdir = t["sessions"] / sid
                sdir.mkdir(parents=True)
                (t["responses"] / sid).mkdir(parents=True)
                (sdir / "record.json").write_text(json.dumps({
                    "session_id": sid, "preview": is_preview,
                    "user_agent": self.headers.get("User-Agent", ""),
                    "secret": secret,
                }, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                (t["identities"] / f"{sid}.json").write_text(
                    json.dumps(build_identity_record(
                        sid, pid, is_preview, body["consent"],
                        time.strftime("%Y-%m-%dT%H:%M:%S"),
                        prolific_study_id=q.get("STUDY_ID", [""])[0],
                        prolific_session_id=q.get(
                            "SESSION_ID", [""])[0],
                    ), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                self._json(200, {"session": sid,
                                 **self._start_payload(secret)})
                return

            sid = q.get("session", [""])[0]
            t = dirs_for(sid)
            if t is None:
                self._json(404, {"error": "unknown session"})
                return
            sdir = t["sessions"] / sid
            rdir = t["responses"] / sid
            record = json.loads((sdir / "record.json").read_text(
                encoding="utf-8"))
            secret = record["secret"]
            lock_path = sdir / "preference.json"

            def _displaced_live_session() -> bool:
                """A LIVE session whose PID was displaced by an audited
                slot reopen (participant returned on Prolific). Such a
                session is blocked from every state-changing endpoint
                and from the completion code, while its partial files
                stay untouched. Preview sessions never match; completed
                PIDs are never displaced, so idempotent resubmission of
                the already-finished 46 is unaffected."""
                if record.get("preview"):
                    return False
                ident_path = t["identities"] / f"{sid}.json"
                if not ident_path.exists():
                    return False
                pid = str(json.loads(ident_path.read_text(
                    encoding="utf-8")).get("prolific_pid", ""))
                return bool(pid) and assignments.is_displaced(pid)

            def _refuse_displaced() -> None:
                self._json(409, {"refusal": "displaced",
                                 "message": POLITE_DISPLACED})

            if path == "/api/study1-full/resume":
                self._json(200, {"session": sid,
                                 **self._start_payload(secret)})
                return
            if path == "/api/study1-full/preference":
                if _displaced_live_session():
                    _refuse_displaced()
                    return
                if lock_path.exists():
                    locked = json.loads(lock_path.read_text(
                        encoding="utf-8"))
                    self._json(200, {
                        "locked": True, "already": True,
                        "lock": {k: locked.get(k, "") for k in
                                 ("best", "worst", "compare_choice",
                                  "best_why", "disconnect_comment")}})
                    return
                lock = json.loads(self._read_body() or b"{}")
                lock_error = validate_full_preference(lock)
                if lock_error:
                    self._json(400, {"error": lock_error})
                    return
                with write_lock:
                    if lock_path.exists():
                        locked = json.loads(lock_path.read_text(
                            encoding="utf-8"))
                        self._json(200, {
                            "locked": True, "already": True,
                            "lock": {k: locked.get(k, "") for k in
                                     ("best", "worst",
                                      "compare_choice", "best_why",
                                      "disconnect_comment")}})
                        return
                    tmp = lock_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps({
                        "best": lock["best"], "worst": lock["worst"],
                        "compare_choice": lock["compare_choice"],
                        "best_why": str(lock["best_why"]).strip(),
                        "disconnect_comment": str(
                            lock.get("disconnect_comment")
                            or "").strip(),
                        "locked_at": time.strftime(
                            "%Y-%m-%dT%H:%M:%S"),
                    }, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
                    tmp.replace(lock_path)
                self._json(200, {"locked": True})
                return
            if path == "/api/study1-full/attention":
                if _displaced_live_session():
                    _refuse_displaced()
                    return
                if not lock_path.exists():
                    self._json(409, {"error": "preference not "
                                              "locked"})
                    return
                self._json(200, attention_payload(bundle, secret))
                return
            if path == "/api/study1-full/event":
                events_path = rdir / "events.jsonl"
                if (events_path.exists()
                        and events_path.stat().st_size > 1_000_000):
                    self._json(200, {"ok": False})
                    return
                event = json.loads(self._read_body() or b"{}")
                event["t_server"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%S")
                line = json.dumps(event, ensure_ascii=False)
                if len(line) > 2000:
                    line = json.dumps({
                        "type": "oversized_event",
                        "t_server": event["t_server"]})
                with events_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                self._json(200, {"ok": True})
                return
            if path == "/api/study1-full/answers":
                # A displaced (returned) session must never receive the
                # completion code or write answers. Completed sessions
                # are never displaced, so their idempotent resubmission
                # (answers.json already present) is reached below.
                if _displaced_live_session():
                    _refuse_displaced()
                    return
                code = args.prolific_code or "[redacted-code]"
                answers_path = rdir / "answers.json"
                if answers_path.exists():
                    self._json(200, {
                        "code": code,
                        "redirect": args.prolific_redirect,
                        "resubmit": True})
                    return
                identity = json.loads(
                    (t["identities"] / f"{sid}.json").read_text(
                        encoding="utf-8"))
                pid = str(identity["prolific_pid"])
                if (not record.get("preview")
                        and assignments.is_completed(pid)):
                    self._json(200, {
                        "code": code,
                        "redirect": args.prolific_redirect,
                        "resubmit": True})
                    return
                payload = json.loads(self._read_body() or b"{}")
                answer_error = validate_full_answers(
                    payload,
                    int(secret.get("attention_n_options", 3)))
                if answer_error:
                    self._json(400, {"error": answer_error})
                    return
                if not lock_path.exists():
                    self._json(400, {"error": "preference not "
                                              "locked"})
                    return
                lock = json.loads(lock_path.read_text(
                    encoding="utf-8"))
                if not preference_matches(lock, payload):
                    self._json(400, {
                        "error": "submission does not match the "
                                 "locked preference"})
                    return
                now = time.strftime("%Y-%m-%dT%H:%M:%S")
                blinded = blinded_answers(payload)
                blinded["submitted"] = now
                # ATOMIC persist BEFORE any completion counting or
                # code release — the completion code exists only
                # after this rename succeeds
                tmp = answers_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(
                    blinded, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                tmp.replace(answers_path)
                graded = grade_full_answers(secret, payload)
                graded["preview"] = record.get("preview", False)
                graded["submitted"] = now
                (rdir / "deblinded.json").write_text(json.dumps(
                    graded, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
                if not record.get("preview"):
                    assignments.complete(sid, pid)
                self._json(200, {
                    "code": code,
                    "redirect": args.prolific_redirect})
                return
            self._json(404, {"error": "not found"})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True,
                    help="runs/study1_full/.../bundle.json")
    ap.add_argument("--bind", default="127.0.0.1",
                    help="listen address; SECURE DEFAULT is "
                         "loopback-only")
    ap.add_argument("--port", type=int, default=8853)
    ap.add_argument("--access-token", default=None)
    ap.add_argument("--prolific-code", default=None,
                    help="launch configuration; the real code is "
                         "supplied ONLY at genuine launch")
    ap.add_argument("--prolific-redirect", default=None)
    ap.add_argument("--max-body-mb", type=int, default=2)
    ap.add_argument("--test-accelerate", type=float, default=None,
                    help="playback multiplier for AUTOMATED "
                         "fake-bundle tests ONLY; ignored for paid "
                         "bundles; never for human walkthroughs")
    args = ap.parse_args()

    bundle = load_full_bundle(Path(args.bundle))
    if bundle["provider_kind"] != "paid":
        print("=" * 62)
        print("  WARNING: serving a FAKE fixture bundle — local "
              "walkthrough only.")
        print("=" * 62)
    server = ThreadingHTTPServer((args.bind, args.port),
                                 build_handler(args))
    token = f"?k={args.access_token}" if args.access_token else ""
    print(f"study1-full: http://127.0.0.1:{args.port}"
          f"/study1-full{token} (bound to {args.bind})")
    import contextlib
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
