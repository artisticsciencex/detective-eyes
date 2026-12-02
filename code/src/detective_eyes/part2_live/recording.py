"""Chunked no-audio camera recording + replay manifest for Part II.

The browser uploads the rear-camera MediaRecorder stream in small
ordered chunks DURING the experience (a crash or dropped connection
never destroys the whole session). Chunks are stored owner-only and
never deleted by finalization; on clean completion the per-segment
chunks are concatenated into a continuous recording whose byte
integrity and playback (video stream present, NO audio track) are
verified with the bundled ffmpeg. A session may span multiple
segments when the page reloads mid-exploration (each reload starts a
fresh MediaRecorder, so each segment is an independent container).

The replay manifest joins the recording timeline with the guided-scan
frames, every exact pipeline frame (retained, checksummed), request /
response / display timestamps, accepted updates, pace phase, and
state refreshes — enough to replay the recorded camera view with its
narration and reconstruct which frame caused each update.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

#: Reasonable research-preview recording parameters (client-side).
VIDEO_BITS_PER_SECOND = 2_500_000
CHUNK_TIMESLICE_MS = 3000
MAX_CHUNK_BYTES = 6 * 1024 * 1024

_FRAME_NAME_RE = re.compile(
    r"(?:frame_[0-9]{4}|formal_scan_[0-9]{2})\.jpg")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def probe_video(path: Path) -> dict[str, Any]:
    """Decode-verify a finalized recording: playable, has a video
    stream, has NO audio track. Never raises."""
    exe = _ffmpeg_exe()
    if exe is None:
        return {"ok": False, "reason": "ffmpeg unavailable"}
    try:
        r = subprocess.run(
            [exe, "-v", "info", "-i", str(path), "-f", "null", "-"],
            capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}"}
    info = r.stderr
    has_video = "Video:" in info
    has_audio = "Audio:" in info
    dur = None
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", info)
    if m:
        dur = (int(m.group(1)) * 3600 + int(m.group(2)) * 60
               + float(m.group(3)))
    ok = r.returncode == 0 and has_video and not has_audio
    return {"ok": ok, "has_video": has_video, "has_audio": has_audio,
            "duration_s": dur,
            "decode_clean": r.returncode == 0}


class SessionRecording:
    """Server-side chunk store for one session. Rejects reordering,
    conflicting duplicates, oversized bodies, and uploads after
    finalization; identical-duplicate uploads are idempotent."""

    def __init__(self, session_dir: Path) -> None:
        self.dir = session_dir / "recording"
        self.chunks_dir = self.dir / "chunks"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.dir.chmod(0o700)
        self.meta_path = self.dir / "recording.jsonl"
        #: seg -> {"count": int, "final": bool, "mime": str}
        self.segments: dict[int, dict[str, Any]] = {}
        self.finalized = False
        self._reload()

    def _reload(self) -> None:
        if not self.meta_path.exists():
            return
        for line in self.meta_path.read_text(
                encoding="utf-8").splitlines():
            rec = json.loads(line)
            seg = int(rec["segment"])
            st = self.segments.setdefault(
                seg, {"count": 0, "final": False,
                      "mime": rec.get("mime", "")})
            st["count"] = max(st["count"], int(rec["chunk"]) + 1)
            if rec.get("final"):
                st["final"] = True
        if (self.dir / "recording_final.json").exists():
            self.finalized = True

    def _chunk_path(self, seg: int, n: int) -> Path:
        return self.chunks_dir / f"seg{seg:02d}_chunk{n:05d}.bin"

    def next_segment(self) -> int:
        return (max(self.segments) + 1) if self.segments else 1

    def add_chunk(self, seg: int, n: int, data: bytes, mime: str,
                  t_start: str, t_end: str, final: bool,
                  ) -> dict[str, Any]:
        """Returns {"ok": True, ...} or {"error": ..., "code": int}."""
        if self.finalized:
            return {"error": "recording already finalized",
                    "code": 409}
        if len(data) == 0:
            return {"error": "empty chunk", "code": 400}
        if len(data) > MAX_CHUNK_BYTES:
            return {"error": "chunk too large", "code": 413}
        if seg < 1 or n < 0:
            return {"error": "bad chunk coordinates", "code": 400}
        known = sorted(self.segments)
        if (known and seg not in self.segments
                and seg != known[-1] + 1):
            return {"error": "segment out of order", "code": 409}
        st = self.segments.setdefault(
            seg, {"count": 0, "final": False, "mime": mime})
        digest = sha256_bytes(data)
        if n < st["count"]:
            existing = self._chunk_path(seg, n)
            if (existing.exists()
                    and sha256_bytes(existing.read_bytes()) == digest):
                return {"ok": True, "duplicate": True,
                        "sha256": digest}
            return {"error": "conflicting duplicate chunk",
                    "code": 409}
        if n != st["count"]:
            return {"error": f"chunk out of order (expected "
                             f"{st['count']}, got {n})", "code": 409}
        if st["final"]:
            return {"error": "segment already closed", "code": 409}
        path = self._chunk_path(seg, n)
        path.write_bytes(data)
        path.chmod(0o600)
        st["count"] += 1
        if final:
            st["final"] = True
        entry = {
            "segment": seg, "chunk": n, "mime": mime,
            "t_client_start": t_start, "t_client_end": t_end,
            "bytes": len(data),
            "t_server": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sha256": digest, "final": final,
        }
        with self.meta_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.meta_path.chmod(0o600)
        return {"ok": True, "segment": seg, "chunk": n,
                "sha256": digest}

    @property
    def total_chunks(self) -> int:
        return sum(s["count"] for s in self.segments.values())

    def finalize(self) -> dict[str, Any]:
        """Concatenate each segment's chunks into a continuous
        recording, verify byte integrity, then decode-verify playback
        and the ABSENCE of an audio track. Chunks are preserved."""
        if self.finalized:
            loaded: dict[str, Any] = json.loads(
                (self.dir / "recording_final.json").read_text(
                    encoding="utf-8"))
            return loaded
        segments_out: list[dict[str, Any]] = []
        for seg in sorted(self.segments):
            st = self.segments[seg]
            ext = ".mp4" if "mp4" in str(st.get("mime", "")) else ".webm"
            out_path = self.dir / f"segment_{seg:02d}{ext}"
            hasher = hashlib.sha256()
            total = 0
            with out_path.open("wb") as out:
                for n in range(int(st["count"])):
                    data = self._chunk_path(seg, n).read_bytes()
                    out.write(data)
                    hasher.update(data)
                    total += len(data)
            out_path.chmod(0o600)
            # byte integrity: the concatenation equals the chunk sum
            ok_bytes = out_path.stat().st_size == total
            # lossless remux (-c copy) writes duration + seek cues a
            # streamed MediaRecorder container lacks, so the
            # researcher replay can seek; the original concatenation
            # and every chunk are preserved unchanged
            seekable_name: str | None = None
            exe = _ffmpeg_exe()
            if exe is not None:
                seek_path = self.dir / (
                    f"segment_{seg:02d}_seekable{ext}")
                try:
                    r = subprocess.run(
                        [exe, "-v", "error", "-y", "-i",
                         str(out_path), "-c", "copy",
                         str(seek_path)],
                        capture_output=True, timeout=120)
                    if r.returncode == 0 and seek_path.stat().st_size:
                        seek_path.chmod(0o600)
                        seekable_name = seek_path.name
                    else:
                        seek_path.unlink(missing_ok=True)
                except (OSError, subprocess.TimeoutExpired):
                    seek_path.unlink(missing_ok=True)
            meta_rows = [
                json.loads(line) for line in
                self.meta_path.read_text(encoding="utf-8").splitlines()
                if json.loads(line)["segment"] == seg]
            segments_out.append({
                "segment": seg,
                "file": out_path.name,
                "seekable_file": seekable_name,
                "mime": st.get("mime", ""),
                "chunks": st["count"],
                "interrupted": not st["final"],
                "bytes": total,
                "sha256": hasher.hexdigest(),
                "bytes_integrity_ok": ok_bytes,
                "t_client_start": (meta_rows[0]["t_client_start"]
                                   if meta_rows else None),
                "t_client_end": (meta_rows[-1]["t_client_end"]
                                 if meta_rows else None),
                "probe": probe_video(out_path),
            })
        final = {
            "finalized_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "segments": segments_out,
            "total_chunks": self.total_chunks,
            "playback_verified": bool(segments_out) and all(
                s["probe"].get("ok") and s["bytes_integrity_ok"]
                for s in segments_out),
            "no_audio_verified": bool(segments_out) and all(
                s["probe"].get("has_audio") is False
                for s in segments_out),
        }
        out_meta = self.dir / "recording_final.json"
        out_meta.write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        out_meta.chmod(0o600)
        self.finalized = True
        return final


def _interval_summary(main_updates: list[dict[str, Any]],
                      minimum_ms: int | None) -> dict[str, Any]:
    """Summarise ACTUAL inter-display intervals from the client display
    epochs (the real display events). An interval longer than the
    selected minimum is EXPECTED latency-aware behavior — the gap is
    ``max(minimum, generation readiness)`` — never a protocol
    violation."""
    epochs: list[int | None] = []
    for u in sorted(main_updates, key=lambda r: r.get("round") or 0):
        v = u.get("t_client_display")
        if v is None:
            epochs.append(None)
            continue
        try:
            epochs.append(int(v))
        except (TypeError, ValueError):
            epochs.append(None)
    ivals = [b - a
             for a, b in itertools.pairwise(epochs)
             if a is not None and b is not None and b >= a]
    if not ivals:
        return {"count": 0,
                "minimum_display_duration_ms": minimum_ms}
    ordered = sorted(ivals)
    n = len(ordered)
    median = (float(ordered[n // 2]) if n % 2
              else (ordered[n // 2 - 1] + ordered[n // 2]) / 2)
    over = ([i for i in ivals if i > minimum_ms]
            if minimum_ms else [])
    return {
        "count": n,
        "min_ms": min(ivals),
        "max_ms": max(ivals),
        "median_ms": median,
        "minimum_display_duration_ms": minimum_ms,
        "intervals_over_minimum": len(over),
        "all_at_least_minimum": minimum_ms is not None and all(
            i >= minimum_ms for i in ivals),
    }


def build_replay_manifest(session_dir: Path) -> dict[str, Any]:
    """Join every stored record into one replay manifest that maps the
    recording timeline to scan frames, exact pipeline frames, request/
    response/display timestamps, accepted updates, pace phase, state
    refreshes, and the end time. No participant identifiers."""

    def rows(name: str) -> list[dict[str, Any]]:
        p = session_dir / name
        if not p.exists():
            return []
        return [json.loads(line) for line in
                p.read_text(encoding="utf-8").splitlines()]

    ticks = [r for r in rows("attempt-001/ticks.jsonl")
             if r.get("type") == "sentence"]
    timing = {r["tick"]: r for r in rows("timing.jsonl")
              if r.get("kind") == "tick"}
    scan_rows = [r for r in rows("timing.jsonl")
                 if r.get("kind") == "scan_frame"]
    events = rows("events.jsonl")
    displays = {e["tick"]: e for e in events
                if e.get("type") == "display"}
    paces = [e for e in events
             if e.get("type") in ("pace_change", "pace_saved")]
    refreshes: list[dict[str, Any]] = []
    session_meta = json.loads(
        (session_dir / "session.json").read_text(encoding="utf-8"))
    final_rec: dict[str, Any] = {}
    rec_meta = session_dir / "recording" / "recording_final.json"
    if rec_meta.exists():
        final_rec = json.loads(rec_meta.read_text(encoding="utf-8"))
    # ── CALIBRATION lane (practice): attempt-001 + timing "tick" ──
    calibration: list[dict[str, Any]] = []
    for t in ticks:
        tm = timing.get(t["tick"], {})
        de = displays.get(t["tick"], {})
        if tm.get("refresh_ms") is not None:
            refreshes.append({"before_tick": t["tick"],
                              "refresh_ms": tm.get("refresh_ms")})
        calibration.append({
            "phase": "calibration",
            "tick": t["tick"],
            "mode": t["mode"],
            "sentence": t["sentence"],
            "frame_file": tm.get("frame_file"),
            "frame_sha256": tm.get("frame_sha256"),
            "source": tm.get("source"),
            "cycle_pace": tm.get("cycle_pace"),
            "t_client_capture": tm.get("t_client_capture"),
            "t_client_request_start": tm.get("t_client_request_start"),
            "t_server_received": tm.get("t_server_received"),
            "t_display": de.get("t_display"),
            "display_interval_ms": de.get("display_interval_ms"),
            "capture_to_display_ms": de.get("capture_to_display_ms"),
        })
    # ── FORMAL MAIN lane (the analyzed 15 rounds) ─────────────────
    main_ticks = {r["main_index"]: r for r in rows("timing.jsonl")
                  if r.get("kind") == "main_tick"}
    main_disp = {r["main_index"]: r for r in rows("timing.jsonl")
                 if r.get("kind") == "main_displayed"}
    main_sent = {r["tick"]: r for r in
                 rows("main/attempt-001/ticks.jsonl")
                 if r.get("type") == "sentence"}
    main_updates: list[dict[str, Any]] = []
    for idx in sorted(set(main_ticks) & set(main_disp)):
        mt = main_ticks[idx]
        md = main_disp[idx]
        ms = main_sent.get(idx, {})
        main_updates.append({
            "phase": "main",
            "round": idx,
            "mode": mt.get("mode") or ms.get("mode"),
            "sentence": ms.get("sentence") or mt.get("text"),
            "frame_file": mt.get("frame_file"),
            "frame_sha256": mt.get("frame_sha256"),
            "saved_pace": mt.get("saved_pace"),
            "saved_pace_interval_ms": mt.get("saved_pace_interval_ms"),
            "t_client_capture": mt.get("t_client_capture"),
            "t_client_request_start": mt.get("t_client_request_start"),
            "t_server_generated": mt.get("t_server_generated"),
            "t_client_display": md.get("t_client_display"),
            "t_server_display_confirmed":
                md.get("t_server_display_confirmed"),
        })
    phases = {
        "scan_started": (scan_rows[0].get("t_server_received")
                         if scan_rows else None),
        "pace_setup_started": (
            ticks[0].get("t_server_received")
            if ticks else None) or (
            timing.get(1, {}).get("t_server_received")),
        "pace_saved_at": session_meta.get("pace_saved_at"),
        "ready_to_start_at": session_meta.get("ready_to_start_at"),
        # the GUI-first formal-flow boundaries (2026-08-02)
        "formal_begin_at": session_meta.get("formal_begin_at"),
        "formal_scan_completed_at":
            session_meta.get("formal_scan_completed_at"),
        "formal_init_at": session_meta.get("formal_init_at"),
        "main_started_at": session_meta.get("main_started_at"),
        "main_started_epoch_ms":
            session_meta.get("main_started_epoch_ms"),
        # DISTINCT final-update timing: the participant DISPLAY time
        # (client epoch, authoritative for dwell) vs the later SERVER
        # confirmation/event time. Server confirmation is never labeled
        # as a display time.
        "main_final_update_client_display_epoch_ms":
            session_meta.get(
                "main_final_update_client_display_epoch_ms"),
        "main_final_update_confirmed_at":
            session_meta.get("main_final_update_confirmed_at"),
        "main_final_update_server_event_at":
            session_meta.get("main_final_update_server_event_at"),
        # backward-compat: historical sessions stored only this
        # ambiguous server-confirmation field
        "main_final_update_displayed_at":
            session_meta.get("main_final_update_displayed_at"),
        "automatic_end_started_at":
            session_meta.get("automatic_end_started_at"),
        "main_completed_at": session_meta.get("main_completed_at"),
        "recording_finalized_at": final_rec.get("finalized_at"),
        "survey_started_at": session_meta.get("survey_started_at"),
    }
    manifest = {
        "session": session_meta.get("session_id"),
        "preview": session_meta.get("preview", False),
        "created": session_meta.get("created"),
        "saved_pace": session_meta.get("saved_pace"),   # internal enum
        "saved_pace_label": session_meta.get("saved_pace_label"),
        # the selected value is a MINIMUM display/dwell duration, not a
        # promised inter-passage interval
        "minimum_display_duration_ms": (
            session_meta.get("minimum_display_duration_ms")
            or session_meta.get("saved_pace_interval_ms")),
        "saved_pace_interval_ms":
            session_meta.get("saved_pace_interval_ms"),
        "pace_saved_at": session_meta.get("pace_saved_at"),
        "main_target_updates": session_meta.get("main_target_updates"),
        "calibration_update_count":
            session_meta.get("calibration_update_count"),
        "main_update_count": session_meta.get("main_update_count"),
        "actual_main_duration_ms":
            session_meta.get("actual_main_duration_ms"),
        # actual achieved cadence (from real display events); intervals
        # over the minimum are expected latency-aware behavior
        "interval_summary": _interval_summary(
            main_updates,
            session_meta.get("minimum_display_duration_ms")
            or session_meta.get("saved_pace_interval_ms")),
        "ceiling_reached": session_meta.get("ceiling_reached", False),
        "phases": phases,
        "pace_events": paces,
        "video": {
            "segments": final_rec.get("segments", []),
            "playback_verified": final_rec.get("playback_verified"),
            "no_audio_verified": final_rec.get("no_audio_verified"),
        },
        "scan_frames": [
            {"n": r.get("scan_index"),
             "frame_file": r.get("frame_file"),
             "frame_sha256": r.get("frame_sha256"),
             "t_server": r.get("t_server_received")}
            for r in scan_rows],
        "calibration_updates": calibration,
        "main_updates": main_updates,
        "state_refreshes": refreshes,
        "ended_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out = session_dir / "replay_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)
                   + "\n", encoding="utf-8")
    out.chmod(0o600)
    return manifest


def safe_frame_name(name: str) -> bool:
    return bool(_FRAME_NAME_RE.fullmatch(name))


__all__ = [
    "CHUNK_TIMESLICE_MS",
    "MAX_CHUNK_BYTES",
    "VIDEO_BITS_PER_SECOND",
    "SessionRecording",
    "build_replay_manifest",
    "probe_video",
    "safe_frame_name",
    "sha256_bytes",
]
