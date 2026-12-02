"""Timeline + causality guard for the story-harness lane.

Frame timestamps come from each clip's frames_full extraction record
(``frames[].time_s`` — real extraction data, never inferred from
filenames). The visual-affordance ledger is built deterministically from
the frozen ``data/observations_llm_e`` scan records ONLY; no model text
ever enters it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .state import LedgerEntry, VisualLedger, sha256_text

OBS_WINDOW_S = 8.0
SOURCE_WINDOW_S = 192.0
SENTENCES_TOTAL = 46

CLIPS = ("aria_g2_walk", "personal_4214", "personal_4216", "personal_4217")
CONFIGS = ("H4", "H8", "E4", "E8")
REPLICATES = (1001, 2002, 3003)


def beat_schedule(cadence_s: int) -> list[float]:
    """Beat output times inside the 184-s narration period."""
    if cadence_s == 4:
        return [float(t) for t in range(8, 192, 4)]      # 46 beats
    if cadence_s == 8:
        return [float(t) for t in range(8, 192, 8)]      # 23 beats
    raise ValueError(f"unsupported cadence: {cadence_s}")


def config_parts(config: str) -> tuple[str, int]:
    """'H4' -> ('H', 4); validates the configuration id."""
    if config not in CONFIGS:
        raise ValueError(f"unknown configuration: {config}")
    return config[0], int(config[1])


class FutureFrameError(RuntimeError):
    """A generation step asked for observations beyond its output time."""


class FrameRef:
    """One extracted frame: real timestamp + repo-relative path + sha256
    (all from the frozen extraction manifest — never filename-inferred)."""

    __slots__ = ("rel_path", "sha256", "time_s")

    def __init__(self, time_s: float, rel_path: str, sha256: str) -> None:
        self.time_s = time_s
        self.rel_path = rel_path
        self.sha256 = sha256

    def abs_path(self, repo: Path) -> Path:
        return repo / self.rel_path

    def meta(self) -> dict[str, object]:
        return {"path": self.rel_path, "time_s": self.time_s,
                "sha256": self.sha256}


def load_frames(repo: Path, clip_id: str) -> list[FrameRef]:
    extraction = json.loads(
        (repo / "data" / "frames_full" / clip_id / "extraction.json")
        .read_text(encoding="utf-8"))
    frames = [
        FrameRef(
            time_s=float(f["time_s"]),
            rel_path=f"data/frames_full/{clip_id}/{f['file']}",
            sha256=str(f["sha256"]),
        )
        for f in extraction["frames"]
        if float(f["time_s"]) < SOURCE_WINDOW_S
    ]
    frames.sort(key=lambda f: f.time_s)
    return frames


def frames_manifest_hash(frames: list[FrameRef]) -> str:
    """The frame-manifest digest: binds each frame's FILENAME, real
    TIMESTAMP, and CONTENT hash as ordered triples — not just the
    concatenated content hashes — so renaming, re-timing, or remapping
    frames changes identity even when the hash strings are preserved."""
    return sha256_text(json.dumps(
        [[Path(f.rel_path).name, f.time_s, f.sha256] for f in frames],
        sort_keys=True))


def verify_frames(repo: Path, frames: list[FrameRef]) -> None:
    """Byte-verify every frame against its extraction-manifest sha256.

    The extraction manifest CLAIMS each frame's hash; this recomputes
    the hash of the actual bytes that would be attached to provider
    calls, so a swapped jpg can never be sent even when the manifest is
    untouched. Raises ValueError on the first mismatch."""
    for f in frames:
        actual = hashlib.sha256(
            f.abs_path(repo).read_bytes()).hexdigest()
        if actual != f.sha256:
            raise ValueError(
                f"frame byte mismatch: {f.rel_path} does not match its "
                "extraction-manifest sha256 (frame content tampered)")


def frames_at_or_before(frames: list[FrameRef], time_s: float,
                        last_n: int | None = None) -> list[FrameRef]:
    """Causally valid frames only; asking for later frames is impossible
    by construction, and the audit re-checks every recorded call."""
    view = [f for f in frames if f.time_s <= time_s]
    return view if last_n is None else view[-last_n:]


def seed_frames(frames: list[FrameRef]) -> list[FrameRef]:
    """Initialization frames: everything at or before the 8-s window
    (normally 0, 4, and 8 seconds)."""
    return frames_at_or_before(frames, OBS_WINDOW_S)


def beat_frames(frames: list[FrameRef],
                beat_time_s: float) -> tuple[FrameRef, FrameRef | None]:
    """(current, previous): the two most recent frames at or before the
    simulated beat time."""
    view = frames_at_or_before(frames, beat_time_s, last_n=2)
    if not view:
        raise FutureFrameError(
            f"no frame at or before {beat_time_s}s")
    current = view[-1]
    previous = view[-2] if len(view) > 1 else None
    return current, previous


def build_ledger(repo: Path, clip_id: str,
                 obs_dir: Path | None = None) -> VisualLedger:
    """Deterministic ledger from frozen scan records. ``obs_dir`` lets
    the caller supply the VERIFIED dataset root (the tree whose hash
    was just checked), so verification and use can never diverge; the
    default is the canonical frozen location."""
    extraction = json.loads(
        (repo / "data" / "frames_full" / clip_id / "extraction.json")
        .read_text(encoding="utf-8"))
    time_by_file = {
        str(f["file"]): float(f["time_s"]) for f in extraction["frames"]
    }
    if obs_dir is None:
        obs_dir = repo / "data" / "observations_llm_e" / clip_id
    entries: list[LedgerEntry] = []
    for rec_path in sorted(obs_dir.glob("frame_*.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        frame_file = str(rec["frame"])
        if frame_file not in time_by_file:
            continue
        time_s = time_by_file[frame_file]
        if time_s >= SOURCE_WINDOW_S:
            continue
        cands = rec.get("candidates", [])
        entries.append(LedgerEntry(
            time_s=time_s,
            frame_file=frame_file,
            labels=[str(c.get("label", "")) for c in cands],
            negatives=[str(x) for x in rec.get("negative_facts", [])],
            occlusions=[str(x) for x in rec.get("occlusions", [])],
            changes=[
                f"{c.get('name', '?')} ({c.get('change', '?')})"
                for c in rec.get("changes", [])
            ],
            confidences=[float(c.get("det_score", 0.0)) for c in cands],
            source_record=rec_path.name,
        ))
    entries.sort(key=lambda e: e.time_s)
    return VisualLedger(clip_id=clip_id, entries=entries)


def ledger_view(ledger: VisualLedger, until_s: float,
                requested_s: float | None = None) -> list[LedgerEntry]:
    """The ONLY sanctioned read path: observations at or before the
    simulated output time. Asking beyond it is a hard failure."""
    if requested_s is not None and requested_s > until_s:
        raise FutureFrameError(
            f"requested {requested_s}s but output time is {until_s}s")
    return ledger.view_until(until_s)


def ledger_text(entries: list[LedgerEntry], last_n: int = 6) -> str:
    """Deterministic prompt rendering of (the tail of) a ledger view."""
    lines: list[str] = []
    for e in entries[-last_n:]:
        parts = [f"t={e.time_s:.0f}s: " + "; ".join(e.labels[:8])]
        if e.negatives:
            parts.append("absent/blocked: " + "; ".join(e.negatives[:3]))
        if e.changes:
            parts.append("changed: " + "; ".join(e.changes[:3]))
        if e.uncertain_affordances:
            parts.append("UNVERIFIED affordances (not visual fact): "
                         + "; ".join(e.uncertain_affordances[:3]))
        lines.append(" | ".join(parts))
    return "\n".join(lines) if lines else "(no observations yet)"
