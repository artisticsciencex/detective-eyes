"""Genuine-generation support for the N=48 full study: frame
extraction from the frozen processed videos, a deterministic fake
scanner (dry-run/offline only), and the observation-record schema
that the frozen G2 / MONO / FACTUAL runners consume.

The paid scan + narration path is wired in the runner script
(scripts/run_study1_full_generation.py) behind the double gate; this
module holds the deterministic, offline pieces.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

N_MOMENTS = 20
TICK_SECONDS = 4
#: Fixed synthetic vocabulary for the FAKE scanner (offline only).
_FAKE_LABELS = (
    "worn railing", "distant tower", "painted sign", "parked crate",
    "glass panel", "steel beam", "hanging lamp", "folded cloth",
)
_DEPTHS = ("near", "mid", "far")


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return str(imageio_ffmpeg.get_ffmpeg_exe())


def extract_frames(processed_video: Path, frames_dir: Path,
                   ) -> list[Path]:
    """Extract the 20 frozen-schedule frames (0,4,…,76 s) from a
    processed derivative. Deterministic and free."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    ff = _ffmpeg()
    out: list[Path] = []
    for i in range(N_MOMENTS):
        f = frames_dir / f"frame_{i + 1:04d}.jpg"
        if not f.exists():
            subprocess.run(
                [ff, "-ss", str(i * TICK_SECONDS), "-i",
                 str(processed_video), "-frames:v", "1", "-q:v", "3",
                 "-y", str(f)], capture_output=True, check=True)
        out.append(f)
    return out


def _frame_size(frame: Path) -> tuple[int, int]:
    ff = _ffmpeg()
    probe = subprocess.run([ff, "-i", str(frame)],
                           capture_output=True, text=True).stderr
    import re
    m = re.search(r", (\d{2,})x(\d{2,})[, ]", probe)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def fake_scan(clip_id: str, frames: list[Path], obs_dir: Path,
              ) -> str:
    """DETERMINISTIC FAKE scanner (offline/dry-run ONLY): writes
    observation records + crop files in the exact schema
    load_observations expects, clearly marked fake. Returns the
    observation-inputs sha256 over the records. The genuine scan
    (paid) is a separate gated step in the runner."""
    obs_dir.mkdir(parents=True, exist_ok=True)
    crops = obs_dir / "crops"
    crops.mkdir(exist_ok=True)
    ff = _ffmpeg()
    for fi, frame in enumerate(frames, start=1):
        w, h = _frame_size(frame)
        cands = []
        n = 6
        for k in range(n):
            gx, gy = k % 3, k % 2
            x0, y0 = gx * w // 3, gy * h // 2
            x1, y1 = x0 + w // 3, y0 + h // 2
            crop_name = f"crops/f{fi:04d}_r{k}.jpg"
            crop_path = obs_dir / crop_name
            if not crop_path.exists():
                subprocess.run(
                    [ff, "-i", str(frame), "-vf",
                     f"crop={w // 3}:{h // 2}:{x0}:{y0},scale=128:-2",
                     "-frames:v", "1", "-y", str(crop_path)],
                    capture_output=True, check=True)
            label = _FAKE_LABELS[(fi + k) % len(_FAKE_LABELS)]
            cands.append({
                "region_id": k,
                # per-frame-unique token so the deterministic fake
                # writer never collides across 20 updates
                "label": f"FAKE {label} {fi:02d}{k}",
                "det_score": round(0.9 - 0.05 * k, 3),
                "saliency_mean": round(0.3 + 0.1 * (k % 4), 3),
                "depth_layer": _DEPTHS[k % 3],
                "periphery": k >= 4,
                "low_saliency": k % 2 == 1,
                "notability": "overlooked" if k % 2 else "notable",
                "crop": crop_name,
                "box": [x0, y0, x1, y1],
            })
        rec = {
            "clip_id": clip_id,
            "frame": frame.name,
            "size": [w, h],
            "candidates": cands,
            "negative_facts": [f"FAKE: no {_FAKE_LABELS[fi % 8]}"],
            "occlusions": [],
            "timings_ms": {"fake": 0},
            "_fake": True,
        }
        (obs_dir / f"frame_{fi:04d}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=1))
    # inputs digest over the record files (schema the runners hash)
    digest = hashlib.sha256()
    for rec_path in sorted(obs_dir.glob("frame_*.json")):
        digest.update(rec_path.read_bytes())
    return digest.hexdigest()


def generation_plan(clips: tuple[str, ...]) -> dict[str, Any]:
    """The exact paid call/token/cost plan for the genuine run.
    G2 = 40 calls/cell (23 writer-model + 17 chooser); MONO = 20;
    FACTUAL = 20; scans = 20/clip. Two replicates per clip."""
    n_clips = len(clips)
    scans = n_clips * N_MOMENTS
    per_replicate = {"G2": 40, "MONO": 20, "FACTUAL": 20}
    narration = n_clips * 2 * sum(per_replicate.values())
    baseline = scans + narration
    # writer-model (gemini-3.6-flash) vs chooser/scan model
    # (gemini-3.5-flash-lite): per G2 cell 23 writer + 17 chooser;
    # MONO/FACTUAL 20 writer each; scans on the lite model
    writer = n_clips * 2 * (23 + 20 + 20)
    chooser = n_clips * 2 * 17
    lite = chooser + scans
    strict_max = baseline * 3        # 1 dedup + 1 display retry cap
    return {
        "clips": list(clips),
        "cells": n_clips * 2 * 3,
        "scan_calls": scans,
        "narration_calls": narration,
        "baseline_calls": baseline,
        "strict_max_calls": strict_max,
        "writer_model_calls": writer,
        "lite_model_calls": lite,
    }
