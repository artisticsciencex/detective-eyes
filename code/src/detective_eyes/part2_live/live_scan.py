"""Part-II LIVE visual-analysis wrapper: per-frame usability preflight
and a corrected paid-call contract.

SCOPE: Part II live use only. The frozen offline stimulus-generation
lanes and canonical Policy G2 keep calling
:func:`detective_eyes.observe.scan_llm.scan_frame` with its original
3-attempt semantics; nothing here changes them.

Evidence base (completed coauthor session ``49bf9416…``, read-only): the
participant covered the rear camera after formal passage 4. Frames
``frame_0009``-``frame_0020`` measured mean luminance 0.04-0.08 with RMS
contrast 0.21-0.27 (effectively black). The scanner returned *valid*
``{"objects": []}`` responses, which the shared 3-attempt wrapper
treated as failures — three paid calls per frame — and the client kept
retrying with new black frames: 36 unnecessary Flash-Lite calls and a
~62-second gap between passages 4 and 5. Formal initialization spent
~7.9 s in the same 3-attempt loop.

Two narrow corrections:

1. :func:`frame_preflight` — a cheap, LOCAL, **per-frame** usability
   check run BEFORE any provider call. It detects only an obviously
   unusable image: effectively black/covered, a completely flat field,
   or a blown-out frame. It never compares frames, never measures
   movement or diversity, never rejects a static-but-visible scene or a
   visibly illuminated blank wall, and never asks anyone to pan. Its
   thresholds are NARROW ENGINEERING SAFEGUARDS derived from the
   recorded black interval and the covered/black fixtures — they are
   not validated participant-compliance measures and are deliberately
   far below anything a functioning camera in a lit room produces.
2. :func:`part2_scan_frame` — the live scanning contract:

   * a syntactically valid response with ``"objects": []`` is TERMINAL
     evidence of no visible content for that frame — exactly ONE
     provider call, surfaced as :class:`Part2ScanEmpty`;
   * a malformed reply, or visible objects whose boxes are unusable,
     receives AT MOST one bounded repair call (two calls total),
     surfaced as :class:`Part2ScanFailed` if the repair also fails;
   * three calls per frame can never happen in Part II live use.

   Every attempted call still flows through the guarded provider, so
   the ledger and raw-response provenance record each one.
"""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from detective_eyes.observe.scan_llm import (
    PROMPT,
    RETRY_SUFFIX,
    to_candidates,
)
from detective_eyes.providers.base import GenerationRequest, Provider

# ── preflight thresholds (narrow engineering safeguards) ────────────
# Recorded covered interval (49bf…): mean luma 0.04-0.08, RMS 0.21-0.27.
# Covered-lens fixtures: luma 28-30 with RMS 0.00-0.34. A visibly lit
# blank wall measured luma 156 / RMS 5.3; a deliberately dark synthetic
# scene 5.1 / 0.64. The bounds below reject ONLY the obviously unusable
# cases; everything with discernible content — however static, plain,
# or dim — passes and is judged by the model as usual.
PREFLIGHT_BLACK_LUMA = 3.0     #: below this mean luma = effectively black
PREFLIGHT_FLAT_RMS = 1.0       #: below this RMS = flat field (covered)
PREFLIGHT_BRIGHT_LUMA = 252.0  #: above this mean luma AND flat = blown out
PREFLIGHT_VERSION = "part2-preflight-v1-2026-08-02"

THRESHOLDS: dict[str, float] = {
    "black_luma": PREFLIGHT_BLACK_LUMA,
    "flat_rms": PREFLIGHT_FLAT_RMS,
    "bright_luma": PREFLIGHT_BRIGHT_LUMA,
}


def frame_preflight(data: bytes) -> dict[str, Any]:
    """Judge ONE frame's obvious usability without any provider call.

    Returns ``{"usable": bool, "reason": str | None, "mean_luma": float,
    "rms_contrast": float, "preflight_ms": float}``. Reasons are
    non-sensitive machine codes: ``camera_dark``, ``camera_covered``,
    ``camera_blown_out``, ``undecodable``.
    """
    t0 = time.monotonic()
    try:
        img = Image.open(io.BytesIO(data)).convert("L")
        stat = ImageStat.Stat(img)
        luma = float(stat.mean[0])
        rms = float(stat.stddev[0])
    except Exception:
        return {"usable": False, "reason": "undecodable",
                "mean_luma": None, "rms_contrast": None,
                "preflight_ms": round(
                    (time.monotonic() - t0) * 1000, 2)}
    ms = round((time.monotonic() - t0) * 1000, 2)
    if luma < PREFLIGHT_BLACK_LUMA:
        return {"usable": False, "reason": "camera_dark",
                "mean_luma": round(luma, 2),
                "rms_contrast": round(rms, 2), "preflight_ms": ms}
    if rms < PREFLIGHT_FLAT_RMS:
        reason = ("camera_blown_out"
                  if luma > PREFLIGHT_BRIGHT_LUMA else "camera_covered")
        return {"usable": False, "reason": reason,
                "mean_luma": round(luma, 2),
                "rms_contrast": round(rms, 2), "preflight_ms": ms}
    return {"usable": True, "reason": None,
            "mean_luma": round(luma, 2),
            "rms_contrast": round(rms, 2), "preflight_ms": ms}


def _parse_live_reply(text: str) -> dict[str, Any]:
    """Parse one scan reply under the LIVE contract.

    ``scan_llm.parse_reply`` deliberately treats an empty ``objects``
    list as a parse failure — correct for the frozen offline lanes,
    which retry against rich stimulus frames, but it is exactly what
    turned the 49bf covered-camera session's *valid* empty replies into
    three paid calls per frame. The live contract must distinguish
    "syntactically valid, nothing visible" (terminal) from "malformed"
    (one bounded repair), so this variant mirrors the same lenient
    extraction (fence stripping + embedded-object fallback) but accepts
    ``"objects": []`` as a VALID reply."""
    t = text.strip()
    if t.startswith("```"):
        t = "\n".join(t.splitlines()[1:]).rstrip("` \n")
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise
        data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError(f"reply is not an object: {text[:150]}")
    if not isinstance(data.get("objects"), list):
        raise ValueError(f"no object list in reply: {text[:150]}")
    return data


class Part2ScanEmpty(Exception):
    """A syntactically VALID reply reported no visible content
    (``"objects": []``). Terminal for this frame after exactly one
    call; the caller maps it to the input-unusable recovery path."""

    def __init__(self, calls: int, latency_ms: float) -> None:
        super().__init__("no visible content in this frame")
        self.calls = calls
        self.latency_ms = latency_ms


class Part2ScanFailed(Exception):
    """The reply stayed malformed/unusable after the single bounded
    repair call. Not a general server error — the caller maps it to
    the same retryable recovery path."""

    def __init__(self, calls: int, latency_ms: float,
                 detail: str) -> None:
        super().__init__(detail)
        self.calls = calls
        self.latency_ms = latency_ms


def part2_scan_frame(
    provider: Provider,
    frame_path: Path,
    out_dir: Path,
    previous_labels: list[str] | None = None,
) -> tuple[dict[str, Any], float]:
    """Scan one LIVE frame under the Part-II call contract.

    Returns ``(record, total_latency_ms)`` exactly like the offline
    ``scan_frame`` (same record schema, written to ``out_dir``), but:

    * valid ``"objects": []`` → :class:`Part2ScanEmpty` after ONE call;
    * malformed reply / unusable boxes → one bounded repair, then
      :class:`Part2ScanFailed`;
    * never a third call.
    """
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    base_prompt = PROMPT
    if previous_labels:
        base_prompt += (
            "\n\nPREVIOUSLY VISIBLE (4 seconds ago): "
            + ", ".join(previous_labels[:8])
            + '\nAlso output "changes": up to 3 entries '
            '{"name": "...", "change": "appeared" | "moved" | "gone" | '
            '"altered"} judged against that list; use an empty list if '
            "nothing meaningfully changed."
        )
    img = Image.open(frame_path).convert("RGB")
    total_ms = 0.0
    last_error = ""
    for attempt in range(2):                 # never a third call
        prompt = (base_prompt if attempt == 0
                  else base_prompt + RETRY_SUFFIX)
        result = provider.generate(GenerationRequest(
            system="", user_text=prompt, image_paths=(frame_path,),
            temperature=0.2, top_p=0.9, max_tokens=1200, seed=None,
        ))
        total_ms += result.latency_ms
        try:
            reply = _parse_live_reply(result.text)
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue                         # ONE bounded repair
        objects = reply["objects"]
        if not objects:
            # VALID empty scene: terminal evidence, no repair call
            raise Part2ScanEmpty(attempt + 1, total_ms)
        candidates = to_candidates(objects, img, frame_path, crops_dir)
        if not candidates:
            last_error = "visible objects but no usable boxes"
            continue                         # ONE bounded repair
        record: dict[str, Any] = {
            "frame": frame_path.name,
            "size": list(img.size),
            "candidates": candidates,
            "negative_facts": [
                str(x) for x in reply.get("negative_facts", [])][:2],
            "occlusions": [
                str(x) for x in reply.get("occlusions", [])][:2],
            "changes": [
                {"name": str(c.get("name", "?")),
                 "change": str(c.get("change", "?"))}
                for c in reply.get("changes", [])
                if isinstance(c, dict)
            ][:3],
            "timings_ms": {"llm_attention": round(total_ms, 1)},
            "live_scan_calls": attempt + 1,
        }
        (out_dir / f"{frame_path.stem}.json").write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return record, total_ms
    raise Part2ScanFailed(2, total_ms,
                          last_error or "no usable reply")
