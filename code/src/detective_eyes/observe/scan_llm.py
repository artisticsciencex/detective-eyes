"""LLM-attention scan core (shared by scripts/observe_scan_llm.py and the
live AR-story-camera loop).

One hosted call per frame: open-vocabulary objects with notability
(notable / ordinary / overlooked — the overlooked pick feeds beyond-AOI),
depth judgment, plus negative_facts and occlusions (DECISIONS §Q). Crops are
cut with PIL from the model's boxes; records use the schema
``load_observations`` expects.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from ..providers.base import GenerationRequest, Provider
from .pipeline import Candidate, FrameObservation, normalized_box

PAD = 0.15
NOTABILITY_DET = {"notable": 0.9, "ordinary": 0.6, "overlooked": 0.5}
NOTABILITY_SAL = {"notable": 0.8, "ordinary": 0.4, "overlooked": 0.05}

PROMPT = """List the distinct physical things visible in this image — at most 8.
Name things exactly and specifically (2-4 words each, e.g. "cracked yellow tactile paving",
not "floor"). Include at least one thing a hurried passerby would walk straight past
(notability "overlooked"): a worn edge, a fixture, a mark, an empty holder, a gap.

Also report what is NOT there: "negative_facts" — up to 2 short statements of what is
notably absent or cannot be verified (an empty seat, no staff present, text too blurred
to read), and "occlusions" — up to 2 things currently blocking part of the view.

Output STRICT JSON only:
{"objects": [{"name": "...", "box_2d": [ymin, xmin, ymax, xmax],
  "notability": "notable" | "ordinary" | "overlooked",
  "depth": "near" | "mid" | "far"}, ...],
 "negative_facts": ["..."], "occlusions": ["..."]}
box_2d uses integers 0-1000 normalized to the image height/width."""

RETRY_SUFFIX = ("\nEVERY object MUST include the box_2d field. "
                "Output must be one valid JSON object and nothing else.")


def parse_reply(text: str) -> dict[str, Any]:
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
    objects = data.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError(f"no objects in response: {text[:150]}")
    return dict(data)


def to_candidates(
    objects: list[dict[str, Any]],
    img: Image.Image,
    frame_path: Path,
    crops_dir: Path,
) -> list[dict[str, Any]]:
    """Map model objects to the shared candidate schema; objects without a
    usable box are skipped (fast models omit box_2d occasionally)."""
    w, h = img.size
    candidates: list[dict[str, Any]] = []
    for i, obj in enumerate(objects[:8]):
        raw_box = obj.get("box_2d")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            continue
        try:
            y0, x0, y1, x1 = (float(v) for v in raw_box)
        except (TypeError, ValueError):
            continue
        box = (x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h)
        if box[2] - box[0] < 4 or box[3] - box[1] < 4:
            continue
        notability = str(obj.get("notability", "ordinary"))
        cx, cy = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
        pw, ph = (box[2] - box[0]) * PAD, (box[3] - box[1]) * PAD
        crop_box = (
            max(0.0, box[0] - pw), max(0.0, box[1] - ph),
            min(float(w), box[2] + pw), min(float(h), box[3] + ph),
        )
        crop_name = f"{frame_path.stem}_cand_{i}.jpg"
        img.crop(crop_box).save(crops_dir / crop_name, quality=90)
        candidates.append({
            "region_id": i,
            "label": str(obj.get("name", "unnamed thing")),
            "det_score": NOTABILITY_DET.get(notability, 0.6),
            "box": [round(v, 1) for v in box],
            "saliency_mean": NOTABILITY_SAL.get(notability, 0.4),
            "depth_layer": str(obj.get("depth", "mid")),
            "periphery": not (0.25 <= cx <= 0.75 and 0.25 <= cy <= 0.75),
            "low_saliency": notability == "overlooked",
            "notability": notability,
            "crop": f"crops/{crop_name}",
        })
    return candidates


def scan_frame(
    provider: Provider,
    frame_path: Path,
    out_dir: Path,
    attempts: int = 3,
    extra: dict[str, Any] | None = None,
    previous_labels: list[str] | None = None,
) -> tuple[dict[str, Any], float]:
    """Scan one frame: returns (record, total_latency_ms) and writes the
    record + crops under ``out_dir`` (record schema = observe_scan_llm.py).
    With ``previous_labels`` (P3, author-approved), the model also judges
    what changed against the last frame — the fuel for trace and the cure
    for "remains/still" restatement."""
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
    total_ms = 0.0
    last_error = ""
    candidates: list[dict[str, Any]] = []
    reply: dict[str, Any] = {}
    img = Image.open(frame_path).convert("RGB")
    for attempt in range(attempts):
        prompt = base_prompt if attempt == 0 else base_prompt + RETRY_SUFFIX
        result = provider.generate(GenerationRequest(
            system="", user_text=prompt, image_paths=(frame_path,),
            temperature=0.2, top_p=0.9, max_tokens=1200, seed=None,
        ))
        total_ms += result.latency_ms
        try:
            reply = parse_reply(result.text)
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        candidates = to_candidates(
            reply["objects"], img, frame_path, crops_dir
        )
        if candidates:
            break
    if not candidates:
        raise RuntimeError(
            f"{frame_path.name}: no usable candidates after retries "
            f"({last_error or 'empty candidate lists'})"
        )
    record: dict[str, Any] = {
        **(extra or {}),
        "frame": frame_path.name,
        "size": list(img.size),
        "candidates": candidates,
        "negative_facts": [str(x) for x in reply.get("negative_facts", [])][:2],
        "occlusions": [str(x) for x in reply.get("occlusions", [])][:2],
        "changes": [
            {"name": str(c.get("name", "?")),
             "change": str(c.get("change", "?"))}
            for c in reply.get("changes", [])
            if isinstance(c, dict)
        ][:3],
        "timings_ms": {"llm_attention": round(total_ms, 1)},
    }
    (out_dir / f"{frame_path.stem}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    return record, total_ms


def observation_from_record(
    record: dict[str, Any], frame_path: Path, obs_dir: Path
) -> FrameObservation:
    """Build the in-memory observation the pipeline consumes."""
    cands = tuple(
        Candidate(
            region_id=int(c["region_id"]),
            label=str(c["label"]),
            det_score=float(c["det_score"]),
            saliency_mean=float(c["saliency_mean"]),
            depth_layer=str(c["depth_layer"]),
            periphery=bool(c["periphery"]),
            low_saliency=bool(c["low_saliency"]),
            crop=obs_dir / str(c["crop"]),
            box_norm=normalized_box(c, record.get("size")),
        )
        for c in record["candidates"]
    )
    return FrameObservation(
        frame=frame_path,
        candidates=cands,
        negative_facts=tuple(str(x) for x in record.get("negative_facts", [])),
        occlusions=tuple(str(x) for x in record.get("occlusions", [])),
        changes=tuple(
            f"{c.get('name', '?')} ({c.get('change', '?')})"
            for c in record.get("changes", [])
        ),
    )
