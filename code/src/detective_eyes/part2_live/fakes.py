"""Deterministic fake SCAN provider for the Part II offline prototype.

Responds to the shared scan prompt (``observe.scan_llm.PROMPT``) with
strict JSON in the exact schema ``scan_frame`` parses, so the live
prototype exercises the REAL scan -> chooser -> writer pipeline with a
fake provider (never a placeholder text path). Output depends only on
the request fingerprint (frame name, prompt, seed), so every run is
reproducible. The writer/chooser/state fake for the G2 narrator itself
is the locked lane's own ``PolicyG2FakeProvider`` — reused, not
reimplemented.
"""

from __future__ import annotations

import hashlib
import json

from ..providers.base import GenerationRequest, GenerationResult
from ..providers.fake import FakeProvider

_THINGS = (
    "window frame", "door hinge", "table edge", "wall socket",
    "floor tile", "ceiling corner", "shelf bracket", "cup handle",
    "chair leg", "curtain fold", "light switch", "vent grille",
)
_QUALIFIERS = (
    "worn", "faded", "leaning", "half-open", "dusty", "chipped",
    "crooked", "sun-bleached",
)
_DEPTHS = ("near", "mid", "far")
_NOTABILITY = ("notable", "overlooked", "ordinary", "overlooked",
               "ordinary", "overlooked")
_NEGATIVES = (
    "no one is seated nearby",
    "the label text is too small to read",
    "an empty hook with nothing hanging",
    "no daylight reaches this corner",
)
_OCCLUSIONS = (
    "a shadow crosses the lower edge",
    "the near object blocks part of the view",
)


class Part2FakeScanProvider(FakeProvider):
    """Deterministic scan-JSON dialect for the Part II prototype."""

    name = "fake"

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if '"box_2d"' not in request.user_text:
            return super().generate(request)
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "user": request.user_text,
                    "images": [p.name for p in request.image_paths],
                    "seed": request.seed,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        def pick(i: int, pool: tuple[str, ...]) -> str:
            return pool[int(fingerprint[i * 2: i * 2 + 2], 16) % len(pool)]

        objects = []
        used: set[str] = set()
        for k in range(6):
            thing = pick(k, _THINGS)
            qual = pick(k + 6, _QUALIFIERS)
            label = f"{qual} {thing}"
            if label in used:  # per-frame-unique labels
                label = f"{qual} {_THINGS[(k * 5 + 3) % len(_THINGS)]}"
            used.add(label)
            row, col = k % 2, k % 3
            objects.append(
                {
                    "name": label,
                    "box_2d": [
                        row * 450 + 40, col * 300 + 30,
                        row * 450 + 420, col * 300 + 290,
                    ],
                    "notability": _NOTABILITY[k],
                    "depth": _DEPTHS[k % 3],
                }
            )
        reply: dict[str, object] = {
            "objects": objects,
            "negative_facts": [
                pick(12, _NEGATIVES), pick(13, _NEGATIVES),
            ][:2],
            "occlusions": [pick(14, _OCCLUSIONS)],
        }
        if "PREVIOUSLY VISIBLE" in request.user_text:
            prev_line = next(
                (
                    line for line in request.user_text.splitlines()
                    if line.startswith("PREVIOUSLY VISIBLE")
                ),
                "",
            )
            prev_labels = [
                s.strip()
                for s in prev_line.split(":", 1)[-1].split(",")
                if s.strip()
            ]
            if prev_labels:
                reply["changes"] = [
                    {
                        "name": prev_labels[
                            int(fingerprint[30:32], 16) % len(prev_labels)
                        ],
                        "change": ("moved", "altered", "gone")[
                            int(fingerprint[32:34], 16) % 3
                        ],
                    }
                ]
        text = json.dumps(reply)
        return GenerationResult(
            text=text,
            provider=self.name,
            reported_model_id=self.model_id,
            request_id=f"fake-scan-{fingerprint[:12]}",
            latency_ms=1.0,
            retries=0,
            prompt_tokens=len(request.user_text.split()),
            completion_tokens=len(text.split()),
            raw_request_redacted={
                "user_text": request.user_text[:400],
                "images": [str(p) for p in request.image_paths],
            },
            raw_response_redacted={"text": text},
        )


__all__ = ["Part2FakeScanProvider"]
