"""Dry manifest for the story-harness 2x2 matrix (48 sessions)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .models import DEFAULT_MODEL, MODEL_STATUS, NARRATOR_REASONING_LEVELS
from .scout import collection_canonical_sha256
from .timeline import CLIPS, CONFIGS, REPLICATES, beat_schedule, config_parts

#: A scout COLLECTION manifest (dataset-level) is the only accepted
#: --scout-manifest shape: never a mutable per-clip descriptor.
COLLECTION_KINDS = ("scout-collection-v1", "frozen-3.1-collection-v1")
REQUIRED_COLLECTION_KEYS = (
    "kind", "collection_id", "collection_path", "scout_model",
    "scout_prompt_version", "collection_sha256", "clips")


def build_matrix(
    clips: tuple[str, ...] = CLIPS,
    configs: tuple[str, ...] = CONFIGS,
    replicates: tuple[int, ...] = REPLICATES,
    models: tuple[str, ...] = (DEFAULT_MODEL,),
    scout: dict[str, Any] | None = None,
    reasoning: str = "medium",
) -> list[dict[str, Any]]:
    """Model identity AND scout identity are part of the manifest
    identity, the identity hash, and the session id. ``scout`` must be
    a COLLECTION manifest; a requested clip absent from the collection
    is a hard error, and each session carries BOTH the collection hash
    and its clip-specific hash. The refinement matrix carries a single
    (eventually selected) model and ONE frozen scout collection (the
    scout must never become an undeclared condition), while the paired
    smoke passes two narrator models with the SAME collection."""
    if scout is None:
        raise ValueError(
            "a scout collection manifest is required (explicit "
            "--scout-manifest; never inferred from a mutable default)")
    for key in REQUIRED_COLLECTION_KEYS:
        if not scout.get(key):
            raise ValueError(f"scout collection manifest missing {key}")
    if str(scout["kind"]) not in COLLECTION_KINDS:
        raise ValueError(
            f"unknown scout collection kind {scout['kind']!r} "
            f"(expected one of {COLLECTION_KINDS})")
    if reasoning not in NARRATOR_REASONING_LEVELS:
        raise ValueError(
            f"unsupported narrator reasoning level: {reasoning!r} "
            f"(allowed: {NARRATOR_REASONING_LEVELS})")
    coll_sha = str(scout["collection_sha256"])
    if collection_canonical_sha256(scout) != coll_sha:
        raise ValueError(
            "scout collection_sha256 does not match the canonical "
            "digest of its content; refusing to plan against a "
            "tampered collection")
    coll8 = coll_sha[:8]
    records: list[dict[str, Any]] = []
    for model in models:
        for clip in clips:
            entry = (scout["clips"] or {}).get(clip)
            if entry is None:
                raise ValueError(
                    f"clip {clip!r} is not part of scout collection "
                    f"{scout['collection_id']!r} "
                    f"(contains: {sorted(scout['clips'])})")
            clip_sha = str(entry["clip_dataset_sha256"])
            clip8 = clip_sha[:8]
            scout_desc = {
                "kind": scout["kind"],
                "collection_id": scout["collection_id"],
                "collection_path": scout["collection_path"],
                "scout_model": scout["scout_model"],
                "scout_prompt_version": scout["scout_prompt_version"],
                "collection_sha256": coll_sha,
                "clip_dataset_sha256": clip_sha,
                "frames_manifest_sha256":
                    entry["frames_manifest_sha256"],
                "attempt_path": entry["attempt_path"],
            }
            for config in configs:
                scope, cadence_s = config_parts(config)
                for rep in replicates:
                    identity = {
                        "lane": "story-harness-2x2-v1",
                        "clip_id": clip,
                        "config": config,
                        "fiction_scope": scope,
                        "cadence_s": cadence_s,
                        "replicate": rep,
                        "model": model,
                        "narrator_reasoning": reasoning,
                        "scout_model": scout["scout_model"],
                        "scout_collection_sha256": coll_sha,
                        "scout_clip_dataset_sha256": clip_sha,
                    }
                    digest = hashlib.sha256(
                        json.dumps(identity, sort_keys=True)
                        .encode("utf-8")).hexdigest()[:10]
                    records.append({
                        **identity,
                        "scout": dict(scout_desc),
                        "session_id": (f"SH_{config}_{clip}_{rep}_"
                                       f"{model}_{reasoning}"
                                       f"_s{coll8}c{clip8}"),
                        "identity_sha10": digest,
                        "model_status": MODEL_STATUS.get(
                            model, "test model"),
                        "n_beats": len(beat_schedule(cadence_s)),
                        "n_sentences": 46,
                        "replicate_semantics": "repeated generation "
                        "(hosted APIs do not honor seeds)",
                    })
    return records


def validate_matrix(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Balance report; raises ValueError on any imbalance."""
    by_config: dict[str, int] = {}
    by_clip: dict[str, int] = {}
    by_rep: dict[int, int] = {}
    by_model: dict[str, int] = {}
    ids = set()
    for r in records:
        by_config[str(r["config"])] = by_config.get(str(r["config"]), 0) + 1
        by_clip[str(r["clip_id"])] = by_clip.get(str(r["clip_id"]), 0) + 1
        by_rep[int(r["replicate"])] = by_rep.get(int(r["replicate"]), 0) + 1
        by_model[str(r["model"])] = by_model.get(str(r["model"]), 0) + 1
        ids.add(str(r["session_id"]))
    if len(ids) != len(records):
        raise ValueError("duplicate session ids in manifest")
    if len(set(by_config.values())) > 1 or len(set(by_clip.values())) > 1 \
            or len(set(by_rep.values())) > 1 \
            or len(set(by_model.values())) > 1:
        raise ValueError(f"unbalanced manifest: {by_config} {by_clip} "
                         f"{by_rep} {by_model}")
    return {
        "n_sessions": len(records),
        "per_config": by_config,
        "per_clip": by_clip,
        "per_replicate": {str(k): v for k, v in by_rep.items()},
        "per_model": by_model,
    }


def write_manifest(records: list[dict[str, Any]], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"records": records, "balance": validate_matrix(records)},
        ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
