"""Visual-scout lane: structured observation extraction (scout models).

The scout is OBSERVATIONAL ONLY: it must not write stories, motives,
character roles, causal interpretations, or fictional details. Every
item is tagged observed / uncertain / not_observed; ONLY ``observed``
items may enter the hard visual-affordance ledger, while ``uncertain``
items surface separately as creative affordances that are never treated
as visual fact.

Execution uses the same attempt discipline as the narrative runner
(attempt-NNN.tmp → checksummed immutable attempt-NNN; failures are
preserved, retries open a new attempt, resume returns only a VERIFIED
successful attempt). Datasets are addressed through an immutable
COLLECTION manifest; the narrative side verifies clip membership and
hashes before loading anything.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..prompts import PromptRegistry
from ..providers.base import GenerationRequest, GenerationResult, Provider
from .models import verify_reported_model
from .state import LedgerEntry, VisualLedger, extract_json, sha256_text
from .timeline import (
    SOURCE_WINDOW_S,
    FrameRef,
    FutureFrameError,
    frames_at_or_before,
    frames_manifest_hash,
    load_frames,
    verify_frames,
)

SCOUT_PROMPT_VERSION = "story-harness-v1/scout_observe"
ObservationStatus = Literal["observed", "uncertain", "not_observed"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScoutItem(_Strict):
    """text, status, and source_refs are ALL required for every item,
    and every item must carry AT LEAST ONE source reference from the
    call's canonical allow-list — an untraceable observation is invalid
    by construction (``source_refs: []`` fails validation)."""

    text: str
    status: ObservationStatus
    source_refs: list[str] = Field(min_length=1)


class ScoutReply(_Strict):
    """The model's reply shape: every top-level field is REQUIRED (empty
    arrays are legitimate; a syntactically empty object is not)."""

    entities: list[ScoutItem]
    attributes: list[ScoutItem]
    actions: list[ScoutItem]
    spatial_relations: list[ScoutItem]
    changes: list[ScoutItem]
    occlusions: list[ScoutItem]
    negative_evidence: list[ScoutItem]
    uncertainty_notes: str


class ScoutRecord(_Strict):
    """One timestamp's stored observation record (complete by
    construction from a validated ScoutReply)."""

    clip_id: str
    time_s: float
    frame_path: str
    frame_sha256: str
    entities: list[ScoutItem]
    attributes: list[ScoutItem]
    actions: list[ScoutItem]
    spatial_relations: list[ScoutItem]
    changes: list[ScoutItem]
    occlusions: list[ScoutItem]
    negative_evidence: list[ScoutItem]
    uncertainty_notes: str
    source_records: list[str]


def _reply_json_schema() -> dict[str, Any]:
    """Response schema GENERATED from the strict pydantic model — every
    object level carries additionalProperties:false and the full
    required lists."""
    return ScoutReply.model_json_schema()


#: JSON-schema response format for the scoped provider path.
SCOUT_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {"name": "scout_reply", "schema": _reply_json_schema()},
}


class ScoutFailure(RuntimeError):
    """A clip's scout generation failed (the attempt is preserved)."""


def parse_scout_reply(
    text: str, clip_id: str, time_s: float, frame: FrameRef,
    source_records: list[str], allowed_refs: set[str],
) -> ScoutRecord:
    """Strict parse + reference validation of a scout reply.

    Every returned source_ref must belong to the canonical allow-list
    supplied to the call; unknown (invented) references are rejected and
    can therefore never enter a successful record."""
    reply = ScoutReply.model_validate(extract_json(text))
    for group in (reply.entities, reply.attributes, reply.actions,
                  reply.spatial_relations, reply.changes,
                  reply.occlusions, reply.negative_evidence):
        for item in group:
            unknown = [r for r in item.source_refs
                       if r not in allowed_refs]
            if unknown:
                raise ValueError(
                    f"invented source references {unknown!r} "
                    f"(allowed: {sorted(allowed_refs)[:6]}...)")
    return ScoutRecord(
        clip_id=clip_id, time_s=time_s, frame_path=frame.rel_path,
        frame_sha256=frame.sha256, source_records=source_records,
        **reply.model_dump(),
    )


def frozen_candidates_text(
    repo: Path, clip_id: str, frame_file: str,
) -> tuple[str, list[str], set[str]]:
    """CURRENT-frame detector candidates rendered with traceable ids.

    Returns (rendered_text, consulted_record_files, candidate_refs).
    Only the current frame's detector record is supplied, so only its
    candidate ids may be cited; the attached frame filenames are added
    to the allow-list by the caller, which knows what it attached."""
    rec_path = (repo / "data" / "observations_llm_e" / clip_id
                / frame_file.replace(".jpg", ".json"))
    refs: set[str] = set()
    if not rec_path.exists():
        return "(no detector candidates for this frame)", [], refs
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    lines = []
    for c in rec.get("candidates", []):
        ref = f"{rec_path.name}#r{c.get('region_id')}"
        refs.add(ref)
        lines.append(f"[{ref}] {c.get('label')} "
                     f"(det {c.get('det_score')}, {c.get('depth_layer')})")
    if rec.get("negative_facts"):
        ref = f"{rec_path.name}#neg"
        refs.add(ref)
        for x in rec["negative_facts"]:
            lines.append(f"[{ref}] {x}")
    return ("\n".join(lines) or "(no detector candidates)",
            [rec_path.name], refs)


def attached_frames_block(context: list[FrameRef]) -> str:
    """Chronological rendering of the ACTUALLY attached frames: name,
    timestamp, order; the last entry is the current frame."""
    lines = []
    for i, f in enumerate(context, 1):
        marker = "   <- CURRENT" if i == len(context) else ""
        lines.append(f"{i}. {Path(f.rel_path).name} "
                     f"(t={f.time_s:.0f}s){marker}")
    return "\n".join(lines)


class ScoutRunner:
    """Generates one immutable scout dataset attempt per clip."""

    def __init__(self, prompts: PromptRegistry | None,
                 provider: Provider | None,
                 out_root: Path, repo: Path, model: str,
                 allow_unverified_prompts: bool = False) -> None:
        self.prompts = prompts
        self.provider = provider
        self.out_root = out_root
        self.repo = repo
        self.model = model
        self.allow_unverified = allow_unverified_prompts

    # -- attempt discipline ---------------------------------------------

    def latest_successful_attempt(self, clip_id: str) -> Path | None:
        """The newest attempt whose status is succeeded AND whose
        checksums verify (resume trusts nothing less)."""
        best: Path | None = None
        clip_dir = self.out_root / clip_id
        for attempt in sorted(clip_dir.glob("attempt-[0-9]*")):
            if attempt.suffix == ".tmp" or not attempt.is_dir():
                continue
            status_file = attempt / "status.json"
            if not status_file.exists():
                continue
            status = json.loads(status_file.read_text(encoding="utf-8"))
            if status.get("status") != "succeeded":
                continue
            if self._checksums_verify(attempt):
                best = attempt
        return best

    @staticmethod
    def _checksums_verify(attempt: Path) -> bool:
        sums = attempt / "checksums.sha256"
        if not sums.exists():
            return False
        for line in sums.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split(None, 1)
            target = attempt / rel.strip()
            if not target.is_file():
                return False
            if hashlib.sha256(
                    target.read_bytes()).hexdigest() != digest:
                return False
        return True

    def _reserve_attempt(self, clip_id: str) -> tuple[Path, Path]:
        clip_dir = self.out_root / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            final = clip_dir / f"attempt-{n:03d}"
            work = clip_dir / f"attempt-{n:03d}.tmp"
            if not final.exists() and not work.exists():
                work.mkdir()
                return work, final
            n += 1

    def _finalize(self, work: Path, final: Path) -> None:
        import os

        checksums = []
        for path in sorted(work.rglob("*")):
            if path.is_file() and path.name != "checksums.sha256":
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                checksums.append(
                    f"{digest}  {path.relative_to(work).as_posix()}")
        (work / "checksums.sha256").write_text(
            "\n".join(checksums) + "\n", encoding="utf-8")
        os.replace(work, final)

    def run_clip(self, clip_id: str, resume: bool = False) -> Path:
        existing = self.latest_successful_attempt(clip_id)
        if existing is not None:
            if resume:
                return existing            # zero provider calls
            raise FileExistsError(
                f"successful scout attempt already exists: {existing} "
                "(immutability rule; use resume to reuse it)")
        work, final = self._reserve_attempt(clip_id)
        (work / "status.json").write_text(
            json.dumps({"status": "running"}) + "\n", encoding="utf-8")
        records_dir = work / "records"
        raw_dir = work / "raw_provider_responses"
        records_dir.mkdir()
        raw_dir.mkdir()
        started = time.monotonic()
        try:
            self._generate(clip_id, work, records_dir, raw_dir)
        except Exception as exc:
            (work / "status.json").write_text(json.dumps({
                "status": "failed_retryable", "error": str(exc),
                "wall_clock_s": time.monotonic() - started,
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            self._finalize(work, final)    # failed attempt preserved
            raise ScoutFailure(
                f"scout for {clip_id} failed (attempt preserved at "
                f"{final}): {exc}") from exc
        (work / "status.json").write_text(json.dumps({
            "status": "succeeded",
            "wall_clock_s": time.monotonic() - started,
        }) + "\n", encoding="utf-8")
        self._finalize(work, final)
        return final

    # -- generation ------------------------------------------------------

    def _generate(self, clip_id: str, work: Path, records_dir: Path,
                  raw_dir: Path) -> None:
        assert self.prompts is not None and self.provider is not None
        frames = load_frames(self.repo, clip_id)
        verify_frames(self.repo, frames)   # byte-check before any call
        calls: list[dict[str, Any]] = []
        prior_summary = "(no prior observations)"
        n_repairs = n_missing = 0
        for frame in frames:
            if frame.time_s >= SOURCE_WINDOW_S:
                continue
            record, repaired = self._scout_one(
                clip_id, frame, frames, prior_summary, raw_dir, calls)
            n_repairs += int(repaired)
            if record is None:
                n_missing += 1
                continue
            (records_dir / Path(frame.rel_path).name.replace(
                ".jpg", ".json")).write_text(
                record.model_dump_json(indent=2) + "\n",
                encoding="utf-8")
            observed = [i.text for i in record.entities
                        if i.status == "observed"][:4]
            prior_summary = (f"t={frame.time_s:.0f}s: "
                             + "; ".join(observed))
        manifest = {
            "kind": "scout-v1",
            "clip_id": clip_id,
            "scout_model": self.model,
            "scout_prompt_version": SCOUT_PROMPT_VERSION,
            "source_frames": [f.meta() for f in frames],
            "frames_manifest_sha256": frames_manifest_hash(frames),
            "records": sorted(
                f"records/{p.name}" for p in records_dir.glob("*")),
            "calls": len(calls),
            "repairs": n_repairs,
            "missing_records": n_missing,
            "schema_valid_rate": (
                (len(frames) - n_missing) / len(frames)
                if frames else 0),
            "frames_hash_semantics": "sha256 over ordered "
                                     "(file, time_s, sha256) triples; "
                                     "frame bytes verified against "
                                     "their claimed sha256",
            "latency_ms": [c["latency_ms"] for c in calls],
            "prompt_tokens": sum(
                int(c["prompt_tokens"] or 0) for c in calls),
            "completion_tokens": sum(
                int(c["completion_tokens"] or 0) for c in calls),
            "generated_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (work / "scout_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2,
                       sort_keys=True) + "\n", encoding="utf-8")

    def _scout_one(
        self, clip_id: str, frame: FrameRef, frames: list[FrameRef],
        prior_summary: str, raw_dir: Path, calls: list[dict[str, Any]],
    ) -> tuple[ScoutRecord | None, bool]:
        assert self.prompts is not None
        context = frames_at_or_before(frames, frame.time_s, last_n=3)
        for f in context:
            if f.time_s > frame.time_s + 1e-9:
                raise FutureFrameError(
                    f"scout frame {f.time_s}s beyond {frame.time_s}s")
        frame_file = Path(frame.rel_path).name
        cand_text, source_records, candidate_refs = frozen_candidates_text(
            self.repo, clip_id, frame_file)
        # The canonical allow-list: every ACTUALLY ATTACHED (causal)
        # frame filename plus the current frame's detector candidate
        # ids. Unattached or future frames can never be cited because
        # they are never in this set.
        allowed = ({Path(f.rel_path).name for f in context}
                   | candidate_refs)
        prompt = self.prompts.render(
            "scout_observe", allow_unverified=self.allow_unverified,
            candidates=cand_text, prior_state=prior_summary,
            time_s=int(frame.time_s),
            attached_frames=attached_frames_block(context),
            allowed_refs="; ".join(sorted(allowed)))
        repaired = False
        for attempt in range(2):
            result = self._call(raw_dir, frame, context, prompt, calls,
                                attempt)
            try:
                return parse_scout_reply(
                    result.text, clip_id, frame.time_s, frame,
                    source_records, allowed), repaired
            except (ValueError, ValidationError) as exc:
                repaired = True
                prompt += (f"\nYour previous reply was invalid ({exc}); "
                           "return ONLY the JSON object with every "
                           "required field and only allowed "
                           "source_refs.")
        return None, repaired

    def _call(self, raw_dir: Path, frame: FrameRef,
              context: list[FrameRef], prompt: str,
              calls: list[dict[str, Any]], attempt: int,
              ) -> GenerationResult:
        assert self.provider is not None
        result = self.provider.generate(GenerationRequest(
            system="", user_text=prompt,
            image_paths=tuple(f.abs_path(self.repo) for f in context),
            temperature=0.2, top_p=0.9, max_tokens=500, seed=None))
        verify_reported_model(self.model, result.reported_model_id,
                              getattr(self.provider, "name", ""))
        call_name = Path(frame.rel_path).name + (
            "" if attempt == 0 else f"_retry{attempt}")
        record: dict[str, Any] = {
            "call": call_name,
            "requested_model": self.model,
            "reported_model_id": result.reported_model_id,
            "max_input_time_s": frame.time_s,
            "images": [f.meta() for f in context],
            "latency_ms": result.latency_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }
        calls.append(record)
        (raw_dir / (call_name + ".json")).write_text(json.dumps({
            "request": {"user_text": prompt},
            "response": {"text": result.text}, **record},
            ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        return result


# -- collection manifests ------------------------------------------------

COLLECTION_KINDS = ("scout-collection-v1", "frozen-3.1-collection-v1")


def _rel(path: Path, repo: Path) -> str:
    """Repo-relative when possible (real runs); absolute otherwise
    (test datasets under a tmp root)."""
    try:
        return str(path.relative_to(repo))
    except ValueError:
        return str(path)


def tree_dataset_sha256(root: Path) -> str:
    """Path-aware digest of a COMPLETE dataset tree: one line per file
    ('<sha256>  <sorted relative POSIX path>'), then the sha256 of the
    whole listing. For a scout attempt this binds every record, every
    raw provider response, status.json, checksums.sha256, and
    scout_manifest.json; for a frozen observation directory it binds
    every frozen record. No absolute path enters the digest, so the
    tree is relocatable without changing identity."""
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(
                f"{digest}  {path.relative_to(root).as_posix()}")
    return sha256_text("\n".join(lines) + "\n")


def collection_canonical_sha256(collection: dict[str, Any]) -> str:
    """The canonical collection digest, recomputable from content: it
    covers the collection kind and id, the scout model and prompt
    version, every sorted clip id, and each clip's clip_dataset_sha256
    and frames_manifest_sha256. Relocatable fields (collection_path)
    and the self-referential collection_sha256 are excluded, so moving
    the manifest file never changes identity but changing ANY bound
    field always does."""
    clips = collection.get("clips") or {}
    payload = {
        "kind": collection.get("kind"),
        "collection_id": collection.get("collection_id"),
        "scout_model": collection.get("scout_model"),
        "scout_prompt_version": collection.get("scout_prompt_version"),
        "clips": {
            c: {
                "clip_dataset_sha256":
                    clips[c].get("clip_dataset_sha256"),
                "frames_manifest_sha256":
                    clips[c].get("frames_manifest_sha256"),
            }
            for c in sorted(clips)
        },
    }
    return sha256_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False))


def build_collection_manifest(
    out_root: Path, repo: Path, clips: list[str], collection_id: str,
    scout_model: str,
) -> Path:
    """One immutable manifest addressing the verified successful attempt
    of every clip in the collection."""
    path = out_root / "collection_manifest.json"
    if path.exists():
        raise FileExistsError(
            f"collection manifest already exists: {path} "
            "(collections are immutable; choose a new out root)")
    view = ScoutRunner(prompts=None, provider=None, out_root=out_root,
                       repo=repo, model=scout_model)
    entries: dict[str, dict[str, Any]] = {}
    for clip in clips:
        attempt = view.latest_successful_attempt(clip)
        if attempt is None:
            raise ScoutFailure(
                f"no verified successful attempt for clip {clip}")
        manifest_text = (attempt / "scout_manifest.json").read_text(
            encoding="utf-8")
        manifest = json.loads(manifest_text)
        if str(manifest["scout_model"]) != scout_model:
            raise ValueError(
                f"clip {clip}: attempt scout model "
                f"{manifest['scout_model']!r} != {scout_model!r}")
        if str(manifest["scout_prompt_version"]) != SCOUT_PROMPT_VERSION:
            raise ValueError(
                f"clip {clip}: attempt prompt version "
                f"{manifest['scout_prompt_version']!r} != "
                f"{SCOUT_PROMPT_VERSION!r}")
        entries[clip] = {
            "clip_id": clip,
            "attempt_path": _rel(attempt, repo),
            # binds the ENTIRE finalized attempt (records, raw provider
            # responses, status, checksums, manifest), path-aware
            "clip_dataset_sha256": tree_dataset_sha256(attempt),
            # kept as a cheap manifest-only cross-check; identity uses
            # clip_dataset_sha256
            "clip_manifest_sha256": sha256_text(manifest_text),
            "frames_manifest_sha256": str(
                manifest["frames_manifest_sha256"]),
            "record_count": len(manifest["records"]),
            "status": "succeeded",
        }
    payload = {
        "kind": "scout-collection-v1",
        "collection_id": collection_id,
        "collection_path": _rel(path, repo),
        "scout_model": scout_model,
        "scout_prompt_version": SCOUT_PROMPT_VERSION,
        "clips": entries,
    }
    payload["collection_sha256"] = collection_canonical_sha256(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")
    return path


def verify_collection_clip(
    repo: Path, collection: dict[str, Any], clip_id: str,
) -> Path:
    """Membership + COMPLETE-dataset verification; returns the verified
    attempt (or frozen dataset) path for ledger construction.

    Recomputes: the canonical collection digest (binding kind, id,
    model identity, prompt identity, and the whole clip-to-digest
    mapping), the clip's frame-manifest hash, and the clip's path-aware
    clip_dataset_sha256 over EVERY file in the dataset; for generated
    scout attempts it additionally verifies the attempt's own
    checksums.sha256 and the manifest's model/prompt identity. Any
    changed record, raw response, status file, checksum file, scout
    manifest, clip mapping, model identity, or prompt identity is
    rejected."""
    clips = collection.get("clips") or {}
    entry = clips.get(clip_id)
    if entry is None:
        raise ValueError(
            f"clip {clip_id!r} is not part of scout collection "
            f"{collection.get('collection_id')!r} "
            f"(contains: {sorted(clips)})")
    if (collection_canonical_sha256(collection)
            != str(collection.get("collection_sha256"))):
        raise ValueError(
            "collection_sha256 does not match the canonical digest of "
            "the collection's own content (kind/id/model/prompt/clip "
            f"mapping tampered) for {collection.get('collection_id')!r}")
    frames = load_frames(repo, clip_id)
    if frames_manifest_hash(frames) != str(
            entry["frames_manifest_sha256"]):
        raise ValueError(
            f"frames-manifest hash mismatch for {clip_id}: the frame "
            "names, timestamps, or claimed hashes changed since the "
            "collection was frozen")
    verify_frames(repo, frames)   # actual jpg bytes vs claimed hashes
    root = repo / str(entry["attempt_path"])
    if tree_dataset_sha256(root) != str(entry["clip_dataset_sha256"]):
        raise ValueError(
            f"clip dataset hash mismatch for {clip_id}: a file in the "
            "dataset tree changed after collection construction")
    kind = str(collection.get("kind"))
    if kind == "scout-collection-v1":
        if not ScoutRunner._checksums_verify(root):
            raise ValueError(
                f"attempt checksums.sha256 fails verification for "
                f"{clip_id}")
        manifest_text = (root / "scout_manifest.json").read_text(
            encoding="utf-8")
        if ("clip_manifest_sha256" in entry
                and sha256_text(manifest_text)
                != str(entry["clip_manifest_sha256"])):
            raise ValueError(
                f"clip-manifest hash mismatch for {clip_id}")
        manifest = json.loads(manifest_text)
        if str(manifest["scout_model"]) != str(
                collection.get("scout_model")):
            raise ValueError(
                f"scout model identity mismatch for {clip_id}: attempt "
                f"{manifest['scout_model']!r} vs collection "
                f"{collection.get('scout_model')!r}")
        if str(manifest["scout_prompt_version"]) != str(
                collection.get("scout_prompt_version")):
            raise ValueError(
                f"scout prompt identity mismatch for {clip_id}")
        return root
    if kind == "frozen-3.1-collection-v1":
        return root
    raise ValueError(f"unknown scout collection kind: {kind!r}")


def scout_dataset_hash(attempt_dir: Path) -> str:
    return sha256_text(
        (attempt_dir / "scout_manifest.json").read_text(
            encoding="utf-8"))


def ledger_from_scout(attempt_dir: Path) -> VisualLedger:
    """Hard ledger from a scout attempt: ONLY ``observed`` items enter;
    ``uncertain`` items surface as creative affordances, never as
    fact."""
    manifest = json.loads(
        (attempt_dir / "scout_manifest.json").read_text(
            encoding="utf-8"))
    entries: list[LedgerEntry] = []
    for rel in manifest["records"]:
        rec = ScoutRecord.model_validate_json(
            (attempt_dir / rel).read_text(encoding="utf-8"))
        observed = [i.text for group in (
            rec.entities, rec.attributes, rec.actions,
            rec.spatial_relations) for i in group
            if i.status == "observed"]
        uncertain = [i.text for group in (
            rec.entities, rec.attributes, rec.actions,
            rec.spatial_relations, rec.changes) for i in group
            if i.status == "uncertain"]
        entries.append(LedgerEntry(
            time_s=rec.time_s,
            frame_file=Path(rec.frame_path).name,
            labels=observed,
            negatives=[i.text for i in rec.negative_evidence
                       if i.status == "observed"],
            occlusions=[i.text for i in rec.occlusions
                        if i.status == "observed"],
            changes=[i.text for i in rec.changes
                     if i.status == "observed"],
            confidences=[],
            source_record=rel,
            uncertain_affordances=uncertain,
        ))
    entries.sort(key=lambda e: e.time_s)
    return VisualLedger(clip_id=str(manifest["clip_id"]), entries=entries)
