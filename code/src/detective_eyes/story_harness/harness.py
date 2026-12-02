"""Role-separated story harness: showrunner → two writers → editor →
deterministic canonizer, with an immutable, resumable session layout.

Correction pass 2026-07-23: model identity is part of every identity
surface (session id, bible cache key, records, final output); causally
valid FRAMES are attached per role (seeds/director ≤ 8 s; showrunner and
editor current+previous; both writers the same current frame; repair the
failed beat's writer frames); writers return typed ProseCandidate
envelopes and only the SELECTED candidate's validated realized delta is
committed. Raw records store repo-relative image paths, timestamps, and
sha256 — never base64 payloads.
"""

from __future__ import annotations

import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .. import __version__
from ..prompts import PromptRegistry
from ..providers.base import GenerationRequest, GenerationResult, Provider
from .models import MODEL_STATUS, request_payload, verify_reported_model
from .state import (
    BeatCard,
    EditorVerdict,
    ProseCandidate,
    StateSnapshot,
    StoryBible,
    StoryCanon,
    VisualLedger,
    canonize,
    extract_json,
    sha256_text,
    state_hash,
)
from .timeline import (
    OBS_WINDOW_S,
    FrameRef,
    beat_frames,
    beat_schedule,
    build_ledger,
    config_parts,
    ledger_text,
    ledger_view,
    load_frames,
    seed_frames,
)

#: Frozen decoding parameters per role (identical across all four cells;
#: how they reach the wire is the per-model policy in models.py).
PARAMS: dict[str, tuple[float, float, int]] = {
    "seed": (0.9, 0.95, 500),
    "director": (0.3, 0.9, 200),
    "showrunner": (0.5, 0.9, 450),
    "prose": (0.85, 0.95, 200),
    "editor": (0.3, 0.9, 220),
    "repair": (0.7, 0.95, 220),
}

STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed_retryable"


class BeatFailure(RuntimeError):
    """A beat could not produce a committable candidate."""


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")


def _dramatic_from_bible(bible: StoryBible) -> StateSnapshot:
    from .state import DramaticState

    return StateSnapshot(
        canon=bible.initial_canon.model_copy(deep=True),
        dramatic=DramaticState(
            protagonist=bible.focal_character,
            want=bible.want,
            obstacle=bible.obstacle,
            stakes=bible.stakes,
            secret=bible.secret,
            relationship=bible.relationship,
            motif=bible.motif,
            open_loops=list(bible.open_loops),
        ),
    )


class StoryHarness:
    def __init__(
        self,
        prompts: PromptRegistry,
        provider: Provider,
        out_root: Path,
        repo: Path,
        allow_unverified_prompts: bool = False,
        narrator_reasoning: str = "medium",
    ) -> None:
        self.prompts = prompts
        self.provider = provider
        self.out_root = out_root
        self.repo = repo
        self.allow_unverified = allow_unverified_prompts
        #: identity-bearing experimental parameter; every session record
        #: must declare the SAME level or the session fails loudly
        self.narrator_reasoning = narrator_reasoning
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._current_model = ""

    # -- provenance-preserving call wrapper -----------------------------

    def _call(
        self, raw_dir: Path, call_name: str, kind: str, user_text: str,
        max_input_time_s: float, calls: list[dict[str, Any]],
        images: list[FrameRef] | None = None,
    ) -> GenerationResult:
        images = images or []
        for frame in images:
            if frame.time_s > max_input_time_s + 1e-9:
                raise BeatFailure(
                    f"causality violation: frame at {frame.time_s}s "
                    f"attached to a call bounded at {max_input_time_s}s")
        temperature, top_p, max_tokens = PARAMS[kind]
        started = time.monotonic()
        result = self.provider.generate(GenerationRequest(
            system="", user_text=user_text,
            image_paths=tuple(f.abs_path(self.repo) for f in images),
            temperature=temperature, top_p=top_p, max_tokens=max_tokens,
            seed=None,
        ))
        ended = time.monotonic()
        verify_reported_model(self._current_model,
                              result.reported_model_id,
                              getattr(self.provider, "name", ""))
        record = {
            "call": call_name,
            "role": kind,
            "requested_model": self._current_model,
            "narrator_reasoning": self.narrator_reasoning,
            "reported_model_id": result.reported_model_id,
            "max_input_time_s": max_input_time_s,
            "images": [f.meta() for f in images],
            "latency_ms": result.latency_ms,
            "wall_start_s": round(started, 6),
            "wall_end_s": round(ended, 6),
            "retries": result.retries,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "reasoning_tokens": result.reasoning_tokens,
        }
        calls.append(record)
        _write_json(raw_dir / f"{call_name}.json", {
            "request": {"user_text": user_text,
                        "payload_policy": request_payload(
                            self._current_model,
                            GenerationRequest(
                                system="", user_text="",
                                temperature=temperature, top_p=top_p,
                                max_tokens=max_tokens),
                            reasoning=self.narrator_reasoning)
                        if self._current_model in MODEL_STATUS else
                        {"note": "fake/test model"}},
            "response": {"text": result.text},
            **record,
        })
        return result

    def _render(self, name: str, **variables: object) -> str:
        return self.prompts.render(
            name, allow_unverified=self.allow_unverified, **variables)

    def _policy(self, scope: str) -> str:
        return self._render(
            "fiction_policy_h" if scope == "H" else "fiction_policy_e")

    def _cadence(self, cadence_s: int) -> str:
        return self._render(
            "cadence_4s" if cadence_s == 4 else "cadence_8s")

    # -- story bible (per clip x replicate x scope x MODEL) --------------

    def ensure_bible(
        self, clip_id: str, scope: str, replicate: int, model: str,
        scout_identity: dict[str, str], ledger: VisualLedger,
        frames: list[FrameRef],
        calls: list[dict[str, Any]], raw_dir: Path,
    ) -> tuple[StoryBible, str]:
        scout8 = (f"{scout_identity['collection_sha256'][:8]}c"
                  f"{scout_identity['clip_dataset_sha256'][:8]}")
        # the reasoning level is part of the cache key: minimal and
        # medium sessions can never collide or share a bible
        bible_dir = self.out_root / "_bibles" / (
            f"{clip_id}_{scope}_{replicate}_{model}"
            f"_{self.narrator_reasoning}_s{scout8}")
        bible_path = bible_dir / "story_bible.json"
        # The directory key truncates the digests to 8 hex chars; the
        # FULL scout identity is claimed atomically alongside it and
        # confirmed on every cache hit, so a truncation collision can
        # never silently reuse a bible from a different scout dataset.
        bible_dir.mkdir(parents=True, exist_ok=True)
        identity_path = bible_dir / "scout_identity.json"
        serialized_identity = json.dumps(
            {**scout_identity,
             "narrator_reasoning": self.narrator_reasoning},
            indent=2, sort_keys=True) + "\n"
        id_tmp = bible_dir / f".idtmp-{os.getpid()}"
        id_tmp.write_text(serialized_identity, encoding="utf-8")
        try:
            os.link(id_tmp, identity_path)
            id_tmp.unlink()
        except FileExistsError:
            id_tmp.unlink()
            if (identity_path.read_text(encoding="utf-8")
                    != serialized_identity):
                raise ValueError(
                    "bible cache digest-truncation collision: full "
                    f"scout identity mismatch for {bible_dir.name}"
                ) from None
        if bible_path.exists():
            text = bible_path.read_text(encoding="utf-8")
            return StoryBible.model_validate_json(text), sha256_text(text)

        view = ledger_view(ledger, OBS_WINDOW_S)
        vtext = ledger_text(view, last_n=10)
        policy = self._policy(scope)
        init_frames = seed_frames(frames)

        def seed(which: str) -> GenerationResult:
            return self._call(
                raw_dir, f"seed_writer_{which.lower()}", "seed",
                self._render(f"seed_writer_{which.lower()}",
                             fiction_policy=policy, observations=vtext,
                             replicate=replicate),
                OBS_WINDOW_S, calls, images=init_frames)

        fut_a = self._pool.submit(seed, "A")
        fut_b = self._pool.submit(seed, "B")
        cand_a, cand_b = fut_a.result().text, fut_b.result().text

        director = self._call(
            raw_dir, "seed_director", "director",
            self._render("seed_director", fiction_policy=policy,
                         observations=vtext, seed_a=cand_a, seed_b=cand_b),
            OBS_WINDOW_S, calls, images=init_frames)
        choice_obj = extract_json(director.text)
        choice = str(choice_obj.get("choice", ""))
        chosen = {"A": cand_a, "B": cand_b}.get(choice)

        bible: StoryBible | None = None
        if chosen is not None:
            bible = self._parse_bible(chosen, clip_id, scope, replicate)
        if bible is None:
            repair = self._call(
                raw_dir, "seed_repair", "repair",
                self._render("seed_repair", fiction_policy=policy,
                             observations=vtext, seed_a=cand_a,
                             seed_b=cand_b,
                             reasons=json.dumps(
                                 choice_obj.get("reasons", []))),
                OBS_WINDOW_S, calls, images=init_frames)
            bible = self._parse_bible(repair.text, clip_id, scope, replicate)
        if bible is None:
            raise BeatFailure("story bible failed after targeted repair")

        bible_dir.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            json.loads(bible.model_dump_json()), ensure_ascii=False,
            indent=2, sort_keys=True) + "\n"
        tmp = bible_dir / f".tmp-{os.getpid()}"
        tmp.write_text(serialized, encoding="utf-8")
        try:
            os.link(tmp, bible_path)   # atomic claim (immutability)
            tmp.unlink()
        except FileExistsError:
            tmp.unlink()
            text = bible_path.read_text(encoding="utf-8")
            return StoryBible.model_validate_json(text), sha256_text(text)
        _write_json(bible_dir / "provenance.json", {
            "model": model,
            "candidates_sha256": [sha256_text(cand_a), sha256_text(cand_b)],
            "director_choice": choice,
        })
        return bible, sha256_text(serialized)

    @staticmethod
    def _parse_bible(text: str, clip_id: str, scope: str,
                     replicate: int) -> StoryBible | None:
        try:
            data = extract_json(text)
            canon_raw = data.pop("initial_canon", {})
            return StoryBible(
                clip_id=clip_id,
                fiction_scope=scope,  # validated by pydantic Literal
                replicate=replicate,
                initial_canon=StoryCanon.model_validate(canon_raw),
                **{k: data[k] for k in (
                    "premise", "focal_character", "want", "obstacle",
                    "stakes", "secret", "relationship", "motif", "voice",
                    "open_loops", "visual_anchors")},
            )
        except (ValueError, KeyError, ValidationError):
            return None

    # -- session ---------------------------------------------------------

    def latest_status(self, session_id: str) -> str | None:
        best: str | None = None
        for attempt in sorted((self.out_root / session_id).glob(
                "attempt-*")):
            status_file = attempt / "status.json"
            if status_file.exists():
                best = str(json.loads(
                    status_file.read_text(encoding="utf-8"))["status"])
        return best

    def _reserve_attempt(self, session_id: str) -> tuple[Path, Path]:
        sdir = self.out_root / session_id
        sdir.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            final = sdir / f"attempt-{n:03d}"
            work = sdir / f"attempt-{n:03d}.tmp"
            if not final.exists() and not work.exists():
                work.mkdir()
                return work, final
            n += 1

    def run_session(self, record: dict[str, Any]) -> str:
        session_id = str(record["session_id"])
        if self.latest_status(session_id) == STATUS_SUCCEEDED:
            raise FileExistsError(
                f"session {session_id} already succeeded; refusing to "
                "re-run (immutability rule)")
        config = str(record["config"])
        clip_id = str(record["clip_id"])
        replicate = int(record["replicate"])
        model = str(record["model"])
        scout = record.get("scout") or {}
        for key in ("kind", "collection_path", "collection_sha256",
                    "clip_dataset_sha256"):
            if not str(scout.get(key, "")).strip():
                raise ValueError("session record lacks a scout identity")
        if str(record.get("narrator_reasoning", "")) \
                != self.narrator_reasoning:
            raise ValueError(
                f"narrator reasoning mismatch: record declares "
                f"{record.get('narrator_reasoning')!r} but this harness "
                f"is configured for {self.narrator_reasoning!r}")
        scope, cadence_s = config_parts(config)
        self._current_model = model

        work, final_dir = self._reserve_attempt(session_id)
        raw_dir = work / "raw_provider_responses"
        raw_dir.mkdir()
        calls: list[dict[str, Any]] = []

        _write_json(work / "manifest_record.json", record)
        _write_json(work / "environment.json", {
            "detective_eyes_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "provider": getattr(self.provider, "name", "unknown"),
            "requested_model": model,
            "narrator_reasoning": self.narrator_reasoning,
            "model_status": MODEL_STATUS.get(model, "test model"),
            "scout": {k: scout.get(k) for k in (
                "kind", "collection_id", "collection_path",
                "scout_model", "scout_prompt_version",
                "collection_sha256", "clip_dataset_sha256",
                "frames_manifest_sha256", "attempt_path")},
            "prompt_registry_version": self.prompts.version,
            "allow_unverified_prompts": self.allow_unverified,
            "git": "not a git repository (worktree state recorded as "
                   "dirty-untracked by policy)",
            "started_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        _write_json(work / "status.json", {"status": "running"})
        started = time.monotonic()
        try:
            self._run_pipeline(record, work, raw_dir, calls, clip_id,
                               scope, cadence_s, replicate, model, scout)
        except Exception as exc:
            _write_json(work / "status.json", {
                "status": STATUS_FAILED, "error": str(exc),
                "wall_clock_s": time.monotonic() - started,
            })
            self._finalize(work, final_dir)
            return STATUS_FAILED
        _write_json(work / "status.json", {
            "status": STATUS_SUCCEEDED,
            "wall_clock_s": time.monotonic() - started,
        })
        self._finalize(work, final_dir)
        return STATUS_SUCCEEDED

    def _run_pipeline(
        self, record: dict[str, Any], work: Path, raw_dir: Path,
        calls: list[dict[str, Any]], clip_id: str, scope: str,
        cadence_s: int, replicate: int, model: str,
        scout: dict[str, Any],
    ) -> None:
        from .scout import (
            collection_canonical_sha256,
            ledger_from_scout,
            verify_collection_clip,
        )

        # Session-start verification, BEFORE any provider call: the
        # collection manifest must load; its stored digest must equal
        # BOTH the canonical recomputation of its own content AND the
        # digest this session was planned against; the clip must be a
        # member whose complete dataset tree, attempt checksums, model
        # identity, and prompt identity all verify.
        collection = json.loads(
            (self.repo / str(scout["collection_path"])).read_text(
                encoding="utf-8"))
        if (collection_canonical_sha256(collection)
                != str(collection.get("collection_sha256"))):
            raise ValueError(
                "scout collection hash mismatch: stored "
                "collection_sha256 does not match the canonical digest "
                f"of {scout['collection_path']} (content tampered)")
        if (str(collection.get("collection_sha256"))
                != str(scout["collection_sha256"])):
            raise ValueError(
                "scout collection hash mismatch: the manifest at "
                f"{scout['collection_path']} is not the collection this "
                "session was planned against")
        for key in ("scout_model", "scout_prompt_version"):
            if str(collection.get(key)) != str(scout.get(key)):
                raise ValueError(
                    f"scout {key} mismatch: record and collection "
                    "disagree")
        dataset_root = verify_collection_clip(
            self.repo, collection, clip_id)
        entry_sha = str(
            collection["clips"][clip_id]["clip_dataset_sha256"])
        if entry_sha != str(scout["clip_dataset_sha256"]):
            raise ValueError(
                f"scout clip dataset hash mismatch for {clip_id}: "
                "record and collection disagree")
        if str(collection["kind"]) == "scout-collection-v1":
            ledger = ledger_from_scout(dataset_root)
        else:
            # frozen-3.1-collection-v1: the ledger is built from the
            # SAME verified tree whose clip_dataset_sha256 was just
            # recomputed — verification and use can never diverge.
            ledger = build_ledger(self.repo, clip_id,
                                  obs_dir=dataset_root)
        frames = load_frames(self.repo, clip_id)
        with (work / "visual_ledger.jsonl").open(
                "w", encoding="utf-8") as fh:
            for entry in ledger.entries:
                fh.write(entry.model_dump_json() + "\n")

        scout_identity = {
            "collection_sha256": str(scout["collection_sha256"]),
            "clip_dataset_sha256": str(scout["clip_dataset_sha256"]),
        }
        bible, bible_sha = self.ensure_bible(
            clip_id, scope, replicate, model, scout_identity, ledger,
            frames, calls, raw_dir)
        (work / "story_bible.json").write_text(
            json.dumps(json.loads(bible.model_dump_json()),
                       ensure_ascii=False, indent=2, sort_keys=True)
            + "\n", encoding="utf-8")

        snapshot = _dramatic_from_bible(bible)
        policy = self._policy(scope)
        cadence = self._cadence(cadence_s)
        schedule = beat_schedule(cadence_s)
        sentences: list[dict[str, Any]] = []
        recent_prose: list[str] = []
        beats_path = work / "beats.jsonl"

        for i, t in enumerate(schedule, 1):
            beat = self._run_beat(
                raw_dir, calls, ledger, frames, snapshot, policy, cadence,
                i, t, cadence_s, recent_prose)
            snapshot = beat["snapshot_after_obj"]
            for j, s in enumerate(beat["delta"]["sentences"]):
                sentences.append({
                    "sentence_index": len(sentences) + 1,
                    "beat_index": i,
                    "beat_time_s": t,
                    "within_beat": j,
                    "text": s,
                })
                recent_prose.append(s)
            recent_prose = recent_prose[-8:]
            beat.pop("snapshot_after_obj")
            with beats_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(beat, ensure_ascii=False,
                                    sort_keys=True) + "\n")

        role_latency: dict[str, list[float]] = {}
        for c in calls:
            role_latency.setdefault(str(c["role"]), []).append(
                float(c["latency_ms"]))
        _write_json(work / "final.json", {
            "session_id": record["session_id"],
            "config": record["config"],
            "clip_id": clip_id,
            "fiction_scope": scope,
            "cadence_s": cadence_s,
            "replicate": replicate,
            "model": model,
            "narrator_reasoning": self.narrator_reasoning,
            "model_status": MODEL_STATUS.get(model, "test model"),
            "scout_model": scout.get("scout_model"),
            "scout_collection_id": scout.get("collection_id"),
            "scout_collection_sha256": scout.get("collection_sha256"),
            "scout_clip_dataset_sha256": scout.get(
                "clip_dataset_sha256"),
            "story_bible_sha256": bible_sha,
            "n_beats": len(schedule),
            "n_sentences": len(sentences),
            "sentences": sentences,
            "transcript": " ".join(s["text"] for s in sentences),
            "api_calls": len(calls),
            "prompt_tokens": sum(
                int(c["prompt_tokens"] or 0) for c in calls),
            "completion_tokens": sum(
                int(c["completion_tokens"] or 0) for c in calls),
            "reasoning_tokens": sum(
                int(c.get("reasoning_tokens") or 0) for c in calls),
            "role_latency_ms": {
                k: {"n": len(v), "mean": sum(v) / len(v), "max": max(v)}
                for k, v in role_latency.items()},
        })

        from .diagnostics import run_diagnostics

        _write_json(work / "automatic_metrics.json",
                    run_diagnostics(work))

    def _parse_candidate(self, text: str) -> ProseCandidate | None:
        try:
            return ProseCandidate.model_validate(extract_json(text))
        except (ValueError, ValidationError):
            return None

    def _run_beat(
        self, raw_dir: Path, calls: list[dict[str, Any]],
        ledger: VisualLedger, frames: list[FrameRef],
        snapshot: StateSnapshot, policy: str, cadence: str,
        beat_index: int, beat_time_s: float, cadence_s: int,
        recent_prose: list[str],
    ) -> dict[str, Any]:
        sentence_count = 1 if cadence_s == 4 else 2
        view = ledger_view(ledger, beat_time_s)
        vtext = ledger_text(view)
        state_text = snapshot.model_dump_json()
        prose_text = " ".join(recent_prose[-6:]) or "(story not begun)"
        name = f"beat_{beat_index:03d}"
        current, previous = beat_frames(frames, beat_time_s)
        pair_frames = ([previous, current] if previous is not None
                       else [current])
        writer_frames = [current]

        card = self._plan_card(
            raw_dir, calls, name, policy, cadence, vtext, state_text,
            prose_text, beat_index, beat_time_s, sentence_count,
            pair_frames)
        card_text = json.dumps(
            json.loads(card.model_dump_json()), ensure_ascii=False,
            sort_keys=True)

        def write(which: str) -> GenerationResult:
            return self._call(
                raw_dir, f"{name}_writer_{which.lower()}", "prose",
                self._render(f"prose_writer_{which.lower()}",
                             fiction_policy=policy, cadence=cadence,
                             beat_card=card_text, recent_prose=prose_text),
                beat_time_s, calls, images=writer_frames)

        fut_a = self._pool.submit(write, "A")
        fut_b = self._pool.submit(write, "B")
        res_a, res_b = fut_a.result(), fut_b.result()
        raw_cand = {"A": res_a.text.strip(), "B": res_b.text.strip()}
        parsed = {"A": self._parse_candidate(raw_cand["A"]),
                  "B": self._parse_candidate(raw_cand["B"])}

        editor = self._call(
            raw_dir, f"{name}_editor", "editor",
            self._render("editor", fiction_policy=policy, cadence=cadence,
                         beat_card=card_text, state=state_text,
                         observations=vtext,
                         candidate_a=raw_cand["A"],
                         candidate_b=raw_cand["B"]),
            beat_time_s, calls, images=pair_frames)
        verdict = self._parse_verdict(editor.text)

        repair_used = False
        selected: ProseCandidate | None = None
        selected_label = ""
        if verdict is not None and verdict.decision in ("A", "B"):
            selected = parsed[verdict.decision]
            selected_label = verdict.decision
        error = ""
        result: tuple[StateSnapshot, dict[str, Any]] | None = None
        if selected is not None:
            try:
                result = canonize(snapshot, card, selected)
            except ValueError as exc:
                error = str(exc)
                result = None
        if result is None:
            repair_used = True
            reasons = (verdict.reasons + verdict.hard_gate_failures
                       if verdict is not None else ["malformed verdict"])
            if selected is None and verdict is not None \
                    and verdict.decision in ("A", "B"):
                reasons = [*reasons,
                           "selected candidate envelope was malformed"]
            if error:
                reasons = [*reasons, error]
            repaired = self._call(
                raw_dir, f"{name}_repair", "repair",
                self._render("beat_repair", fiction_policy=policy,
                             cadence=cadence, beat_card=card_text,
                             candidate_a=raw_cand["A"],
                             candidate_b=raw_cand["B"],
                             reasons=json.dumps(reasons)),
                beat_time_s, calls, images=writer_frames)
            selected = self._parse_candidate(repaired.text)
            selected_label = "repair"
            if selected is None:
                raise BeatFailure(
                    f"beat {beat_index}: repair envelope malformed")
            result = canonize(snapshot, card, selected)  # raises on fail

        assert selected is not None
        new_snapshot, delta = result
        writer_calls = [c for c in calls
                        if c["call"] in (f"{name}_writer_a",
                                         f"{name}_writer_b")]
        crit = (
            next(float(c["latency_ms"]) for c in calls
                 if c["call"] == f"{name}_showrunner")
            + max(float(c["latency_ms"]) for c in writer_calls)
            + next(float(c["latency_ms"]) for c in calls
                   if c["call"] == f"{name}_editor")
        )
        return {
            "beat_index": beat_index,
            "beat_time_s": beat_time_s,
            "beat_card": json.loads(card_text),
            "beat_card_locked_text": card_text,
            "candidate_a": raw_cand["A"],
            "candidate_b": raw_cand["B"],
            "candidate_a_parsed": (json.loads(
                parsed["A"].model_dump_json()) if parsed["A"] else None),
            "candidate_b_parsed": (json.loads(
                parsed["B"].model_dump_json()) if parsed["B"] else None),
            "writer_images": [f.meta() for f in writer_frames],
            "editor_images": [f.meta() for f in pair_frames],
            "writer_windows": {
                "A": [writer_calls[0]["wall_start_s"],
                      writer_calls[0]["wall_end_s"]],
                "B": [writer_calls[1]["wall_start_s"],
                      writer_calls[1]["wall_end_s"]],
            },
            "editor_verdict": (json.loads(verdict.model_dump_json())
                               if verdict is not None else None),
            "repair_used": repair_used,
            "selected_label": selected_label,
            "selected_text": selected.text,
            "selected_candidate": json.loads(selected.model_dump_json()),
            "delta": delta,
            "state_before": state_hash(snapshot),
            "state_after": state_hash(new_snapshot),
            "critical_path_ms": crit,
            "snapshot_after_obj": new_snapshot,
        }

    def _plan_card(
        self, raw_dir: Path, calls: list[dict[str, Any]], name: str,
        policy: str, cadence: str, vtext: str, state_text: str,
        prose_text: str, beat_index: int, beat_time_s: float,
        sentence_count: int, images: list[FrameRef],
    ) -> BeatCard:
        prompt = self._render(
            "showrunner", fiction_policy=policy, cadence=cadence,
            observations=vtext, state=state_text, recent_prose=prose_text,
            beat_index=beat_index, beat_time_s=int(beat_time_s),
            sentence_count=sentence_count)
        for attempt in range(2):
            reply = self._call(
                raw_dir,
                f"{name}_showrunner" if attempt == 0
                else f"{name}_showrunner_retry",
                "showrunner", prompt, beat_time_s, calls, images=images)
            try:
                data = extract_json(reply.text)
                data.pop("beat_index", None)
                data.pop("beat_time_s", None)
                return BeatCard(beat_index=beat_index,
                                beat_time_s=beat_time_s, **data)
            except (ValueError, ValidationError, TypeError) as exc:
                if attempt == 1:
                    raise BeatFailure(
                        f"showrunner card invalid: {exc}") from exc
                prompt += ("\nYour previous reply was invalid "
                           f"({exc}); return ONLY the JSON object.")
        raise BeatFailure("unreachable")

    @staticmethod
    def _parse_verdict(text: str) -> EditorVerdict | None:
        try:
            return EditorVerdict.model_validate(extract_json(text))
        except (ValueError, ValidationError):
            return None

    def _finalize(self, work: Path, final_dir: Path) -> None:
        import hashlib

        checksums = []
        for path in sorted(work.rglob("*")):
            if path.is_file() and path.name != "checksums.sha256":
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                checksums.append(
                    f"{digest}  {path.relative_to(work).as_posix()}")
        (work / "checksums.sha256").write_text(
            "\n".join(checksums) + "\n", encoding="utf-8")
        os.replace(work, final_dir)
