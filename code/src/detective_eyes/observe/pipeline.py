"""Observe pipeline: M1 records -> eye-path selection -> M3 crops -> M5 interpreter.

Design contract (docs/design/observational_pipeline_v1.md, author-signed):
- D1: no wide pass; the FULL FRAME accompanies every crop as implicit context.
- D2: two eye-path policies, piloted head-to-head for the author's choice:
    policy "a" (content-driven): the strongest candidate each tick decides;
    policy "b" (writerly alternation): detail -> relation -> abstraction cycle.
- D5: one sentence per 4 s tick, 60-140 characters requested of the model.
- M2 (beyond-AOI) is OFF pending D3; scan flags are carried but unused.
- Dedicated OCR deferred: the interpreter reads printed text from the crop.

Session output mirrors the review player's expected attempt layout so pilot
outputs appear alongside earlier stimuli without player changes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..logging import get_logger
from ..prompts import PromptRegistry
from ..providers.base import GenerationRequest, GenerationResult, Provider

log = get_logger(__name__)

#: Generation parameters for the clean-room pipeline (logged per run; these
#: are observe-v1 constants, unrelated to the certified legacy values).
PARAMS: dict[str, tuple[float, float, int]] = {
    "sentence": (0.8, 0.95, 200),
    "summary": (0.4, 0.9, 192),
    # Policy c returns a small JSON envelope around the sentence.
    "free": (0.8, 0.95, 400),
    # Policy d move chooser: one word back, low temperature.
    "choose": (0.2, 0.9, 10),
    # Policy e case file: facts / obvious line / doubt / open question.
    "case": (0.4, 0.9, 320),
    # Extracted title for the reader-facing write-up (GUI, DECISIONS §T).
    "title": (0.6, 0.9, 30),
    # P1 selective write-up (reader-facing prose composed at close).
    "writeup": (0.7, 0.95, 800),
    # Pre-scan survey outline (author-approved): evidence-side case sketch.
    "outline": (0.5, 0.9, 600),
}

#: Policy f writer overrides (P4: agency-residual ending).
F_WRITER_OVERRIDES = {
    "doubt": "interpret_doubt_f",
    "reassemble": "interpret_reassemble_f2",
}

#: Policy d (author-approved synthesis): b's separated move writers, freed
#: from the cycle by a per-tick chooser.
HYBRID_MOVES = ("detail", "relation", "abstraction")
#: Policy e (Points-and-Lines partial test, author-approved): d plus the
#: trace (line across time) and doubt (negative evidence) writers.
E_MOVES = ("detail", "relation", "trace", "doubt", "abstraction")
#: Policy e ending affordance: the final N ticks reassemble the case file
#: (break the obvious line, then redraw it). An affordance, not a schedule —
#: offline it anchors to the known clip end; live it will anchor to END.
REASSEMBLE_TAIL = 2
#: Detective Eyes opening affordance (author-signed): the first three ticks
#: are structured slots — SCENE (the ordinary, wide), HABIT (the person or
#: the absent person read from traces), HOOK (the overlooked pick, flat).
#: Symmetric with the reassemble close; the chooser rules everything between.
OPENING_MOVES = ("open_scene", "open_habit", "open_hook")
#: Sessions shorter than opening + tail + a middle skip the opening.
OPENING_MIN_TICKS = 7

#: Policy c (D7): the narrator's move menu — a menu, never a schedule.
FREE_MOVES = ("glance", "dwell", "connect", "return", "step_back")
MAX_THREADS = 3
#: Pilot round 2 (author-directed): elevation-strategy variants of the
#: free-eye prompt, compared head-to-head on identical inputs.
FREE_COMPONENTS = {
    "base": "interpret_free",
    "s1": "interpret_free_s1",    # recalibrated pacing line
    "s2": "interpret_free_s2",    # emergent undercurrent state
    "s12": "interpret_free_s12",  # both
}
#: Crops attached per tick: top-2 by score plus the overlooked pick, so the
#: writer can actually dwell on the thing a passerby would miss.
FREE_CROPS = 3

SUMMARY_EVERY = 5  # refresh carried summary after this many new sentences
MEMORY_WINDOW = 3
NOVELTY_WINDOW = 2  # ticks a label is penalized after being narrated
NOVELTY_PENALTY = 0.3
#: M2 cadence (pilot default, logged in config — tunable by the author):
#: with beyond-AOI ON, every BEYOND_EVERY-th tick draws from the overlooked
#: pool instead of the top-score pool.
BEYOND_EVERY = 4
#: Labels of the last N beyond picks are excluded from the overlooked pool
#: (author-directed fix: the ordinary novelty window is shorter than the
#: beyond cadence, which let the same fixture narrate twice in d+M2).
BEYOND_NOVELTY = 3

EYE_PATH_CYCLE = ("detail", "relation", "abstraction")

DEFAULT_SUMMARY = "(the narration is just beginning)"
DEFAULT_MEMORY = "(none yet)"


@dataclass(frozen=True)
class Candidate:
    region_id: int
    label: str
    det_score: float
    saliency_mean: float
    depth_layer: str
    periphery: bool
    low_saliency: bool
    crop: Path
    #: Region box normalized to the frame ([x0, y0, x1, y1] fractions);
    #: None for records that predate box persistence. Used by the live
    #: app's anchored-overlay mode — never by policy logic.
    box_norm: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class FrameObservation:
    frame: Path
    candidates: tuple[Candidate, ...]
    #: Policy e (Points-and-Lines): what is notably absent / what blocks the
    #: view — the evidence class captioners discard. Empty for old records.
    negative_facts: tuple[str, ...] = ()
    occlusions: tuple[str, ...] = ()
    #: P3 change detection: "name (appeared|moved|gone|altered)" strings
    #: judged against the previous frame. Empty for old records.
    changes: tuple[str, ...] = ()


def normalized_box(
    cand: dict[str, Any], size: object
) -> tuple[float, float, float, float] | None:
    """Normalize a record's pixel box to frame fractions; None if absent."""
    box = cand.get("box")
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or not isinstance(size, (list, tuple)) or len(size) != 2):
        return None
    w, h = float(size[0]), float(size[1])
    if w <= 0 or h <= 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in box)
    return (max(0.0, min(1.0, x0 / w)), max(0.0, min(1.0, y0 / h)),
            max(0.0, min(1.0, x1 / w)), max(0.0, min(1.0, y1 / h)))


def load_observations(
    obs_dir: Path, frames_dir: Path
) -> list[FrameObservation]:
    """Pair scan records with their frames, in tick order."""
    out: list[FrameObservation] = []
    for rec_path in sorted(obs_dir.glob("frame_*.json")):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        frame = frames_dir / rec["frame"]
        if not frame.is_file():
            raise FileNotFoundError(f"frame missing for record {rec_path}: {frame}")
        cands = tuple(
            Candidate(
                region_id=int(c["region_id"]),
                label=str(c["label"]),
                det_score=float(c["det_score"]),
                saliency_mean=float(c["saliency_mean"]),
                depth_layer=str(c["depth_layer"]),
                periphery=bool(c["periphery"]),
                low_saliency=bool(c["low_saliency"]),
                crop=obs_dir / c["crop"],
                box_norm=normalized_box(c, rec.get("size")),
            )
            for c in rec["candidates"]
        )
        out.append(FrameObservation(
            frame=frame,
            candidates=cands,
            negative_facts=tuple(
                str(x) for x in rec.get("negative_facts", [])
            ),
            occlusions=tuple(str(x) for x in rec.get("occlusions", [])),
            changes=tuple(
                f"{c.get('name', '?')} ({c.get('change', '?')})"
                for c in rec.get("changes", [])
            ),
        ))
    if not out:
        raise FileNotFoundError(f"no observation records under {obs_dir}")
    return out


def _score(c: Candidate, recent_labels: list[str]) -> float:
    s = c.det_score * (0.5 + c.saliency_mean)
    if c.label in recent_labels:
        s *= NOVELTY_PENALTY
    return s


def pick_content(
    obs: FrameObservation, recent_labels: list[str]
) -> Candidate | None:
    """Policy a: strongest candidate decides (novelty-damped so the same
    object does not narrate twice running when alternatives exist)."""
    if not obs.candidates:
        return None
    return max(obs.candidates, key=lambda c: _score(c, recent_labels))


def pick_beyond_low_saliency(
    obs: FrameObservation,
    recent_labels: list[str],
    exclude: tuple[str, ...] | list[str] = (),
) -> Candidate | None:
    """M2 strategy (a), D3-selected: the writer's deliberate look past the
    obvious — the best detector-confirmed candidate whose region an average
    viewer's saliency ranking ignores. Labels in ``exclude`` (recent beyond
    picks) are hard-excluded so the same overlooked fixture never narrates
    twice; None when nothing remains (caller falls back to the ordinary
    pick)."""
    pool = [
        c for c in obs.candidates
        if c.low_saliency and c.label not in exclude
    ]
    if not pool:
        return None
    return max(
        pool,
        key=lambda c: c.det_score * (NOVELTY_PENALTY if c.label in recent_labels else 1.0),
    )


def pick_relation_pair(
    obs: FrameObservation, recent_labels: list[str]
) -> tuple[Candidate, Candidate] | None:
    """Policy b RELATION tick: two distinct-label candidates, preferring a
    depth contrast (near thing against far thing)."""
    ranked = sorted(
        obs.candidates, key=lambda c: -_score(c, recent_labels)
    )
    for first in ranked:
        for second in ranked:
            if second.label == first.label:
                continue
            if second.depth_layer != first.depth_layer:
                return first, second
        for second in ranked:  # fall back: any distinct label
            if second.label != first.label:
                return first, second
    return None


def seed_case_file(hook_sentence: str) -> str:
    """Initial case file seeded from the opening hook (author decision #4):
    the investigation starts owning the anomaly the hook laid down instead of
    re-deriving it at the first refresh."""
    return (
        "FACTS: (accumulating — the narration is three sentences old)\n"
        f"ANOMALY: {hook_sentence}\n"
        "KEY CLUE: (not yet identified)\n"
        "THEORY: (none yet)\n"
        "COUNTEREVIDENCE: (none yet)\n"
        "NEXT NEED: the observation that would explain the anomaly"
    )


def recent_moves_text(moves: list[str]) -> str:
    """Compact recent-move context for the v2 chooser (information, never a
    quota): last few moves, the current run length, and how long ago the
    investigative moves last fired."""
    if not moves:
        return "(none yet)"
    tail = moves[-8:]
    run_move = moves[-1]
    run = 0
    for m in reversed(moves):
        if m != run_move:
            break
        run += 1
    def ago(name: str) -> str:
        for i, m in enumerate(reversed(moves), start=1):
            if m == name:
                return f"{i} sentences ago"
        return "never yet"
    return (", ".join(tail)
            + f" (current run: {run_move} x{run}; "
            + f"trace last used {ago('trace')}; doubt last used {ago('doubt')})")


def _parse_free(text: str) -> dict[str, str]:
    """Parse the policy-c JSON envelope; tolerate markdown fences."""
    t = text.strip()
    if t.startswith("```"):
        t = "\n".join(t.splitlines()[1:]).rstrip("` \n")
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        import re

        m = re.search(r"\{.*\}", t, re.S)
        if m is None:
            raise
        data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError(f"free-eye reply is not an object: {text[:120]}")
    missing = [k for k in ("look", "move", "sentence") if k not in data]
    if missing:
        raise ValueError(f"free-eye reply missing {missing}: {text[:120]}")
    move = str(data["move"]).strip()
    if move not in FREE_MOVES:
        raise ValueError(f"unknown move {move!r}: {text[:120]}")
    return {
        "look": str(data["look"]).strip(),
        "move": move,
        "thread": str(data.get("thread", "none")).strip(),
        "undercurrent": str(data.get("undercurrent", "none")).strip(),
        "sentence": str(data["sentence"]).strip().strip('"'),
    }


def free_crop_picks(obs: FrameObservation) -> list[Candidate]:
    """Top-2 by detection score plus the best overlooked candidate."""
    ranked = sorted(obs.candidates, key=lambda c: -c.det_score)
    picks = ranked[:2]
    overlooked = [c for c in obs.candidates if c.low_saliency and c not in picks]
    if overlooked:
        picks.append(max(overlooked, key=lambda c: c.det_score))
    return picks[:FREE_CROPS]


class ObserveRunner:
    def __init__(
        self,
        prompts: PromptRegistry,
        provider: Provider,
        allow_unverified_prompts: bool = False,
        chooser_provider: Provider | None = None,
    ) -> None:
        self.prompts = prompts
        self.provider = provider
        self.allow_unverified = allow_unverified_prompts
        #: Policy d: a faster model may choose the move (None = main provider).
        self.chooser_provider = chooser_provider

    def _render(self, name: str, **variables: object) -> str:
        return self.prompts.render(
            name, allow_unverified=self.allow_unverified, **variables
        )

    def _call(
        self,
        raw_dir: Path,
        call_name: str,
        kind: str,
        user_text: str,
        seed: int,
        images: tuple[Path, ...],
        provider: Provider | None = None,
    ) -> GenerationResult:
        temperature, top_p, max_tokens = PARAMS[kind]
        result = (provider or self.provider).generate(
            GenerationRequest(
                system="", user_text=user_text, image_paths=images,
                temperature=temperature, top_p=top_p,
                max_tokens=max_tokens, seed=seed,
            )
        )
        (raw_dir / f"{call_name}.json").write_text(
            json.dumps(
                {
                    "request": result.raw_request_redacted,
                    "response": result.raw_response_redacted,
                    "latency_ms": result.latency_ms,
                    "reported_model_id": result.reported_model_id,
                },
                ensure_ascii=False, indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        return result

    def _choose_move(
        self,
        raw_dir: Path,
        tick: int,
        menu: str,
        summary: str,
        memory: str,
        since_abstraction: int,
        seed: int,
        component: str = "choose_move",
        allowed: tuple[str, ...] = HYBRID_MOVES,
        recent_moves: str = "(none yet)",
    ) -> tuple[str, float]:
        """Policy d/e/f chooser: a fast one-word call picks which writer
        takes this moment. One retry on an unusable word, then loud failure
        (no silent fallback to a schedule)."""
        prompt = self._render(
            component,
            summary=summary, memory=memory, menu=menu,
            since_abstraction=since_abstraction,
            recent_moves=recent_moves,
        )
        total_ms = 0.0
        for attempt_i in range(2):
            extra = (
                "" if attempt_i == 0
                else "\nOne word only: " + ", or ".join(allowed) + "."
            )
            result = self._call(
                raw_dir,
                f"tick_{tick:03d}_choose" + ("" if attempt_i == 0 else "_retry"),
                "choose", prompt + extra, seed, (),
                provider=self.chooser_provider,
            )
            total_ms += result.latency_ms
            word = result.text.strip().lower().strip('."\'`* \n')
            if word in allowed:
                return word, total_ms
            log.warning(
                "chooser retry", extra={"tick": tick, "reply": result.text[:60]}
            )
        raise RuntimeError(
            f"tick {tick}: chooser returned no usable move after retry"
        )

    def run_session(
        self,
        session_dir: Path,
        record: dict[str, Any],
        observations: list[FrameObservation],
        policy: str,
        beyond_aoi: bool = False,
        attention_source: str = "cv",
        free_variant: str = "base",
        dramatized: bool = False,
        f_generation: str = "f3",
    ) -> dict[str, Any]:
        """Run one observational session; writes the player-compatible
        attempt layout under session_dir/attempt-001. With ``beyond_aoi``
        (M2 strategy (a), D3-selected), every BEYOND_EVERY-th tick's
        single-candidate pick draws from the low-saliency pool when one
        exists — same moves, different eyes. Policy "c" (free-eye narrator,
        D7) dispatches to its own loop: the model chooses look/move/thread."""
        if policy == "c":
            return self._run_free_session(
                session_dir, record, observations, attention_source,
                variant=free_variant,
            )
        if policy not in ("a", "b", "d", "e", "f", "mono", "cap"):
            raise ValueError(f"unknown eye-path policy: {policy!r}")
        attempt = session_dir / "attempt-001"
        raw_dir = attempt / "raw_provider_responses"
        raw_dir.mkdir(parents=True)
        ticks_file = attempt / "ticks.jsonl"

        sentences: list[str] = []
        fragments: list[dict[str, Any]] = []
        recent_labels: list[str] = []
        summary = ""
        last_summary_at = 0
        last_abstraction_at = 0
        seed = int(record["seed"])
        # Policy d: the live open question rides the summary channel.
        # Policy e: the summary becomes the three-layer case file.
        summary_component = {
            "d": "rolling_summary_hybrid",
            "e": "case_file",
            # f2 = P2 KEY CLUE layer; f1 = archived §Q config.
            "f": "case_file_f" if f_generation == "f1" else "case_file_f2",
        }.get(policy, "rolling_summary")
        summary_kind = "case" if policy in ("e", "f") else "summary"
        negatives_buffer: list[str] = []
        beyond_recent: list[str] = []  # labels of recent beyond-AOI picks
        moves_history: list[str] = []  # v2 chooser context (drift fix)
        n_ticks = len(observations)

        for tick, obs in enumerate(observations, start=1):
            if policy not in ("mono", "cap") and (
                len(sentences) - last_summary_at >= SUMMARY_EVERY
            ):
                sresult = self._call(
                    raw_dir, f"tick_{tick:03d}_summary", summary_kind,
                    self._render(
                        summary_component,
                        previous_summary=summary or DEFAULT_SUMMARY,
                        new_sentences="\n".join(
                            f"- {s}" for s in sentences[last_summary_at:]
                        ),
                        negatives_recent="\n".join(
                            f"- {x}" for x in negatives_buffer
                        ) or "(none noted)",
                    ),
                    seed, (),
                )
                summary = sresult.text.strip()
                last_summary_at = len(sentences)
                negatives_buffer = []
            negatives_buffer.extend(obs.negative_facts)
            negatives_buffer.extend(obs.occlusions)

            def pick_single(
                o: FrameObservation, recent: list[str], tick: int = tick
            ) -> Candidate | None:
                if beyond_aoi and tick % BEYOND_EVERY == 0:
                    overlooked = pick_beyond_low_saliency(
                        o, recent, exclude=beyond_recent
                    )
                    if overlooked is not None:
                        beyond_recent.append(overlooked.label)
                        del beyond_recent[:-BEYOND_NOVELTY]
                        return overlooked
                return pick_content(o, recent)

            move: str
            images: tuple[Path, ...]
            variables: dict[str, object]
            chooser_ms: float | None = None
            if policy in ("mono", "cap"):
                # Study-1 baselines: ONE monolithic call per tick — no
                # attention, no chooser, no case file, no guards. B (mono)
                # is voice-matched; C (cap) is the captioner floor.
                move = policy
                images = (obs.frame,)
                variables = {}
                labels = list[str]()
            elif policy == "a":
                move = "content"
                chosen = pick_single(obs, recent_labels)
                if chosen is None:
                    move = "abstraction"  # nothing detected: step back
                    images, variables, labels = (obs.frame,), {}, []
                else:
                    images = (obs.frame, chosen.crop)
                    variables = {
                        "label": chosen.label,
                        "depth_layer": chosen.depth_layer,
                        "facts": ", at the edge of view" if chosen.periphery else "",
                    }
                    labels = [chosen.label]
            else:
                if policy in ("d", "e", "f"):
                    menu = "\n".join(
                        f"[{c.region_id}] {c.label} — {c.depth_layer}"
                        + (", overlooked" if c.low_saliency else "")
                        for c in obs.candidates
                    ) or "(nothing isolated this moment)"
                    negs = list(obs.negative_facts) + list(obs.occlusions)
                    if policy in ("e", "f") and negs:
                        menu += "\nAbsent or blocked: " + "; ".join(negs)
                    if policy == "f" and obs.changes:
                        menu += ("\nChanged since last look: "
                                 + "; ".join(obs.changes))
                    opening_active = (
                        policy == "f" and f_generation != "f1"
                        and n_ticks >= OPENING_MIN_TICKS
                    )
                    if opening_active and tick <= len(OPENING_MOVES):
                        # Detective Eyes opening affordance (author-signed):
                        # scene -> habit -> hook; chooser rules tick 4+.
                        move = OPENING_MOVES[tick - 1]
                        if move == "open_hook":
                            hook = pick_beyond_low_saliency(
                                obs, recent_labels, exclude=beyond_recent
                            ) or pick_content(obs, recent_labels)
                            if hook is None:
                                raise RuntimeError(
                                    "opening hook: no candidates in frame"
                                )
                            beyond_recent.append(hook.label)
                            del beyond_recent[:-BEYOND_NOVELTY]
                            images = (obs.frame, hook.crop)
                            variables = {
                                "label": hook.label,
                                "depth_layer": hook.depth_layer,
                                "facts": (
                                    ", at the edge of view"
                                    if hook.periphery else ""
                                ),
                            }
                            labels = [hook.label]
                        else:
                            images = (obs.frame,)
                            variables = {"menu": menu}
                            labels = []
                    elif policy in ("e", "f") and tick > n_ticks - REASSEMBLE_TAIL:
                        # Ending affordance (author-approved): the final
                        # ticks break the obvious line, then redraw it.
                        move = "reassemble"
                    else:
                        move, chooser_ms = self._choose_move(
                            raw_dir, tick, menu,
                            summary or DEFAULT_SUMMARY,
                            " ".join(sentences[-MEMORY_WINDOW:])
                            or DEFAULT_MEMORY,
                            len(sentences) - last_abstraction_at,
                            seed,
                            component={
                                "e": "choose_move_e",
                                "f": ("choose_move_f"
                                      if f_generation == "f1"
                                      else "choose_move_f2"),
                            }.get(policy, "choose_move"),
                            allowed=(
                                E_MOVES if policy in ("e", "f")
                                else HYBRID_MOVES
                            ),
                            recent_moves=recent_moves_text(moves_history),
                        )
                else:
                    move = EYE_PATH_CYCLE[(tick - 1) % len(EYE_PATH_CYCLE)]
                if move.startswith("open_"):
                    pass  # opening slots built their own images/variables
                elif move == "relation":
                    pair = pick_relation_pair(obs, recent_labels)
                    if pair is None:
                        move = "abstraction"
                        images, variables, labels = (obs.frame,), {}, []
                    else:
                        a, b = pair
                        images = (obs.frame, a.crop, b.crop)
                        variables = {
                            "label": a.label, "depth_layer": a.depth_layer,
                            "label2": b.label, "depth_layer2": b.depth_layer,
                            "facts": "",
                        }
                        labels = [a.label, b.label]
                elif move in ("detail", "trace"):
                    chosen = pick_single(obs, recent_labels)
                    if chosen is None:
                        move = "abstraction"
                        images, variables, labels = (obs.frame,), {}, []
                    else:
                        facts = ", at the edge of view" if chosen.periphery else ""
                        for change in obs.changes:
                            if change.startswith(chosen.label):
                                state = change[len(chosen.label):].strip(" ()")
                                facts += f", {state} since the last look"
                                break
                        images = (obs.frame, chosen.crop)
                        variables = {
                            "label": chosen.label,
                            "depth_layer": chosen.depth_layer,
                            "facts": facts,
                        }
                        labels = [chosen.label]
                elif move == "doubt":
                    negs = list(obs.negative_facts) + list(obs.occlusions)
                    images = (obs.frame,)
                    variables = {
                        "negatives": "; ".join(negs)
                        or "(nothing noted this moment)",
                    }
                    labels = []
                elif move == "reassemble":
                    images = (obs.frame,)
                    variables = {
                        "stage": (
                            "break"
                            if tick == n_ticks - REASSEMBLE_TAIL + 1
                            else "redraw"
                        ),
                    }
                    labels = []
                else:  # abstraction tick: full frame only, no new objects
                    images, variables, labels = (obs.frame,), {}, []

            component_name = f"interpret_{move}"
            if policy == "f":
                if f_generation == "f3":
                    # Storyteller-detective voice (author standing preference:
                    # objects real, the human layer is the narrator's).
                    component_name = f"interpret_{move}_f3"
                elif move in F_WRITER_OVERRIDES:
                    component_name = F_WRITER_OVERRIDES[move]
                    if f_generation == "f1" and move == "reassemble":
                        component_name = "interpret_reassemble_f"
            memory_n = 6 if policy == "mono" else MEMORY_WINDOW
            prompt = self._render(
                component_name,
                summary=summary or DEFAULT_SUMMARY,
                memory=" ".join(sentences[-memory_n:]) or DEFAULT_MEMORY,
                **variables,
            )
            result = self._call(
                raw_dir, f"tick_{tick:03d}_sentence", "sentence",
                prompt, seed, images,
            )
            sentence = result.text.strip().strip('"')
            if not sentence:
                raise RuntimeError(f"tick {tick}: empty sentence from provider")
            # Duplicate-sentence guard (author-directed): a sentence exactly
            # matching one of the last MEMORY_WINDOW sentences is regenerated
            # once with an explicit nudge; a second duplicate is accepted but
            # flagged loudly in the trace.
            dedup_retry = False
            duplicate_after_retry = False
            recent_norm = {s.casefold() for s in sentences[-MEMORY_WINDOW:]}
            if policy not in ("mono", "cap") and sentence.casefold() in recent_norm:
                dedup_retry = True
                retry = self._call(
                    raw_dir, f"tick_{tick:03d}_sentence_dedup", "sentence",
                    prompt + "\nYou already wrote exactly that sentence. "
                    "Observe again and write a DIFFERENT one — new opening, "
                    "new emphasis, or a different specific.",
                    seed, images,
                )
                candidate_text = retry.text.strip().strip('"')
                if candidate_text:
                    sentence = candidate_text
                    result = retry
                if sentence.casefold() in recent_norm:
                    duplicate_after_retry = True
                    log.warning(
                        "duplicate sentence survived dedup retry",
                        extra={"tick": tick},
                    )
            # Opener-repeat guard (author-directed, session-wide): the same
            # first word twice running reads like captioning; regenerate once.
            opener_retry = False
            prev_first = (
                sentences[-1].split()[0].casefold() if sentences else ""
            )
            if (policy not in ("mono", "cap") and prev_first
                    and sentence.split()[0].casefold() == prev_first):
                opener_retry = True
                retry = self._call(
                    raw_dir, f"tick_{tick:03d}_sentence_opener", "sentence",
                    prompt + "\nYour last sentence also began with "
                    f"\"{sentences[-1].split()[0]}\" — begin this one with a "
                    "different word.",
                    seed, images,
                )
                candidate_text = retry.text.strip().strip('"')
                if candidate_text:
                    sentence = candidate_text
                    result = retry
            sentences.append(sentence)
            moves_history.append(move)
            if move == "open_hook":
                summary = seed_case_file(sentence)
            if move == "abstraction":
                last_abstraction_at = len(sentences)
            recent_labels = (recent_labels + labels)[-NOVELTY_WINDOW:]
            fragments.append(
                {"id": tick, "tick": tick, "mode": move, "text": sentence}
            )
            with ticks_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "tick": tick, "type": "sentence", "mode": move,
                    "phase": None, "sentence": sentence,
                    "labels": labels, "latency_ms": result.latency_ms,
                    "chooser_ms": chooser_ms,
                    "dedup_retry": dedup_retry,
                    "duplicate_after_retry": duplicate_after_retry,
                    "opener_retry": opener_retry,
                }, ensure_ascii=False) + "\n")

        extra_final: dict[str, Any] = {}
        if policy == "f" and f_generation != "f1" and sentences:
            wcomp = "case_writeup_dramatized" if dramatized else "case_writeup"
            wresult = self._call(
                raw_dir, "case_writeup", "writeup",
                self._render(
                    wcomp,
                    transcript="\n".join(
                        f"{i}. {s}" for i, s in enumerate(sentences, 1)
                    ),
                    case_file=summary or DEFAULT_SUMMARY,
                ),
                seed, (),
            )
            writeup = wresult.text.strip()
            tresult = self._call(
                raw_dir, "case_title", "title",
                self._render("case_title", notes=writeup),
                seed, (),
            )
            extra_final = {
                "final_text": writeup,
                "transcript": "\n\n".join(sentences),
                "title": tresult.text.strip().strip('"').splitlines()[0][:60],
            }

        config = {
            "policy": policy,
            "chooser": (
                None if policy not in ("d", "e", "f")
                else ("separate-provider" if self.chooser_provider else "main-provider")
            ),
            "moves": list(
                E_MOVES if policy in ("e", "f")
                else (HYBRID_MOVES if policy == "d" else [])
            ),
            "case_file": policy in ("e", "f"),
            "chooser_component": {
                "d": "choose_move", "e": "choose_move_e",
                "f": "choose_move_f2",
            }.get(policy),
            "opening": (
                list(OPENING_MOVES)
                if policy == "f" and f_generation != "f1"
                and n_ticks >= OPENING_MIN_TICKS else None
            ),
            "writeup": (
                ("dramatized" if dramatized else "grounded")
                if policy == "f" and f_generation != "f1" else None
            ),
            "f_generation": f_generation if policy == "f" else None,
            "reassemble_tail": (
                REASSEMBLE_TAIL if policy in ("e", "f") else None
            ),
            "attention": attention_source,
            "modules": {
                "detection": True, "saliency": True, "depth": True,
                "ocr": "via-interpreter-crop", "beyond_aoi": beyond_aoi,
                "persistence": False,
            },
            "beyond_aoi_strategy": ("a-low-saliency" if beyond_aoi else None),
            "beyond_every": BEYOND_EVERY if beyond_aoi else None,
            "beyond_novelty": BEYOND_NOVELTY if beyond_aoi else None,
            "params": {k: list(v) for k, v in PARAMS.items()},
            "summary_every": SUMMARY_EVERY,
            "memory_window": MEMORY_WINDOW,
            "novelty": {"window": NOVELTY_WINDOW, "penalty": NOVELTY_PENALTY},
        }
        return self._write_session_outputs(
            attempt, record, sentences, fragments,
            voice=f"eye-path policy {policy}", config=config,
            extra_final=extra_final,
        )

    def _write_session_outputs(
        self,
        attempt: Path,
        record: dict[str, Any],
        sentences: list[str],
        fragments: list[dict[str, Any]],
        voice: str,
        config: dict[str, Any],
        extra_final: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        final = {
            "session_id": record["session_id"],
            "motif": "(observational pipeline — no preset motif)",
            "voice": voice,
            "sentences": sentences,
            "fragments": fragments,
            "kept_ids": [f["id"] for f in fragments],
            "cut_ids": [],
            "scenes": [],
            "final_text": "\n\n".join(sentences),
            "n_sentences": len(sentences),
            **(extra_final or {}),
        }
        (attempt / "final.json").write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (attempt / "manifest_record.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (attempt / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        (attempt / "status.json").write_text(
            json.dumps({"status": "succeeded",
                        "finished_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n",
            encoding="utf-8",
        )
        return final

    def _run_free_session(
        self,
        session_dir: Path,
        record: dict[str, Any],
        observations: list[FrameObservation],
        attention_source: str,
        variant: str = "base",
    ) -> dict[str, Any]:
        """Policy c (free-eye narrator, design doc §7, author-signed D7):
        no move schedule — each tick the model receives the frame, crops of
        the top candidates plus the overlooked pick, a candidate menu, the
        thread ledger, and its own recent narration, then chooses look/move/
        thread and writes the sentence (strict JSON, one retry, loud fail).
        The engine only keeps books: threads capped at MAX_THREADS, eye-path
        choices logged per tick as analyzable traces. ``variant`` selects the
        elevation-strategy prompt (FREE_COMPONENTS); the S2 variants carry an
        emergent UNDERCURRENT the narrator sets/revises itself."""
        if variant not in FREE_COMPONENTS:
            raise ValueError(f"unknown free-eye variant: {variant!r}")
        component = FREE_COMPONENTS[variant]
        attempt = session_dir / "attempt-001"
        raw_dir = attempt / "raw_provider_responses"
        raw_dir.mkdir(parents=True)
        ticks_file = attempt / "ticks.jsonl"

        sentences: list[str] = []
        fragments: list[dict[str, Any]] = []
        threads: list[dict[str, Any]] = []
        thread_counter = 0
        last_pick: Candidate | None = None
        undercurrent = ""
        summary = ""
        last_summary_at = 0
        seed = int(record["seed"])

        for tick, obs in enumerate(observations, start=1):
            if len(sentences) - last_summary_at >= SUMMARY_EVERY:
                sresult = self._call(
                    raw_dir, f"tick_{tick:03d}_summary", "summary",
                    self._render(
                        "rolling_summary",
                        previous_summary=summary or DEFAULT_SUMMARY,
                        new_sentences="\n".join(
                            f"- {s}" for s in sentences[last_summary_at:]
                        ),
                    ),
                    seed, (),
                )
                summary = sresult.text.strip()
                last_summary_at = len(sentences)

            for t in threads:
                t["age"] += 1
            picks = free_crop_picks(obs)
            crop_index = {c.region_id: k + 1 for k, c in enumerate(picks)}
            menu = "\n".join(
                f"[{c.region_id}] {c.label} — {c.depth_layer}"
                + (", overlooked" if c.low_saliency else "")
                + (f" (crop {crop_index[c.region_id]})"
                   if c.region_id in crop_index else "")
                for c in obs.candidates
            ) or "(nothing isolated this moment)"
            threads_block = "\n".join(
                f"[{t['n']}] (raised {t['age']} ticks ago) {t['text']}"
                for t in threads
            ) or "(none yet)"

            prompt = self._render(
                component,
                summary=summary or DEFAULT_SUMMARY,
                memory=" ".join(sentences[-MEMORY_WINDOW:]) or DEFAULT_MEMORY,
                threads=threads_block,
                menu=menu,
                undercurrent=undercurrent or "(not yet earned)",
            )
            images = (obs.frame, *(c.crop for c in picks))
            parsed: dict[str, str] | None = None
            for attempt_i in range(2):
                extra = (
                    "" if attempt_i == 0
                    else "\nYour reply must be exactly one valid JSON object."
                )
                call_name = (
                    f"tick_{tick:03d}_sentence"
                    + ("" if attempt_i == 0 else "_retry")
                )
                result = self._call(
                    raw_dir, call_name, "free", prompt + extra, seed, images,
                )
                try:
                    parsed = _parse_free(result.text)
                    break
                except (json.JSONDecodeError, ValueError) as exc:
                    log.warning(
                        "free-eye parse retry",
                        extra={"tick": tick, "error": str(exc)},
                    )
            if parsed is None:
                raise RuntimeError(
                    f"tick {tick}: free-eye reply unparseable after retry"
                )
            if not parsed["sentence"]:
                raise RuntimeError(f"tick {tick}: empty sentence from provider")

            # Bookkeeping, never steering: resolve the look and thread op.
            look = parsed["look"]
            by_region = {c.region_id: c for c in obs.candidates}
            if look.isdigit() and int(look) in by_region:
                last_pick = by_region[int(look)]
                look_label = last_pick.label
            elif look == "same" and last_pick is not None:
                look_label = last_pick.label
            else:
                look_label = "none"
            thread_op = parsed["thread"]
            if thread_op.startswith("open:"):
                if sum(t["status"] == "open" for t in threads) < MAX_THREADS:
                    thread_counter += 1
                    threads.append({
                        "n": thread_counter,
                        "text": thread_op.partition(":")[2].strip(),
                        "age": 0,
                        "status": "open",
                    })
            elif thread_op.startswith(("advance:", "close:")):
                kind, _, num = thread_op.partition(":")
                num = num.strip()
                for t in threads:
                    if str(t["n"]) == num:
                        if kind == "close":
                            t["status"] = "closed"
                        else:
                            t["age"] = 0
            threads = [t for t in threads if t["status"] == "open"]
            undercurrent_op = parsed["undercurrent"]
            if undercurrent_op.startswith(("set:", "revise:")):
                undercurrent = undercurrent_op.partition(":")[2].strip()

            sentences.append(parsed["sentence"])
            fragments.append({
                "id": tick, "tick": tick,
                "mode": parsed["move"], "text": parsed["sentence"],
            })
            with ticks_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "tick": tick, "type": "sentence",
                    "mode": parsed["move"], "phase": None,
                    "look": look_label, "thread_op": thread_op,
                    "threads_open": len(threads),
                    "undercurrent_op": undercurrent_op,
                    "undercurrent": undercurrent,
                    "sentence": parsed["sentence"],
                    "latency_ms": result.latency_ms,
                }, ensure_ascii=False) + "\n")

        config = {
            "policy": "c",
            "free_variant": variant,
            "attention": attention_source,
            "modules": {
                "detection": True, "saliency": True, "depth": True,
                "ocr": "via-interpreter-crop", "beyond_aoi": "n/a-menu",
                "persistence": False,
            },
            "moves": list(FREE_MOVES),
            "max_threads": MAX_THREADS,
            "crops": "top-2 by score + overlooked pick",
            "params": {k: list(v) for k, v in PARAMS.items()},
            "summary_every": SUMMARY_EVERY,
            "memory_window": MEMORY_WINDOW,
        }
        return self._write_session_outputs(
            attempt, record, sentences, fragments,
            voice=f"free-eye narrator (policy c, {variant})", config=config,
            extra_final={
                "threads_final": threads,
                "undercurrent_final": undercurrent,
            },
        )
