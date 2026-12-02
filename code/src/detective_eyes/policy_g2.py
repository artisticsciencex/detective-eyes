"""Isolated Policy-G2 lane: narrative-turn revision of canonical
Policy F (docs/design/policy_g2_v1.md).

G2 optimizes semantic scene dependence, narrative coherence, and
entertainment — NOT literal grounding. Fiction confidently transforms
scene material; the guarded failure mode is SCENE REPLACEMENT, and
that judgment belongs to humans, never to machine guards.

CALL GRAPH — equal baseline call count and the same recurring
chooser/writer/refresh architecture as canonical Policy F, with
DIFFERENT terminal behavior (the graphs are NOT structurally
identical):
  ticks 1-3   three opening calls (OPEN SCENE / OPEN PRESSURE /
              OPEN HOOK; the hook consumes the Beyond-AOI pick exactly
              as F's open_hook does);
  ticks 4-20  ONE chooser + ONE selected writer per update — ALL 17
              continuation ticks are chooser-selected (F chooses only
              15: its final two ticks are scheduled reassemble slots);
  refresh     ONE g2_state call on the UNCHANGED five-accepted-
              sentence schedule (the refresh IS the lightweight
              narrative orchestrator);
  terminal    NO reassemble slots and NO post-session reader-facing
              write-up/title calls (canonical F adds both);
  guards      canonical dedup guard copied; single-retry ceiling;
              GuardedProvider/ledger infrastructure from the existing
              comparison lanes.
BASELINE ACCOUNTING per 20-update cell (G2_BASELINE_CALLS below):
writer-model 23 (3 opening + 17 writers + 3 refreshes) + chooser-model
17 = 40; canonical F also totals 40 baseline (writer-model 25: 3
opening + 17 writers incl. 2 reassemble + 3 refreshes + write-up +
title; chooser-model 15) — equal totals via different composition,
i.e. approximate cost parity, not an identical graph. STRICT retry
maximum per cell (every eligible retry consumed): each of the 20
update slots may add 1 dedup + 1 display retry (+40), each of the 17
chooser calls 1 retry (+17), each of the 3 refreshes 1 repair (+3) =
100 calls (G2_STRICT_MAX_CALLS).
No parallel candidates, editor, critic, truth checker, image
verifier, extra orchestrator call, second-pass rewrite, multi-agent
generation, or extra observation calls. NO reassemble/ending
affordance: the final stored update is an ordinary continuing update
(a real user may stop at any time).

MECHANICAL GUARDS ONLY (validation boundary): nonempty output; the
EXISTING mobile display budget (<= MAX_CHARS characters); terminal
punctuation (syntactic/display completeness); exact-duplicate retry;
the six required narrative-state fields; single retry per violation
class, recomputed truthfully after the retry (an update still over
the display budget fails the attempt loudly). Nothing here judges
truth, hedging, occupations, fiction quantity, or entertainment.

DOCUMENTED DIVERGENCES from canonical F: (1) opening slots refunction
to scene/pressure/hook with no forced occupation or persistent
protagonist; (2) the case file becomes the six-field NARRATIVE STATE,
seeded mechanically from the three opening updates (no extra call);
(3) writer components are storytelling-refunctioned (line-level diff
in artifacts/policy_g2/prompt_diff_vs_f.md); (4) no reassemble tail;
(5) writers additionally receive the full scene-material menu of the
moment; (6) verified model pair (writer gemini-3.6-flash, chooser
gemini-3.5-flash-lite, minimal reasoning); first N_MOMENTS moments;
isolated output layout; no reader-facing write-up call.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .observe.pipeline import (
    BEYOND_EVERY,
    BEYOND_NOVELTY,
    DEFAULT_MEMORY,
    MEMORY_WINDOW,
    NOVELTY_WINDOW,
    SUMMARY_EVERY,
    Candidate,
    FrameObservation,
    ObserveRunner,
    pick_beyond_low_saliency,
    pick_content,
    pick_relation_pair,
    recent_moves_text,
)
from .opening_compare import (  # isolated-lane reuse (no paid imports)
    N_MOMENTS,
    TICK_SECONDS,
    observation_inputs_sha256,
)
from .providers.fake import FakeProvider

#: The existing mobile-readable display budget (canonical F requests
#: 60-140 characters; the ceiling is the mechanical guard).
MAX_CHARS = 140
OPENING_MOVES = ("open_scene", "open_pressure", "open_hook")
G2_MOVES = ("detail", "relation", "trace", "doubt", "abstraction")
STATE_FIELDS = ("STORY SO FAR:", "ACTIVE QUESTION:",
                "RECENT WORLD MATERIAL:", "NARRATIVE TURN:",
                "THREAD TO CARRY:", "REST FOR NOW:")
DEFAULT_STATE = "(the story is just beginning)"
#: Baseline call accounting for ONE 20-update G2 cell (see docstring).
G2_BASELINE_CALLS = {"writer_model": 23, "chooser_model": 17,
                     "total": 40}
#: Strict maximum if EVERY eligible retry is consumed (implemented
#: contracts: 1 dedup + 1 display retry per update slot; 1 retry per
#: chooser call; 1 repair per state refresh).
G2_STRICT_MAX_CALLS = 40 + 20 * 2 + 17 + 3
#: Immutable genuine paid F controls (reused, hash-verified, never
#: regenerated) — shared by the runner and the v4 player builder.
REUSED_F = {
    "personal_4216": {
        "path": "runs/opening_compare/oc-g36-fabc-v1/"
                "OC_F_personal_4216_1001",
        "final_json_sha256":
            "0eed118c443519b94407184755824c10958e1ff8e6913102ba68c72"
            "349ccab2d",
    },
    "aria_g2_walk": {
        "path": "runs/policy_g/pg-fg-v1/PG_F_aria_g2_walk_1001",
        "final_json_sha256":
            "3080c2c2536b21e9f11f7421de7338a2a333db6d3709ed88132bfae"
            "a31482845",
    },
}


def display_violations(update: str) -> list[str]:
    """MECHANICAL delivery checks only: nonempty, display budget,
    syntactic completeness. Nothing semantic."""
    problems = []
    stripped = update.strip()
    if not stripped:
        problems.append("the update is empty")
        return problems
    if len(stripped) > MAX_CHARS:
        problems.append(f"it runs {len(stripped)} characters; the "
                        f"display budget is {MAX_CHARS}")
    if stripped[-1] not in '.!?…"\'':
        problems.append("it must end as a syntactically complete "
                        "update")
    return problems


def validate_state(text: str) -> list[str]:
    """The six narrative-state fields are a response-schema guard."""
    missing = [f for f in STATE_FIELDS if f not in text]
    return ([f"the state is missing required fields: "
             f"{', '.join(missing)}"] if missing else [])


def seed_state(openings: list[str]) -> str:
    """Mechanical narrative-state seed from the three opening updates
    (divergence #2 — no extra call)."""
    return "\n".join([
        f"STORY SO FAR: {' '.join(openings)}",
        f"ACTIVE QUESTION: the pressure the opening raised — "
        f"{openings[-1]}",
        "RECENT WORLD MATERIAL: the opening moments' scene, freshly "
        "established",
        "NARRATIVE TURN: (the story has just opened)",
        "THREAD TO CARRY: the hook's question and the opening's tone",
        "REST FOR NOW: (nothing yet)",
    ])


def verify_reused_f_cell(attempt: Path, expected_sha256: str) -> None:
    """A reused paid F control must hash to the recorded value and be
    a succeeded attempt; it is never regenerated."""
    actual = hashlib.sha256(
        (attempt / "final.json").read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"reused F cell hash mismatch: {attempt} final.json is "
            f"{actual[:12]}…, expected {expected_sha256[:12]}…")
    status = json.loads((attempt / "status.json").read_text())
    if status.get("status") != "succeeded":
        raise ValueError(
            f"reused F cell is not a succeeded attempt: {attempt}")


class PolicyG2FakeProvider(FakeProvider):
    """Deterministic offline dialects for the G2 lane."""

    name = "fake"
    _MOVES = ("detail", "relation", "trace", "detail", "doubt",
              "abstraction", "relation", "trace")
    _STEMS = (
        "The {a} by the {b} has kept someone's secret since the last "
        "train passed through here",
        "Whoever left the {a} beside the {b} wanted it found, and "
        "wanted it found late",
        "One {a} leans toward the {b} as if the whole street had "
        "agreed to look away",
        "Something about the {a} answers the {b}, an exchange the "
        "morning never noticed",
        "That {a} was moved after dark; the {b} still points to where "
        "it stood before",
        "Nothing here hurries, yet the {a} and the {b} both lean "
        "toward the same exit",
        "A promise hangs between the {a} and the {b}, older than "
        "tonight and unkept",
        "Under this light the {a} turns witness, and the {b} becomes "
        "its quiet accomplice",
    )

    def __init__(self) -> None:
        super().__init__()
        self._chooser_i = 0
        self._line_i = 0

    def _respond(self, user_text: str, picks: list[str]) -> str:
        if "Reply with exactly one word" in user_text:
            word = self._MOVES[self._chooser_i % len(self._MOVES)]
            self._chooser_i += 1
            return word
        if "Rewrite the whole state" in user_text:
            return ("STORY SO FAR: a quiet exchange is unfolding "
                    f"around the {picks[0]}, and the street knows.\n"
                    "ACTIVE QUESTION: who is meant to collect what "
                    "was left, and why tonight?\n"
                    f"RECENT WORLD MATERIAL: the {picks[1]}; the "
                    f"{picks[2]}; the platform's timed lights.\n"
                    "NARRATIVE TURN: the new platform material moves "
                    "the exchange from the street to the rail line.\n"
                    "THREAD TO CARRY: the unclaimed item and the "
                    "patient tone.\n"
                    f"REST FOR NOW: the {picks[0]} — let it breathe "
                    "until it has new work.")
        if "Your job is OPEN SCENE" in user_text:
            return (f"Evening settles over the {picks[0]} and the "
                    f"{picks[1]}, and the place feels like the first "
                    "page of something.")
        if "Your job is OPEN PRESSURE" in user_text:
            return (f"Someone passed through recently; the {picks[0]} "
                    "still holds the shape of their hurry.")
        if "Your job is OPEN HOOK" in user_text:
            return (f"Why does the {picks[0]} sit exactly where a "
                    "careful person would never leave it?")
        if "Reply with the update only" in user_text:
            stem = self._STEMS[self._line_i % len(self._STEMS)]
            self._line_i += 1
            fp = int(hashlib.sha256(
                user_text.encode()).hexdigest()[:4], 16)
            a, b = picks[fp % len(picks)], picks[(fp + 1) % len(picks)]
            return stem.format(a=a, b=b) + "."
        return super()._respond(user_text, picks)


class PolicyG2Runner(ObserveRunner):
    """G2 runner. ``g2_prompts`` (policy-g2-v1 registry) must be set
    after construction; every component renders from it — including
    the inherited chooser path — so no canonical text silently enters
    a G2 session."""

    g2_prompts: Any = None

    def _render(self, name: str, **variables: object) -> str:
        if self.g2_prompts is None:
            raise RuntimeError("g2_prompts registry not set")
        return str(self.g2_prompts.render(
            name, allow_unverified=self.allow_unverified, **variables))

    @staticmethod
    def _menu(obs: FrameObservation) -> str:
        menu = "\n".join(
            f"[{c.region_id}] {c.label} — {c.depth_layer}"
            + (", overlooked" if c.low_saliency else "")
            for c in obs.candidates
        ) or "(nothing isolated this moment)"
        negs = list(obs.negative_facts) + list(obs.occlusions)
        if negs:
            menu += "\nAbsent or blocked: " + "; ".join(negs)
        if obs.changes:
            menu += ("\nChanged since last look: "
                     + "; ".join(obs.changes))
        return menu

    def _guarded_update(
        self, raw_dir: Path, name: str, prompt: str, seed: int,
        images: tuple[Path, ...], recent: list[str],
    ) -> tuple[str, dict[str, Any], Any]:
        """One writer call under the MECHANICAL guards: canonical
        dedup retry (copied), then display-budget/completeness with
        the single-retry ceiling, truthfully recomputed — a still-
        over-budget update FAILS the attempt loudly."""
        result = self._call(raw_dir, name, "sentence", prompt, seed,
                            images)
        update = result.text.strip().strip('"')
        if not update:
            raise RuntimeError(f"{name}: empty update from provider")
        flags: dict[str, Any] = {
            "dedup_retry": False, "duplicate_after_retry": False,
            "display_retry": False,
        }
        recent_norm = {s.casefold() for s in recent[-MEMORY_WINDOW:]}
        if update.casefold() in recent_norm:
            flags["dedup_retry"] = True
            retry = self._call(
                raw_dir, f"{name}_dedup", "sentence",
                prompt + "\nYou already wrote exactly that update. "
                "Write a DIFFERENT one — new opening, new emphasis, "
                "or a different specific.", seed, images)
            candidate = retry.text.strip().strip('"')
            if candidate:
                update = candidate
                result = retry
            if update.casefold() in recent_norm:
                flags["duplicate_after_retry"] = True
        problems = display_violations(update)
        if problems:
            flags["display_retry"] = True
            retry = self._call(
                raw_dir, f"{name}_display", "sentence",
                prompt + "\nRevise your update: "
                + "; ".join(problems) + ".", seed, images)
            candidate = retry.text.strip().strip('"')
            if candidate:
                update = candidate
                result = retry
            remaining = display_violations(update)
            if remaining:
                raise RuntimeError(
                    f"{name}: update still violates the display "
                    "contract after the single retry "
                    f"({'; '.join(remaining)}); failing loudly")
        flags["char_count"] = len(update)
        return update, flags, result

    def run_g2_session(
        self,
        session_dir: Path,
        record: dict[str, Any],
        observations: list[FrameObservation],
    ) -> dict[str, Any]:
        observations = observations[:N_MOMENTS]
        if len(observations) < N_MOMENTS:
            raise ValueError(
                f"need {N_MOMENTS} observation moments, got "
                f"{len(observations)}")
        attempt = session_dir / "attempt-001"
        raw_dir = attempt / "raw_provider_responses"
        raw_dir.mkdir(parents=True)
        ticks_file = attempt / "ticks.jsonl"
        seed = int(record["seed"])
        started = time.monotonic()

        sentences: list[str] = []
        schedule: list[dict[str, Any]] = []
        state_evolution: list[dict[str, Any]] = []
        recent_labels: list[str] = []
        beyond_recent: list[str] = []
        moves_history: list[str] = []
        negatives_buffer: list[str] = []
        state = ""
        last_refresh_at = 0
        last_abstraction_at = 0
        n_ticks = len(observations)

        def emit(tick: int, mode: str, update: str,
                 labels: list[str], flags: dict[str, Any],
                 result: Any, chooser_ms: float | None) -> None:
            sentences.append(update)
            schedule.append({
                "tick": tick, "mode": mode,
                "display_from_s": (tick - 1) * TICK_SECONDS,
                "text": update,
            })
            with ticks_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "tick": tick, "type": "sentence", "mode": mode,
                    "phase": ("opening" if mode in OPENING_MOVES
                              else None),
                    "sentence": update, "labels": labels,
                    "latency_ms": result.latency_ms,
                    "chooser_ms": chooser_ms, **flags,
                }, ensure_ascii=False) + "\n")

        # ── ticks 1-3: F's three-slot opening, refunctioned ─────────
        for tick, mode in enumerate(OPENING_MOVES, start=1):
            obs = observations[tick - 1]
            negatives_buffer.extend(obs.negative_facts)
            negatives_buffer.extend(obs.occlusions)
            if mode == "open_hook":
                hook = pick_beyond_low_saliency(
                    obs, recent_labels, exclude=beyond_recent
                ) or pick_content(obs, recent_labels)
                if hook is None:
                    raise RuntimeError(
                        "open_hook: no candidates in frame")
                beyond_recent.append(hook.label)
                del beyond_recent[:-BEYOND_NOVELTY]
                images: tuple[Path, ...] = (obs.frame, hook.crop)
                prompt = self._render(
                    "g2_open_hook",
                    memory=" ".join(sentences) or DEFAULT_MEMORY,
                    label=hook.label, depth_layer=hook.depth_layer,
                    facts=(", at the edge of view"
                           if hook.periphery else ""))
                labels = [hook.label]
            else:
                images = (obs.frame,)
                prompt = self._render(
                    f"g2_{mode}",
                    memory=" ".join(sentences) or DEFAULT_MEMORY,
                    menu=self._menu(obs))
                labels = []
            update, flags, result = self._guarded_update(
                raw_dir, f"tick_{tick:03d}_{mode}", prompt, seed,
                images, sentences)
            emit(tick, mode, update, labels, flags, result, None)

        state = seed_state(sentences)
        state_evolution.append(
            {"after_tick": 3, "kind": "seed", "text": state})
        last_refresh_at = len(sentences)

        # ── ticks 4-20: chooser + one writer; refresh every 5 ───────
        for tick in range(len(OPENING_MOVES) + 1, n_ticks + 1):
            obs = observations[tick - 1]
            if len(sentences) - last_refresh_at >= SUMMARY_EVERY:
                sresult = self._call(
                    raw_dir, f"tick_{tick:03d}_state", "case",
                    self._render(
                        "g2_state",
                        previous_state=state or DEFAULT_STATE,
                        new_updates="\n".join(
                            f"- {s}" for s in
                            sentences[last_refresh_at:]),
                        recent_material="\n".join(
                            f"- {x}" for x in negatives_buffer)
                        or "(the scene has been steady)",
                    ), seed, ())
                candidate_state = sresult.text.strip()
                problems = validate_state(candidate_state)
                if problems:
                    rresult = self._call(
                        raw_dir, f"tick_{tick:03d}_state_repair",
                        "case",
                        self._render(
                            "g2_state",
                            previous_state=state or DEFAULT_STATE,
                            new_updates="\n".join(
                                f"- {s}" for s in
                                sentences[last_refresh_at:]),
                            recent_material="\n".join(
                                f"- {x}" for x in negatives_buffer)
                            or "(the scene has been steady)",
                        ) + "\nYour previous reply was invalid ("
                        + "; ".join(problems) + "). Reply with the "
                        "complete state, every field present.",
                        seed, ())
                    candidate_state = rresult.text.strip()
                    if validate_state(candidate_state):
                        raise RuntimeError(
                            "g2_state still missing required fields "
                            "after the single repair")
                state = candidate_state
                state_evolution.append(
                    {"after_tick": tick, "kind": "refresh",
                     "text": state})
                last_refresh_at = len(sentences)
                negatives_buffer = []
            negatives_buffer.extend(obs.negative_facts)
            negatives_buffer.extend(obs.occlusions)

            menu = self._menu(obs)
            move, chooser_ms = self._choose_move(
                raw_dir, tick, menu, state or DEFAULT_STATE,
                " ".join(sentences[-MEMORY_WINDOW:]) or DEFAULT_MEMORY,
                len(sentences) - last_abstraction_at, seed,
                component="g2_choose_move", allowed=G2_MOVES,
                recent_moves=recent_moves_text(moves_history))

            def pick_single(o: FrameObservation, recent: list[str],
                            tick: int = tick) -> Candidate | None:
                if tick % BEYOND_EVERY == 0:      # M2 ON (unchanged)
                    overlooked = pick_beyond_low_saliency(
                        o, recent, exclude=beyond_recent)
                    if overlooked is not None:
                        beyond_recent.append(overlooked.label)
                        del beyond_recent[:-BEYOND_NOVELTY]
                        return overlooked
                return pick_content(o, recent)

            variables: dict[str, object]
            if move == "relation":
                pair = pick_relation_pair(obs, recent_labels)
                if pair is None:
                    move = "abstraction"
                    images, variables, labels = (obs.frame,), {}, []
                else:
                    a, b = pair
                    images = (obs.frame, a.crop, b.crop)
                    variables = {
                        "label": a.label, "depth_layer": a.depth_layer,
                        "label2": b.label,
                        "depth_layer2": b.depth_layer, "facts": "",
                    }
                    labels = [a.label, b.label]
            elif move in ("detail", "trace"):
                chosen = pick_single(obs, recent_labels)
                if chosen is None:
                    move = "abstraction"
                    images, variables, labels = (obs.frame,), {}, []
                else:
                    facts = (", at the edge of view"
                             if chosen.periphery else "")
                    for change in obs.changes:
                        if change.startswith(chosen.label):
                            state_txt = change[len(chosen.label):]
                            facts += (f", {state_txt.strip(' ()')} "
                                      "since the last look")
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
                variables = {"negatives": "; ".join(negs)
                             or "(nothing noted this moment)"}
                labels = []
            else:   # abstraction
                images, variables, labels = (obs.frame,), {}, []

            prompt = self._render(
                f"g2_interpret_{move}",
                state=state or DEFAULT_STATE,
                memory=" ".join(sentences[-MEMORY_WINDOW:])
                or DEFAULT_MEMORY,
                scene_material=menu,
                **variables)
            update, flags, result = self._guarded_update(
                raw_dir, f"tick_{tick:03d}_sentence", prompt, seed,
                images, sentences)
            moves_history.append(move)
            if move == "abstraction":
                last_abstraction_at = len(sentences) + 1
            recent_labels = (recent_labels + labels)[-NOVELTY_WINDOW:]
            emit(tick, move, update, labels, flags, result,
                 chooser_ms)

        final = {
            **record,
            "condition": "G2",
            "n_moments": n_ticks,
            "opening_ticks": len(OPENING_MOVES),
            "continuation_opportunities": n_ticks - len(OPENING_MOVES),
            "experience_seconds": n_ticks * TICK_SECONDS,
            "n_sentences": len(sentences),
            "sentences": schedule,
            "state_final": state,
            "state_evolution": state_evolution,
            "wall_clock_s": time.monotonic() - started,
        }
        (attempt / "final.json").write_text(json.dumps(
            final, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        (attempt / "config.json").write_text(json.dumps({
            "lane": "policy-g2-v1",
            "condition": "G2",
            "derivation": "narrative-turn revision of canonical "
                          "Policy F; divergences documented in "
                          "detective_eyes/policy_g2.py",
            "opening": list(OPENING_MOVES),
            "moves": list(G2_MOVES),
            "chooser_component": "g2_choose_move",
            "state_component": "g2_state",
            "state_fields": list(STATE_FIELDS),
            "summary_every": SUMMARY_EVERY,
            "ending_affordance": None,
            "beyond_every": BEYOND_EVERY,
            "beyond_novelty": BEYOND_NOVELTY,
            "memory_window": MEMORY_WINDOW,
            "max_chars": MAX_CHARS,
            "tick_seconds": TICK_SECONDS,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (attempt / "status.json").write_text(json.dumps(
            {"status": "succeeded"}) + "\n", encoding="utf-8")
        return final


__all__ = [
    "DEFAULT_STATE",
    "G2_BASELINE_CALLS",
    "G2_MOVES",
    "G2_STRICT_MAX_CALLS",
    "MAX_CHARS",
    "N_MOMENTS",
    "OPENING_MOVES",
    "REUSED_F",
    "STATE_FIELDS",
    "PolicyG2FakeProvider",
    "PolicyG2Runner",
    "display_violations",
    "observation_inputs_sha256",
    "seed_state",
    "validate_state",
    "verify_reused_f_cell",
]
