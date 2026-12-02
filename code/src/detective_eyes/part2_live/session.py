"""Live, incremental adaptation of the LOCKED Policy G2 narrator.

The narrative logic is a line-for-line port of the per-tick body of
``PolicyG2Runner.run_g2_session`` (``detective_eyes/policy_g2.py``) into
an incremental API; the guarded writer, chooser, menu builder, and
prompt rendering are INHERITED from ``PolicyG2Runner`` — not copied —
so no G2 narrative code is duplicated or altered.

PROMPTS: the live lane renders from ``prompts/policy-g2-live-v1``, a
derived registry whose ONLY divergence from the locked policy-g2-v1
is cadence wording that would be false under adjustable
participant-selected tempo (audited line-level diff:
artifacts/part2_proto/prompt_diff_live_vs_g2.md). The equivalence
claim is therefore ARCHITECTURE equivalence — identical code path,
identical call sequence, byte-identical outputs when both runners use
the same registry — plus that audited cadence-only prompt diff; NOT a
byte-identical-prompt claim against the locked registry.

Divergences from the batch runner are DELIVERY-ONLY:

* observations arrive one at a time and the session is OPEN-ENDED (the
  ``N_MOMENTS`` cap is a batch-comparison artifact; a live participant
  may stop at any time);
* the tick ordinal equals the accepted-update ordinal (identical in the
  batch runner, where every tick accepts exactly one update), so the
  five-accepted-update state refresh and the Beyond-AOI cadence stay
  ACCEPTED-COUNT-based — never wall-clock-based;
* the state refresh runs at the START of the continuation tick that
  needs it (i.e. during the previous update's visible period, because
  the client requests the next update while the current one is shown),
  and the refreshed state feeds that tick's chooser and writer — the
  session never silently reverts to a stale state;
* ending simply stops at the current coherent prefix: NO reassemble
  slots, NO final title, NO post-session write-up (G2's locked terminal
  contract, ``ending_affordance: None``);
* per-tick timing (chooser / writer / state-refresh latency) is
  returned to the caller for the participant-facing tempo loop.

The eventual paid configuration is FROZEN as in the locked lane
(writer/opening/state ``gemini-3.6-flash``, chooser
``gemini-3.5-flash-lite``, minimal reasoning); this prototype pass runs
deterministic fake providers only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..observe.pipeline import (
    BEYOND_EVERY,
    BEYOND_NOVELTY,
    DEFAULT_MEMORY,
    MEMORY_WINDOW,
    NOVELTY_WINDOW,
    SUMMARY_EVERY,
    Candidate,
    FrameObservation,
    pick_beyond_low_saliency,
    pick_content,
    pick_relation_pair,
    recent_moves_text,
)
from ..policy_g2 import (
    DEFAULT_STATE,
    G2_MOVES,
    MAX_CHARS,
    OPENING_MOVES,
    STATE_FIELDS,
    PolicyG2Runner,
    seed_state,
    validate_state,
)
from ..prompts import PromptRegistry
from ..providers.base import Provider

#: Provisional unified narrative-tempo settings (participant-selected):
#: the same value controls BOTH how long the current update stays
#: visible AND the start-to-start spacing of clue requests.
TEMPO_SETTINGS_MS: dict[str, int] = {
    "quick": 4000,
    "balanced": 6000,
    "relaxed": 8000,
}
DEFAULT_TEMPO = "balanced"

#: PARTICIPANT-FACING pace labels. The stored enum stays
#: quick/balanced/relaxed for compatibility; the label describes the
#: MINIMUM passage-display (reading/dwell) duration, never a promised
#: cadence. Actual inter-passage timing is
#: ``max(minimum, generation readiness)``.
PACE_LABELS: dict[str, str] = {
    "quick": "Faster",
    "balanced": "Balanced",
    "relaxed": "Slower",
}

#: Consent versioning is DELIBERATE: each material change to the
#: participant information gets a new version so historical sessions
#: stay valid under the exact wording they received.
#: * v2 (2026-07-29): University of Tokyo wording; no-audio camera video
#:   + sampled-frame retention.
#: * v3 (2026-07-30): Detective Eyes identity + neutral goal
#:   explanation; minimum-reading-duration pace framing.
PART2_CONSENT_VERSION = "part2-consent-v3-2026-07-30-detective-eyes"

#: Frozen eventual paid configuration (NOT used in this pass — the
#: prototype runs deterministic fake providers only). The scan model
#: is PINNED to gemini-3.5-flash-lite: the legacy Policy-F live app's
#: 3.1-flash-lite scan default does NOT apply to Part II.
FROZEN_PAID_MODELS = {
    "scan": "gemini-3.5-flash-lite",
    "chooser": "gemini-3.5-flash-lite",
    "writer_opening_state": "gemini-3.6-flash",
    "reasoning": "minimal",
}


class LiveG2Session(PolicyG2Runner):
    """One open-ended live G2 session fed one observation at a time.

    ``advance(obs)`` generates exactly one accepted update (opening
    ticks 1-3 in the locked scene -> pressure -> hook order, then one
    chooser + one selected writer per continuation) and returns the
    update with its per-call timing. ``end()`` stops the story at its
    current coherent prefix and writes the immutable attempt outputs.
    """

    def __init__(
        self,
        prompts: PromptRegistry,
        provider: Provider,
        chooser_provider: Provider,
        session_dir: Path,
        seed: int = 1001,
    ) -> None:
        super().__init__(
            prompts=prompts,
            provider=provider,
            allow_unverified_prompts=False,
            chooser_provider=chooser_provider,
        )
        # every component — including the inherited chooser — renders
        # from the policy-g2-v1 registry (PolicyG2Runner._render).
        self.g2_prompts = prompts
        self.session_dir = session_dir
        self.attempt = session_dir / "attempt-001"
        self.raw_dir = self.attempt / "raw_provider_responses"
        self.raw_dir.mkdir(parents=True, exist_ok=False)
        self.ticks_file = self.attempt / "ticks.jsonl"
        self.seed = int(seed)
        self.sentences: list[str] = []
        self.schedule: list[dict[str, Any]] = []
        self.state_evolution: list[dict[str, Any]] = []
        self.recent_labels: list[str] = []
        self.beyond_recent: list[str] = []
        self.moves_history: list[str] = []
        self.negatives_buffer: list[str] = []
        self.state: str = ""
        self.last_refresh_at = 0
        self.last_abstraction_at = 0
        self.ended = False
        self._started = time.monotonic()
        #: attempts per tick ordinal — a RETRIED tick (after a loud
        #: guard failure) writes its raw provider files into a
        #: separate retry subdirectory so no provenance is overwritten
        self._attempts: dict[int, int] = {}
        (self.attempt / "config.json").write_text(
            json.dumps(
                {
                    "lane": "part2-live-v1",
                    "condition": "G2-live",
                    "derivation": (
                        "incremental live adaptation of the locked G2 "
                        "narrator (PolicyG2Runner); narrative logic "
                        "unchanged — delivery is live and open-ended; "
                        "prompts from the cadence-only derived "
                        "registry (see prompt_registry)"
                    ),
                    "prompt_registry": getattr(
                        prompts, "version", "unknown"),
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
                    "tempo_settings_ms": dict(TEMPO_SETTINGS_MS),
                    "default_tempo": DEFAULT_TEMPO,
                    "frozen_paid_models": dict(FROZEN_PAID_MODELS),
                    "provider_kind": getattr(
                        provider, "name", "unknown"),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # ── incremental delivery ────────────────────────────────────────

    @property
    def accepted(self) -> int:
        return len(self.sentences)

    def advance(
        self, obs: FrameObservation, after_pace_save: bool = False
    ) -> dict[str, Any]:
        """Generate exactly ONE accepted update from this observation.

        TRANSACTIONAL: a loud guard failure restores every piece of
        narrative state to its pre-call value, so a retried tick never
        builds on ghost material from an observation that produced no
        accepted update (a state unreachable in the batch runner,
        where any failure aborts the whole attempt). Raw provider
        files of a failed attempt are PRESERVED — a retry writes into
        a separate retry subdirectory instead of overwriting them.
        """
        if self.ended:
            raise RuntimeError("session already ended")
        tick = len(self.sentences) + 1
        n_prior = self._attempts.get(tick, 0)
        self._attempts[tick] = n_prior + 1
        raw_dir = self.raw_dir
        if n_prior:                      # retried ordinal: no overwrite
            raw_dir = self.raw_dir / f"retry-{tick:03d}-{n_prior}"
            raw_dir.mkdir(parents=True, exist_ok=True)
        snapshot = (
            list(self.negatives_buffer), list(self.beyond_recent),
            list(self.recent_labels), list(self.moves_history),
            self.state, self.last_refresh_at,
            self.last_abstraction_at, len(self.state_evolution),
        )
        try:
            if tick <= len(OPENING_MOVES):
                return self._opening_tick(
                    tick, obs, after_pace_save, raw_dir)
            return self._continuation_tick(
                tick, obs, after_pace_save, raw_dir)
        except Exception:
            (self.negatives_buffer, self.beyond_recent,
             self.recent_labels, self.moves_history, self.state,
             self.last_refresh_at, self.last_abstraction_at,
             n_evo) = snapshot
            del self.state_evolution[n_evo:]
            raise

    def _emit(
        self,
        tick: int,
        mode: str,
        update: str,
        labels: list[str],
        flags: dict[str, Any],
        result: Any,
        chooser_ms: float | None,
        refresh_ms: float | None,
        after_pace_save: bool,
    ) -> dict[str, Any]:
        self.sentences.append(update)
        self.schedule.append({"tick": tick, "mode": mode, "text": update})
        record = {
            "tick": tick,
            "type": "sentence",
            "mode": mode,
            "phase": ("opening" if mode in OPENING_MOVES else None),
            "sentence": update,
            "labels": labels,
            "latency_ms": result.latency_ms,
            "chooser_ms": chooser_ms,
            "refresh_ms": refresh_ms,
            "after_pace_save": after_pace_save,
            **flags,
        }
        with self.ticks_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {
            "tick": tick,
            "accepted": len(self.sentences),
            "mode": mode,
            "text": update,
            "writer_ms": float(result.latency_ms),
            "chooser_ms": chooser_ms,
            "refresh_ms": refresh_ms,
            "refresh_ran": refresh_ms is not None,
        }

    # ── ticks 1-3: F's three-slot opening, refunctioned (ported) ────

    def _opening_tick(
        self, tick: int, obs: FrameObservation, after_pace_save: bool,
        raw_dir: Path,
    ) -> dict[str, Any]:
        mode = OPENING_MOVES[tick - 1]
        self.negatives_buffer.extend(obs.negative_facts)
        self.negatives_buffer.extend(obs.occlusions)
        if mode == "open_hook":
            hook = pick_beyond_low_saliency(
                obs, self.recent_labels, exclude=self.beyond_recent
            ) or pick_content(obs, self.recent_labels)
            if hook is None:
                raise RuntimeError("open_hook: no candidates in frame")
            self.beyond_recent.append(hook.label)
            del self.beyond_recent[:-BEYOND_NOVELTY]
            images: tuple[Path, ...] = (obs.frame, hook.crop)
            prompt = self._render(
                "g2_open_hook",
                memory=" ".join(self.sentences) or DEFAULT_MEMORY,
                label=hook.label,
                depth_layer=hook.depth_layer,
                facts=(", at the edge of view" if hook.periphery else ""),
            )
            labels = [hook.label]
        else:
            images = (obs.frame,)
            prompt = self._render(
                f"g2_{mode}",
                memory=" ".join(self.sentences) or DEFAULT_MEMORY,
                menu=self._menu(obs),
            )
            labels = []
        update, flags, result = self._guarded_update(
            raw_dir, f"tick_{tick:03d}_{mode}", prompt, self.seed,
            images, self.sentences,
        )
        out = self._emit(
            tick, mode, update, labels, flags, result, None, None,
            after_pace_save,
        )
        if len(self.sentences) == len(OPENING_MOVES):
            # mechanical seed from the three opening updates — no call
            self.state = seed_state(self.sentences)
            self.state_evolution.append(
                {"after_tick": len(OPENING_MOVES), "kind": "seed",
                 "text": self.state}
            )
            self.last_refresh_at = len(self.sentences)
        return out

    # ── ticks 4+: chooser + one writer; refresh every 5 (ported) ────

    def _maybe_refresh_state(
        self, tick: int, raw_dir: Path
    ) -> float | None:
        """Refresh the six-field narrative state when five accepted
        updates have accumulated since the last refresh (accepted-count
        based, never wall-clock). Runs at the start of the tick that
        needs it — i.e. during the previous update's visible period —
        so THIS tick's chooser and writer already use the refreshed
        state."""
        if len(self.sentences) - self.last_refresh_at < SUMMARY_EVERY:
            return None
        refresh_ms = 0.0
        sresult = self._call(
            raw_dir, f"tick_{tick:03d}_state", "case",
            self._render(
                "g2_state",
                previous_state=self.state or DEFAULT_STATE,
                new_updates="\n".join(
                    f"- {s}" for s in self.sentences[self.last_refresh_at:]
                ),
                recent_material="\n".join(
                    f"- {x}" for x in self.negatives_buffer
                )
                or "(the scene has been steady)",
            ),
            self.seed, (),
        )
        refresh_ms += float(sresult.latency_ms)
        candidate_state = sresult.text.strip()
        problems = validate_state(candidate_state)
        if problems:
            rresult = self._call(
                raw_dir, f"tick_{tick:03d}_state_repair", "case",
                self._render(
                    "g2_state",
                    previous_state=self.state or DEFAULT_STATE,
                    new_updates="\n".join(
                        f"- {s}"
                        for s in self.sentences[self.last_refresh_at:]
                    ),
                    recent_material="\n".join(
                        f"- {x}" for x in self.negatives_buffer
                    )
                    or "(the scene has been steady)",
                )
                + "\nYour previous reply was invalid ("
                + "; ".join(problems)
                + "). Reply with the complete state, every field present.",
                self.seed, (),
            )
            refresh_ms += float(rresult.latency_ms)
            candidate_state = rresult.text.strip()
            if validate_state(candidate_state):
                raise RuntimeError(
                    "g2_state still missing required fields after the "
                    "single repair"
                )
        self.state = candidate_state
        self.state_evolution.append(
            {"after_tick": tick, "kind": "refresh", "text": self.state}
        )
        self.last_refresh_at = len(self.sentences)
        self.negatives_buffer = []
        return refresh_ms

    def _continuation_tick(
        self, tick: int, obs: FrameObservation, after_pace_save: bool,
        raw_dir: Path,
    ) -> dict[str, Any]:
        refresh_ms = self._maybe_refresh_state(tick, raw_dir)
        self.negatives_buffer.extend(obs.negative_facts)
        self.negatives_buffer.extend(obs.occlusions)

        menu = self._menu(obs)
        move, chooser_ms = self._choose_move(
            raw_dir, tick, menu, self.state or DEFAULT_STATE,
            " ".join(self.sentences[-MEMORY_WINDOW:]) or DEFAULT_MEMORY,
            len(self.sentences) - self.last_abstraction_at, self.seed,
            component="g2_choose_move", allowed=G2_MOVES,
            recent_moves=recent_moves_text(self.moves_history),
        )

        def pick_single(
            o: FrameObservation, recent: list[str], tick: int = tick
        ) -> Candidate | None:
            if tick % BEYOND_EVERY == 0:  # M2 ON (unchanged)
                overlooked = pick_beyond_low_saliency(
                    o, recent, exclude=self.beyond_recent
                )
                if overlooked is not None:
                    self.beyond_recent.append(overlooked.label)
                    del self.beyond_recent[:-BEYOND_NOVELTY]
                    return overlooked
            return pick_content(o, recent)

        variables: dict[str, object]
        images: tuple[Path, ...]
        if move == "relation":
            pair = pick_relation_pair(obs, self.recent_labels)
            if pair is None:
                move = "abstraction"
                images, variables, labels = (obs.frame,), {}, []
            else:
                a, b = pair
                images = (obs.frame, a.crop, b.crop)
                variables = {
                    "label": a.label,
                    "depth_layer": a.depth_layer,
                    "label2": b.label,
                    "depth_layer2": b.depth_layer,
                    "facts": "",
                }
                labels = [a.label, b.label]
        elif move in ("detail", "trace"):
            chosen = pick_single(obs, self.recent_labels)
            if chosen is None:
                move = "abstraction"
                images, variables, labels = (obs.frame,), {}, []
            else:
                facts = ", at the edge of view" if chosen.periphery else ""
                for change in obs.changes:
                    if change.startswith(chosen.label):
                        state_txt = change[len(chosen.label):]
                        facts += (
                            f", {state_txt.strip(' ()')} since the last look"
                        )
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
                "negatives": "; ".join(negs) or "(nothing noted this moment)"
            }
            labels = []
        else:  # abstraction
            images, variables, labels = (obs.frame,), {}, []

        prompt = self._render(
            f"g2_interpret_{move}",
            state=self.state or DEFAULT_STATE,
            memory=" ".join(self.sentences[-MEMORY_WINDOW:])
            or DEFAULT_MEMORY,
            scene_material=menu,
            **variables,
        )
        update, flags, result = self._guarded_update(
            raw_dir, f"tick_{tick:03d}_sentence", prompt, self.seed,
            images, self.sentences,
        )
        self.moves_history.append(move)
        if move == "abstraction":
            self.last_abstraction_at = len(self.sentences) + 1
        self.recent_labels = (self.recent_labels + labels)[-NOVELTY_WINDOW:]
        return self._emit(
            tick, move, update, labels, flags, result, chooser_ms,
            refresh_ms, after_pace_save,
        )

    # ── terminal: stop at the current coherent prefix ───────────────

    def end(self, displayed: int | None = None) -> dict[str, Any]:
        """Stop the open-ended story at its current coherent prefix.

        NO reassemble slots, NO final title, NO post-session write-up —
        the locked G2 terminal contract (``ending_affordance: None``);
        end() makes ZERO provider calls. When ``displayed`` is given
        (the count of updates the participant actually SAW), the
        participant-facing story in final.json is exactly that
        displayed prefix — a generated-but-never-displayed sentence is
        never presented as part of the participant's story, while the
        full generation record stays in ticks.jsonl for provenance.
        """
        if self.ended:
            raise RuntimeError("session already ended")
        self.ended = True
        n_generated = len(self.sentences)
        n_story = (max(0, min(int(displayed), n_generated))
                   if displayed is not None else n_generated)
        final = {
            "lane": "part2-live-v1",
            "condition": "G2-live",
            "seed": self.seed,
            "n_sentences": n_story,
            "sentences": self.schedule[:n_story],
            "generated_ticks": n_generated,
            "undisplayed_generated": n_generated - n_story,
            "opening_ticks": min(n_story, len(OPENING_MOVES)),
            "state_final": self.state,
            "state_evolution": self.state_evolution,
            "ending": (
                "stopped at the DISPLAYED coherent prefix — no "
                "reassemble, no title, no write-up"
            ),
            "wall_clock_s": time.monotonic() - self._started,
        }
        (self.attempt / "final.json").write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (self.attempt / "status.json").write_text(
            json.dumps({"status": "succeeded"}) + "\n", encoding="utf-8"
        )
        return final


__all__ = [
    "DEFAULT_TEMPO",
    "FROZEN_PAID_MODELS",
    "PART2_CONSENT_VERSION",
    "TEMPO_SETTINGS_MS",
    "LiveG2Session",
]
