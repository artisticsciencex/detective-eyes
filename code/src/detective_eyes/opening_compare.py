"""Isolated opening-strategy comparison lane for Policy F.

Three opening strategies (A: premise+tone, B: specific mystery, C: both)
are compared over IDENTICAL observations, with Policy F's continuation
pipeline otherwise unchanged. This module never edits the canonical
pipeline: it imports `detective_eyes.observe.pipeline` helpers and
subclasses ObserveRunner; the continuation tick loop is a minimal
faithful copy of the canonical policy-f branch (pipeline.run_session),
with these DOCUMENTED divergences and nothing else:

1. OPENING. The canonical three structured opening slots
   (open_scene/open_habit/open_hook, ticks 1-3) are replaced by ONE
   strategy-specific opening call that reads the first OPENING_TICKS
   observation moments (frames at t=0/4/8 s — the 8-10 s initial scan)
   and returns a strategy brief plus the first overlay sentence, which
   is displayed at the tick-3 moment. Ticks 1-2 are silent observation.
2. CASE-FILE SEED. The summary channel is seeded from the opening
   brief in the SAME case-file shape the canonical seed_case_file uses,
   so case_file_f2 refreshes absorb it; this is the minimal data
   connection that passes the selected opening state into the existing
   continuation writers ({{summary}} slots), with zero prompt edits.
3. MODELS. Writers/case-file/opening run on gemini-3.6-flash and the
   latency-critical chooser on gemini-3.5-flash-lite — the repository's
   verified identifiers — both at reasoning_effort="minimal" via the
   verified ModelAwareGeminiProvider (story-harness lane, imported
   unedited). The archived Study-1 request shape (gemini-3.5-flash via
   the legacy adapter with reasoning "none", gemini-3.1-flash-lite
   chooser) is contract-forbidden now ("none" unsupported; 3.1-lite
   archival-only) and is NOT reproduced.
4. LENGTH. Observations are truncated to the first N_MOMENTS (=20)
   records: 3 opening + 17 continuation opportunities, 80 s total.
5. NO WRITE-UP. The canonical post-session reader-facing write-up and
   title calls are skipped (the comparison is text-overlay only); they
   are post-narration additions, not continuation behavior.
6. OUTPUTS. Sessions are written to an isolated layout (attempt-001
   with config/opening/ticks/final/raw) carrying the strategy id and
   input hashes; the canonical private _write_session_outputs is not
   reused because its layout serves the frozen review player.

Everything else — PARAMS, menu construction with absent/blocked and
changes, beyond-AOI cadence and novelty, chooser (choose_move_f2, one
retry), case_file_f2 refresh every SUMMARY_EVERY sentences, writer
components interpret_<move>_f3, dedup and opener-repeat guards, and the
reassemble tail — is copied verbatim from the canonical policy-f path
or invoked through inherited methods.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from .observe.pipeline import (
    BEYOND_EVERY,
    BEYOND_NOVELTY,
    DEFAULT_MEMORY,
    DEFAULT_SUMMARY,
    E_MOVES,
    MEMORY_WINDOW,
    NOVELTY_WINDOW,
    PARAMS,
    REASSEMBLE_TAIL,
    SUMMARY_EVERY,
    Candidate,
    FrameObservation,
    ObserveRunner,
    pick_beyond_low_saliency,
    pick_content,
    pick_relation_pair,
    recent_moves_text,
)
from .providers.fake import FakeProvider

TICK_SECONDS = 4
#: The opening scan consumes the first three observation moments
#: (frames at t=0, 4, 8 s): the 8-10 s initial scan of the design.
OPENING_TICKS = 3
#: One comparison cell: 20 observation moments = 80 s of experience
#: (3 opening + 17 four-second continuation opportunities).
N_MOMENTS = 20

STRATEGIES: dict[str, dict[str, str]] = {
    "A": {
        "name": "Premise and tone",
        "component": "opening_premise_tone",
        "definition": "From the initial 8-10 s scan, establish an "
                      "open-ended detective-style premise and tone; "
                      "no explicit central mystery or narrative "
                      "question.",
    },
    "B": {
        "name": "Specific mystery",
        "component": "opening_mystery",
        "definition": "From the initial scan, establish one concrete "
                      "mystery/narrative question grounded in the "
                      "scanned surroundings; no broader premise beyond "
                      "what that question needs.",
    },
    "C": {
        "name": "Premise, tone, and mystery",
        "component": "opening_premise_mystery",
        "definition": "From the initial scan, establish both an "
                      "open-ended premise/tone and one specific "
                      "grounded mystery.",
    },
}


def parse_opening_json(text: str) -> dict[str, str]:
    """Parse the strategy call's STRICT JSON (tolerating md fences)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start = t.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in opening reply: {t[:80]!r}")
    obj = json.loads(t[start:t.rindex("}") + 1])
    if not isinstance(obj, dict):
        raise ValueError("opening reply is not a JSON object")
    out = {str(k): str(v) for k, v in obj.items()}
    if not out.get("opening_sentence", "").strip():
        raise ValueError("opening reply lacks opening_sentence")
    return out


def brief_case_seed(strategy: str, brief: dict[str, str]) -> str:
    """Seed the summary channel from the opening brief, mirroring the
    canonical seed_case_file shape so case_file_f2 refreshes absorb it
    (divergence #2; the only data connection into continuation)."""
    theory = brief.get("premise", "").strip()
    mystery = brief.get("mystery", "").strip()
    tone = brief.get("tone", "").strip()
    lines = [
        "FACTS: (accumulating — the narration has just opened)",
        f"ANOMALY: {mystery}" if mystery
        else "ANOMALY: (none registered yet)",
        "KEY CLUE: (not yet identified)",
        f"THEORY: {theory}" if theory else "THEORY: (none yet)",
        "COUNTEREVIDENCE: (none yet)",
        ("NEXT NEED: the observation that would advance the question "
         "above") if mystery
        else "NEXT NEED: the first concrete thread worth following",
    ]
    if tone:
        lines.append(f"TONE (keep this register): {tone}")
    return "\n".join(lines)


def observation_inputs_sha256(
    obs_dir: Path, n_moments: int = N_MOMENTS,
) -> str:
    """Digest of the EXACT observation records consumed (sorted names +
    file hashes over the first n_moments frozen scan records)."""
    lines = []
    for rec in sorted(obs_dir.glob("frame_*.json"))[:n_moments]:
        digest = hashlib.sha256(rec.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rec.name}")
    return hashlib.sha256(
        ("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


class BudgetExceededError(RuntimeError):
    """The conservative spend projection would cross the ceiling."""


class ModelIdentityError(RuntimeError):
    """A paid response reported an unexpected model identity."""


class CostLedger:
    """Per-run paid-spend ledger with a HARD ceiling. Every call —
    including retries — is checked BEFORE it begins (spent so far plus
    a conservative worst case for the call must stay at or under the
    ceiling) and recorded afterwards with input/output/reasoning
    tokens, exact reported model identity, latency, and billed cost.
    Only calls recorded here count against the ceiling (the approved
    new spend), never earlier runs."""

    def __init__(self, ceiling_usd: float,
                 rates_per_m: dict[str, tuple[float, float]],
                 path: Path) -> None:
        self.ceiling_usd = ceiling_usd
        self.rates = rates_per_m
        self.path = path
        self.spent_usd = 0.0
        self.calls = 0
        # a resumed run is the SAME approved spend: prior ledger rows
        # for this tag count against the ceiling, never re-arm it
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.spent_usd += float(row.get("cost_usd") or 0.0)
                self.calls += 1

    def check_before(self, label: str, call_max_usd: float) -> None:
        if self.spent_usd + call_max_usd > self.ceiling_usd:
            raise BudgetExceededError(
                f"refusing to begin {label}: spent "
                f"${self.spent_usd:.3f} + conservative call max "
                f"${call_max_usd:.3f} would exceed the "
                f"${self.ceiling_usd:.2f} ceiling")

    def check_cell(self, cell: str, cell_estimate_usd: float) -> None:
        if self.spent_usd + cell_estimate_usd > self.ceiling_usd:
            raise BudgetExceededError(
                f"refusing to begin cell {cell}: spent "
                f"${self.spent_usd:.3f} + conservative cell estimate "
                f"${cell_estimate_usd:.3f} would exceed the "
                f"${self.ceiling_usd:.2f} ceiling")

    def record(self, label: str, model: str, reported: str,
               prompt_tokens: int, completion_tokens: int,
               reasoning_tokens: int, latency_ms: float,
               note: str = "") -> float:
        rate_in, rate_out = self.rates.get(model, (0.0, 0.0))
        cost = (prompt_tokens / 1e6 * rate_in
                + completion_tokens / 1e6 * rate_out)
        return self._append(label, model, reported, prompt_tokens,
                            completion_tokens, reasoning_tokens,
                            latency_ms, cost, note)

    def record_flat(self, label: str, model: str, reported: str,
                    cost_usd: float, note: str) -> float:
        """Conservative flat charge for attempts whose true usage is
        unknowable (transport failure, missing usage block): the ledger
        must never under-count against the ceiling."""
        return self._append(label, model, reported, 0, 0, 0, 0.0,
                            cost_usd, note)

    def _append(self, label: str, model: str, reported: str,
                prompt_tokens: int, completion_tokens: int,
                reasoning_tokens: int, latency_ms: float,
                cost: float, note: str) -> float:
        self.spent_usd += cost
        self.calls += 1
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "call": label, "model": model,
                "reported_model_id": reported,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "latency_ms": round(latency_ms, 1),
                "cost_usd": round(cost, 6),
                "spent_usd": round(self.spent_usd, 6),
                **({"note": note} if note else {}),
            }, ensure_ascii=False) + "\n")
        return cost


class GuardedProvider:
    """Wraps a PAID provider with ceiling enforcement and strict model
    identity verification. EVERY attempt is checked before and
    ledgered after — the inner provider must be constructed with
    max_retries=0 so no HTTP-level retry can bill below this wrapper;
    pipeline-level retries (dedup, opener, chooser) call generate()
    again and are therefore checked and ledgered individually. A
    failed attempt or a response without a usage block is charged the
    conservative per-call worst case (never under-counted). An
    identity mismatch is LEDGERED FIRST (the call was billed), then
    aborts the run. Never used on the fake provider."""

    def __init__(self, inner: Any, requested_model: str,
                 ledger: CostLedger, call_max_usd: float) -> None:
        if getattr(inner, "_max_retries", 0) != 0:
            raise ValueError(
                "GuardedProvider requires an inner provider with "
                "max_retries=0: HTTP-level retries would bill below "
                "the ledger")
        self.inner = inner
        self.requested_model = requested_model
        self.ledger = ledger
        self.call_max_usd = call_max_usd
        self.name = getattr(inner, "name", "guarded")

    def generate(self, request: Any) -> Any:
        self.ledger.check_before(
            f"call on {self.requested_model}", self.call_max_usd)
        try:
            result = self.inner.generate(request)
        except Exception:
            # the attempt may still have been billed server-side;
            # charge the conservative worst case and surface the error
            self.ledger.record_flat(
                label=f"{self.requested_model} failed-attempt",
                model=self.requested_model, reported="(no response)",
                cost_usd=self.call_max_usd,
                note="attempt failed; conservative worst case charged")
            raise
        reported = str(result.reported_model_id)
        if result.prompt_tokens is None or result.completion_tokens is None:
            self.ledger.record_flat(
                label=self.requested_model,
                model=self.requested_model, reported=reported,
                cost_usd=self.call_max_usd,
                note="usage block missing; conservative worst case "
                     "charged")
        else:
            self.ledger.record(
                label=self.requested_model, model=self.requested_model,
                reported=reported,
                prompt_tokens=int(result.prompt_tokens),
                completion_tokens=int(result.completion_tokens),
                reasoning_tokens=int(
                    getattr(result, "reasoning_tokens", None) or 0),
                latency_ms=float(result.latency_ms))
        if self.requested_model not in reported:
            raise ModelIdentityError(
                f"requested {self.requested_model!r} but the endpoint "
                f"reported {reported!r}; aborting (the call was billed "
                "and has been ledgered)")
        return result


class OpeningCompareFakeProvider(FakeProvider):
    """Deterministic offline dialects for this lane: opening JSON,
    chooser words, case-file refreshes, and 60-140-char sentences."""

    name = "fake"
    _MOVE_CYCLE = ("detail", "relation", "trace", "detail", "doubt",
                   "abstraction", "relation", "detail")

    def __init__(self) -> None:
        super().__init__()
        self._chooser_i = 0

    def _respond(self, user_text: str, picks: list[str]) -> str:
        if "YOUR STRATEGY — A:" in user_text:
            return json.dumps({
                "premise": f"This corridor keeps small promises: the "
                           f"{picks[0]} and the {picks[1]} both wait "
                           "for someone who is late.",
                "tone": "patient, exact, quietly amused",
                "opening_sentence":
                    "Evening light settles over the platform where "
                    "every fixture waits in its assigned place for "
                    "the last crowd.",
            })
        if "YOUR STRATEGY — B:" in user_text:
            return json.dumps({
                "mystery": f"Someone moved the {picks[0]} since the "
                           "last service round — who needed it out of "
                           "sight, and why tonight?",
                "opening_sentence":
                    "Someone has shifted the barrier a hand's width "
                    "off its worn floor mark, and the scuff is fresh "
                    "enough to shine.",
            })
        if "YOUR STRATEGY — C:" in user_text:
            return json.dumps({
                "premise": f"The station runs on habits, and the "
                           f"{picks[0]} keeps their schedule.",
                "tone": "measured, forensic, warm at the edges",
                "mystery": f"The {picks[1]} stands where no cleaner "
                           "would leave it — who set it there between "
                           "rounds?",
                "opening_sentence":
                    "Under the timetable board, the night's first "
                    "clue sits in plain view where a tidy station "
                    "would never keep it.",
            })
        if "Reply with exactly one word" in user_text:
            word = self._MOVE_CYCLE[self._chooser_i
                                    % len(self._MOVE_CYCLE)]
            self._chooser_i += 1
            return word
        if "Rewrite the whole case file" in user_text:
            return ("FACTS: the platform holds its evening order; "
                    f"one {picks[0]} sits off its mark.\n"
                    "ANOMALY: the shifted barrier, registered once.\n"
                    f"KEY CLUE: the {picks[1]} — it could connect the "
                    "service round to the person who broke it.\n"
                    "THEORY: a routine was interrupted mid-task.\n"
                    "COUNTEREVIDENCE: (none yet)\n"
                    "NEXT NEED: any second mark that dates the "
                    "interruption")
        if "Reply with the sentence only" in user_text:
            fp = int(hashlib.sha256(
                user_text.encode()).hexdigest()[:4], 16)
            a, b = picks[fp % len(picks)], picks[(fp + 1) % len(picks)]
            return (f"The {a} beside the {b} keeps the interrupted "
                    f"routine visible, marker number {fp % 97} in an "
                    "orderly room.")
        return super()._respond(user_text, picks)


class OpeningCompareRunner(ObserveRunner):
    """Comparison runner: strategy opening + faithful policy-f
    continuation (see module docstring for the divergence list).

    ``opening_prompts`` must be set to the opening-compare-v1 registry
    after construction; continuation components render from the
    canonical observe-v1 registry exactly as the base class does."""

    opening_prompts: Any = None

    def run_opening_session(
        self,
        session_dir: Path,
        record: dict[str, Any],
        observations: list[FrameObservation],
        strategy: str,
    ) -> dict[str, Any]:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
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

        # ── opening: ONE strategy call over the first three moments ──
        opening_obs = observations[:OPENING_TICKS]
        menu_lines: list[str] = []
        for i, o in enumerate(opening_obs):
            menu_lines.append(f"moment {i + 1} (t={i * TICK_SECONDS}s):")
            menu_lines.extend(
                f"  [{c.region_id}] {c.label} — {c.depth_layer}"
                + (", overlooked" if c.low_saliency else "")
                for c in o.candidates)
            negs = list(o.negative_facts) + list(o.occlusions)
            if negs:
                menu_lines.append(
                    "  Absent or blocked: " + "; ".join(negs))
        if self.opening_prompts is None:
            raise RuntimeError(
                "opening_prompts registry not set on the runner")
        opening_prompt = self.opening_prompts.render(
            STRATEGIES[strategy]["component"],
            allow_unverified=self.allow_unverified,
            menu="\n".join(menu_lines) or "(nothing isolated)")
        oresult = self._call(
            raw_dir, "opening_strategy", "case", opening_prompt, seed,
            tuple(o.frame for o in opening_obs))
        brief = parse_opening_json(oresult.text)
        opening_sentence = brief["opening_sentence"].strip().strip('"')
        summary = brief_case_seed(strategy, brief)
        (attempt / "opening.json").write_text(json.dumps({
            "strategy": strategy,
            "strategy_name": STRATEGIES[strategy]["name"],
            "component": STRATEGIES[strategy]["component"],
            "brief": brief,
            "case_seed": summary,
            "scan_moments": OPENING_TICKS,
            "scan_window_s": [0, OPENING_TICKS * TICK_SECONDS],
            "latency_ms": oresult.latency_ms,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        sentences: list[str] = [opening_sentence]
        schedule = [{
            "tick": OPENING_TICKS, "mode": f"opening_{strategy}",
            "display_from_s": (OPENING_TICKS - 1) * TICK_SECONDS,
            "text": opening_sentence,
        }]
        with ticks_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "tick": OPENING_TICKS, "type": "sentence",
                "mode": f"opening_{strategy}", "phase": "opening",
                "sentence": opening_sentence, "labels": [],
                "latency_ms": oresult.latency_ms, "chooser_ms": None,
                "dedup_retry": False, "duplicate_after_retry": False,
                "opener_retry": False,
            }, ensure_ascii=False) + "\n")

        # ── continuation: faithful copy of the canonical policy-f
        # branch (chooser + writers + guards + case file + tail) ──────
        recent_labels: list[str] = []
        last_summary_at = 0
        last_abstraction_at = 0
        negatives_buffer: list[str] = []
        beyond_recent: list[str] = []
        moves_history: list[str] = []
        n_ticks = len(observations)

        for tick in range(OPENING_TICKS + 1, n_ticks + 1):
            obs = observations[tick - 1]
            if len(sentences) - last_summary_at >= SUMMARY_EVERY:
                sresult = self._call(
                    raw_dir, f"tick_{tick:03d}_summary", "case",
                    self._render(
                        "case_file_f2",
                        previous_summary=summary or DEFAULT_SUMMARY,
                        new_sentences="\n".join(
                            f"- {s}" for s in
                            sentences[last_summary_at:]),
                        negatives_recent="\n".join(
                            f"- {x}" for x in negatives_buffer)
                        or "(none noted)",
                    ), seed, ())
                summary = sresult.text.strip()
                last_summary_at = len(sentences)
                negatives_buffer = []
            negatives_buffer.extend(obs.negative_facts)
            negatives_buffer.extend(obs.occlusions)

            def pick_single(o: FrameObservation, recent: list[str],
                            tick: int = tick) -> Candidate | None:
                if tick % BEYOND_EVERY == 0:      # M2 ON (frozen config)
                    overlooked = pick_beyond_low_saliency(
                        o, recent, exclude=beyond_recent)
                    if overlooked is not None:
                        beyond_recent.append(overlooked.label)
                        del beyond_recent[:-BEYOND_NOVELTY]
                        return overlooked
                return pick_content(o, recent)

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

            chooser_ms: float | None = None
            if tick > n_ticks - REASSEMBLE_TAIL:
                move = "reassemble"
            else:
                move, chooser_ms = self._choose_move(
                    raw_dir, tick, menu, summary or DEFAULT_SUMMARY,
                    " ".join(sentences[-MEMORY_WINDOW:])
                    or DEFAULT_MEMORY,
                    len(sentences) - last_abstraction_at, seed,
                    component="choose_move_f2", allowed=E_MOVES,
                    recent_moves=recent_moves_text(moves_history))

            images: tuple[Path, ...]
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
                            state = change[len(chosen.label):].strip(
                                " ()")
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
                images = (obs.frame,)
                variables = {"negatives": "; ".join(negs)
                             or "(nothing noted this moment)"}
                labels = []
            elif move == "reassemble":
                images = (obs.frame,)
                variables = {"stage": (
                    "break" if tick == n_ticks - REASSEMBLE_TAIL + 1
                    else "redraw")}
                labels = []
            else:   # abstraction
                images, variables, labels = (obs.frame,), {}, []

            prompt = self._render(
                f"interpret_{move}_f3",
                summary=summary or DEFAULT_SUMMARY,
                memory=" ".join(sentences[-MEMORY_WINDOW:])
                or DEFAULT_MEMORY,
                **variables)
            result = self._call(
                raw_dir, f"tick_{tick:03d}_sentence", "sentence",
                prompt, seed, images)
            sentence = result.text.strip().strip('"')
            if not sentence:
                raise RuntimeError(
                    f"tick {tick}: empty sentence from provider")
            dedup_retry = False
            duplicate_after_retry = False
            recent_norm = {s.casefold()
                           for s in sentences[-MEMORY_WINDOW:]}
            if sentence.casefold() in recent_norm:
                dedup_retry = True
                retry = self._call(
                    raw_dir, f"tick_{tick:03d}_sentence_dedup",
                    "sentence",
                    prompt + "\nYou already wrote exactly that "
                    "sentence. Observe again and write a DIFFERENT "
                    "one — new opening, new emphasis, or a different "
                    "specific.", seed, images)
                candidate_text = retry.text.strip().strip('"')
                if candidate_text:
                    sentence = candidate_text
                    result = retry
                if sentence.casefold() in recent_norm:
                    duplicate_after_retry = True
            opener_retry = False
            prev_first = (sentences[-1].split()[0].casefold()
                          if sentences else "")
            if prev_first and (sentence.split()[0].casefold()
                               == prev_first):
                opener_retry = True
                retry = self._call(
                    raw_dir, f"tick_{tick:03d}_sentence_opener",
                    "sentence",
                    prompt + "\nYour last sentence also began with "
                    f"\"{sentences[-1].split()[0]}\" — begin this one "
                    "with a different word.", seed, images)
                candidate_text = retry.text.strip().strip('"')
                if candidate_text:
                    sentence = candidate_text
                    result = retry
            sentences.append(sentence)
            moves_history.append(move)
            if move == "abstraction":
                last_abstraction_at = len(sentences)
            recent_labels = (recent_labels + labels)[-NOVELTY_WINDOW:]
            schedule.append({
                "tick": tick, "mode": move,
                "display_from_s": (tick - 1) * TICK_SECONDS,
                "text": sentence,
            })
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

        final = {
            **record,
            "strategy": strategy,
            "strategy_name": STRATEGIES[strategy]["name"],
            "n_moments": n_ticks,
            "opening_ticks": OPENING_TICKS,
            "continuation_opportunities": n_ticks - OPENING_TICKS,
            "experience_seconds": n_ticks * TICK_SECONDS,
            "n_sentences": len(sentences),
            "sentences": schedule,
            "case_file_final": summary,
            "wall_clock_s": time.monotonic() - started,
        }
        (attempt / "final.json").write_text(json.dumps(
            final, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        (attempt / "config.json").write_text(json.dumps({
            "lane": "opening-compare-v1",
            "strategy": strategy,
            "strategy_definition": STRATEGIES[strategy]["definition"],
            "continuation": "policy f (f3, M2 beyond-AOI, llm "
                            "attention) — canonical branch copied "
                            "verbatim; divergences documented in "
                            "detective_eyes/opening_compare.py",
            "moves": list(E_MOVES),
            "chooser_component": "choose_move_f2",
            "summary_component": "case_file_f2",
            "reassemble_tail": REASSEMBLE_TAIL,
            "beyond_every": BEYOND_EVERY,
            "beyond_novelty": BEYOND_NOVELTY,
            "summary_every": SUMMARY_EVERY,
            "memory_window": MEMORY_WINDOW,
            "params": {k: list(v) for k, v in PARAMS.items()},
            "tick_seconds": TICK_SECONDS,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (attempt / "status.json").write_text(json.dumps(
            {"status": "succeeded"}) + "\n", encoding="utf-8")
        return final
