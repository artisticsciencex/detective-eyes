"""Pilot generation lane: monolithic MONO and FACTUAL cells + pinned
G2 reuse.

MONO and FACTUAL share ONE code path: the same runner method, template, menu
renderer, observation prefix, model parameters, history, and guards.
The only per-condition input is the delimited contract block. The
locked policy_g2 module is imported READ-ONLY so the menu text and
the display contract are byte-the-same machinery G2 used — never a
re-implementation that could drift.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment

from ..observe.pipeline import PARAMS, FrameObservation
from ..opening_compare import N_MOMENTS, TICK_SECONDS
from ..policy_g2 import MAX_CHARS, PolicyG2Runner, display_violations
from ..providers.base import GenerationRequest, GenerationResult, Provider
from ..providers.fake import FakeProvider

PILOT_LANE = "study1-g2mf-pilot-v1"
CONDITIONS = ("G2", "MONO", "FACTUAL")
#: Secret internal ids -> generation source. G2 is REUSED paid output,
#: pinned by hash; MONO and FACTUAL are the only new cells.
PINNED_G2 = {
    "path": "runs/policy_g2/g2-fg2-v1/G2_G2_personal_4216_1001",
    "final_json_sha256":
        "83e4cdf13c1b1d651dfe6565add657c71ffc64685772ff53bb0486adf"
        "65da122",
    "ticks_jsonl_sha256":
        "9ab55c24084e1a32cdba675559945e21ff20b040026df710c87d1f932"
        "7f5ad0e",
}
PINNED_VIDEO_SHA256 = (
    "4b00dca2d2283ba340dd0c47a66267758d83bf1a77b7b1e75577c4f2a3e36567")
PILOT_CLIP = "personal_4216"
VIDEO_SECONDS = N_MOMENTS * TICK_SECONDS  # exactly 80 s
CONTRACT_BEGIN = "<<<BEGIN CONDITION CONTRACT>>>"
CONTRACT_END = "<<<END CONDITION CONTRACT>>>"
#: Per-cell baseline: one direct writer call per update, nothing else.
MONO_BASELINE_CALLS = N_MOMENTS
#: Strict maximum: every update may add ONE dedup retry and ONE
#: display repair (recorded; still-violating output fails loudly).
MONO_STRICT_MAX_CALLS = N_MOMENTS * 3


def _strip_frontmatter(text: str) -> str:
    """Prompt files carry provenance frontmatter (--- ... ---) that
    must never enter a rendered prompt."""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].lstrip("\n")
    return text


def load_pilot_prompts(prompts_dir: Path) -> dict[str, str]:
    """Load the shared template and both contracts, frontmatter
    stripped, with content hashes for provenance."""
    out: dict[str, str] = {}
    for name in ("mono_update", "contract_mono",
                 "contract_factual"):
        raw = (prompts_dir / f"{name}.txt").read_text(encoding="utf-8")
        out[name] = _strip_frontmatter(raw).strip("\n")
        out[f"{name}_sha256"] = hashlib.sha256(
            raw.encode("utf-8")).hexdigest()
    return out


_ENV = ImmutableSandboxedEnvironment(
    undefined=StrictUndefined, autoescape=False,
    keep_trailing_newline=False)


def render_update_prompt(
    prompts: dict[str, str], condition: str, tick: int,
    history: list[str], scene_material: str,
) -> str:
    """Render one monolithic update prompt. PURE function of the
    prefix (tick, accepted history, this moment's menu) so tests can
    prove the causality boundary: the rendered prompt for tick t is
    identical whether or not later observations exist."""
    if condition not in ("MONO", "FACTUAL"):
        raise ValueError(
            f"monolithic render for MONO/FACTUAL only: {condition}")
    contract = prompts["contract_mono" if condition == "MONO"
                       else "contract_factual"]
    numbered = "\n".join(
        f"{i}. {s}" for i, s in enumerate(history, start=1)
    ) or "(none yet — this is your first update)"
    return _ENV.from_string(prompts["mono_update"]).render(
        tick=tick, total=N_MOMENTS, contract=contract,
        history=numbered, scene_material=scene_material)


def verify_pinned_g2(repo: Path) -> dict[str, Any]:
    """The reused G2 cell must match BOTH pinned hashes, be a
    succeeded attempt, and hold exactly 20 sentences on the 0-76 s
    schedule. Returns the parsed final.json. Never regenerates."""
    attempt = repo / PINNED_G2["path"] / "attempt-001"
    for fname, key in (("final.json", "final_json_sha256"),
                       ("ticks.jsonl", "ticks_jsonl_sha256")):
        actual = hashlib.sha256((attempt / fname).read_bytes(
            )).hexdigest()
        if actual != PINNED_G2[key]:
            raise ValueError(
                f"pinned G2 {fname} hash mismatch: {actual[:12]}… != "
                f"{PINNED_G2[key][:12]}…")
    status = json.loads((attempt / "status.json").read_text(
        encoding="utf-8"))
    if status.get("status") != "succeeded":
        raise ValueError("pinned G2 cell is not a succeeded attempt")
    final: dict[str, Any] = json.loads(
        (attempt / "final.json").read_text(encoding="utf-8"))
    sched = final["sentences"]
    times = [int(s["display_from_s"]) for s in sched]
    if len(sched) != N_MOMENTS or times != list(
            range(0, VIDEO_SECONDS, TICK_SECONDS)):
        raise ValueError(
            f"pinned G2 schedule invalid: {len(sched)} sentences, "
            f"times {times[:3]}…{times[-1:]}")
    return final


class MonoFakeProvider(FakeProvider):
    """Deterministic offline stand-in for the pilot lane. MONO-style
    prompts (storyteller contract) get mildly fictional lines;
    FACTUAL-style prompts get observational lines — so fake bundles
    exercise real condition-distinct text."""

    name = "fake"
    _M_STEMS = (
        "Someone left the {a} turned toward the {b}, and tonight that "
        "small choice reads like a message",
        "The {a} keeps its patient watch while the {b} pretends not "
        "to notice; both are waiting",
        "Whoever passed the {a} last was hurrying; the {b} still "
        "holds the shape of that hurry",
        "Between the {a} and the {b} an old arrangement continues, "
        "quiet and nearly done",
    )
    _F_STEMS = (
        "The {a} stands nearer than the {b}, their edges picked out "
        "by the same cold light",
        "Past the {a}, the {b} repeats its pattern down the line, "
        "unchanged since the last look",
        "The {a} shows small wear along one side while the {b} "
        "behind it stays in shadow",
        "Light moves across the {a} first, then reaches the {b}, "
        "keeping the same slow order",
    )

    def __init__(self) -> None:
        super().__init__()
        self._n = 0

    def _respond(self, user_text: str, picks: list[str]) -> str:
        if CONTRACT_BEGIN in user_text:
            # Use the REAL menu labels from the rendered prompt so
            # fake transcripts are scene-anchored and the bundle's
            # attention-check derivation exercises the same rule the
            # genuine build will use.
            import re

            labels = re.findall(r"\[\d+\] ([^\n—]+?) —", user_text)
            pool = [lb.strip() for lb in labels] or list(picks)
            fictional = "STORYTELLER" in user_text
            stems = self._M_STEMS if fictional else self._F_STEMS
            stem = stems[self._n % len(stems)]
            self._n += 1
            fp = int(hashlib.sha256(
                user_text.encode()).hexdigest()[:4], 16)
            a = pool[fp % len(pool)]
            b = pool[(fp + 1) % len(pool)]
            if a == b:
                b = pool[(fp + 2) % len(pool)]
            return stem.format(a=a, b=b) + "."
        return super()._respond(user_text, picks)


class MonoPilotRunner:
    """ONE shared runner for MONO and FACTUAL: per update, one direct writer
    call with the full frame, the complete menu text, and the
    complete accepted history — no chooser, no move selection, no
    state, no refresh calls, no editors or parallel candidates."""

    def __init__(self, prompts: dict[str, str],
                 provider: Provider) -> None:
        self.prompts = prompts
        self.provider = provider

    def _call(self, raw_dir: Path, prompt_dir: Path, name: str,
              prompt: str, seed: int, images: tuple[Path, ...],
              ) -> GenerationResult:
        """One recorded provider call: the EXACT rendered prompt is
        stored alongside the raw response (hosted raw requests
        redact message content)."""
        temperature, top_p, max_tokens = PARAMS["sentence"]
        (prompt_dir / f"{name}.txt").write_text(
            prompt + "\n", encoding="utf-8")
        result = self.provider.generate(GenerationRequest(
            system="", user_text=prompt, image_paths=images,
            temperature=temperature, top_p=top_p,
            max_tokens=max_tokens, seed=seed))
        (raw_dir / f"{name}.json").write_text(json.dumps({
            "request": result.raw_request_redacted,
            "response": result.raw_response_redacted,
            "latency_ms": result.latency_ms,
            "reported_model_id": result.reported_model_id,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result

    def run_mono_session(
        self, session_dir: Path, record: dict[str, Any],
        observations: list[FrameObservation],
    ) -> dict[str, Any]:
        condition = str(record["condition"])
        if condition not in ("MONO", "FACTUAL"):
            raise ValueError(f"unknown pilot condition: {condition}")
        observations = observations[:N_MOMENTS]
        if len(observations) < N_MOMENTS:
            raise ValueError(
                f"need {N_MOMENTS} observation moments, got "
                f"{len(observations)}")
        attempt = session_dir / "attempt-001"
        raw_dir = attempt / "raw_provider_responses"
        prompt_dir = attempt / "rendered_prompts"
        raw_dir.mkdir(parents=True)
        prompt_dir.mkdir(parents=True)
        ticks_file = attempt / "ticks.jsonl"
        seed = int(record["seed"])
        started = time.monotonic()

        sentences: list[str] = []
        schedule: list[dict[str, Any]] = []
        for tick in range(1, N_MOMENTS + 1):
            # CAUSALITY BOUNDARY: only observations[tick-1] (current
            # frame + this moment's records) and earlier accepted
            # updates reach the prompt; nothing later exists here.
            obs = observations[tick - 1]
            menu = PolicyG2Runner._menu(obs)
            prompt = render_update_prompt(
                self.prompts, condition, tick, sentences, menu)
            name = f"tick_{tick:03d}_update"
            result = self._call(raw_dir, prompt_dir, name, prompt,
                                seed, (obs.frame,))
            update = result.text.strip().strip('"')
            if not update:
                raise RuntimeError(f"{name}: empty update from "
                                   "provider")
            flags: dict[str, Any] = {
                "dedup_retry": False, "display_retry": False,
            }
            # Exact-duplicate protection against the COMPLETE
            # accepted history (20 updates is small): one recorded
            # retry, truthfully re-checked.
            accepted = {s.casefold() for s in sentences}
            if update.casefold() in accepted:
                flags["dedup_retry"] = True
                retry = self._call(
                    raw_dir, prompt_dir, f"{name}_dedup",
                    prompt + "\nYou already wrote exactly that "
                    "update. Write a DIFFERENT one — new opening, "
                    "new emphasis, or a different specific.",
                    seed, (obs.frame,))
                candidate = retry.text.strip().strip('"')
                if candidate:
                    update = candidate
                    result = retry
                if update.casefold() in accepted:
                    raise RuntimeError(
                        f"{name}: still an exact duplicate after "
                        "the single retry; failing loudly")
            problems = display_violations(update)
            if problems:
                flags["display_retry"] = True
                retry = self._call(
                    raw_dir, prompt_dir, f"{name}_display",
                    prompt + "\nRevise your update: "
                    + "; ".join(problems) + ".", seed, (obs.frame,))
                candidate = retry.text.strip().strip('"')
                if candidate:
                    update = candidate
                    result = retry
                remaining = display_violations(update)
                if remaining:
                    raise RuntimeError(
                        f"{name}: update still violates the display "
                        "contract after the single repair "
                        f"({'; '.join(remaining)}); failing loudly")
                if update.casefold() in accepted:
                    # the repair must not smuggle in a duplicate the
                    # original passed (truthful recompute of EVERY
                    # guard after EVERY retry)
                    raise RuntimeError(
                        f"{name}: display repair produced an exact "
                        "duplicate of an accepted update; failing "
                        "loudly")
            flags["char_count"] = len(update)
            sentences.append(update)
            schedule.append({
                "tick": tick, "mode": "update",
                "display_from_s": (tick - 1) * TICK_SECONDS,
                "text": update,
            })
            with ticks_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "tick": tick, "type": "sentence",
                    "mode": "update", "sentence": update,
                    "latency_ms": result.latency_ms,
                    **flags,
                }, ensure_ascii=False) + "\n")

        final: dict[str, Any] = {
            **record,
            "n_moments": N_MOMENTS,
            "experience_seconds": VIDEO_SECONDS,
            "n_sentences": len(sentences),
            "sentences": schedule,
            "wall_clock_s": time.monotonic() - started,
        }
        (attempt / "final.json").write_text(json.dumps(
            final, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        (attempt / "config.json").write_text(json.dumps({
            "lane": PILOT_LANE,
            "condition": condition,
            "architecture": "monolithic direct writer: one call per "
                            "update; no chooser, no move selection, "
                            "no narrative state, no refresh calls, "
                            "no editor/critic/parallel candidates",
            "contract_component": (
                "contract_mono" if condition == "MONO"
                else "contract_factual"),
            "template_component": "mono_update",
            "prompt_sha256": {
                k: self.prompts[f"{k}_sha256"] for k in
                ("mono_update", "contract_mono", "contract_factual")},
            "history": "complete accepted narration",
            "dedup_scope": "complete accepted narration",
            "max_chars": MAX_CHARS,
            "tick_seconds": TICK_SECONDS,
            "baseline_calls": MONO_BASELINE_CALLS,
            "strict_max_calls": MONO_STRICT_MAX_CALLS,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (attempt / "status.json").write_text(json.dumps(
            {"status": "succeeded"}) + "\n", encoding="utf-8")
        return final
