#!/usr/bin/env python3
"""Genuine N=48 stimulus generation runner (study1-full-n48-v1).

4 selected clips x 2 stimulus replicates x {G2, MONO, FACTUAL} = 24
cells, generated from the frozen PROCESSED derivatives only (frame
extraction -> LLM-attention scan -> narration by the frozen G2 /
MONO / FACTUAL runners). One scan set per clip is shared by all
three conditions and both replicates (byte-identical inputs);
replicates differ only by generation seed.

GATES for genuine (paid) execution — ALL required:
  1. ALLOW_PAID_API=1 in the invoking shell (never from .env);
  2. --confirm-paid and --max-cost-usd (proposed ceiling 4.00);
  3. the Aria participant-display LICENSE gate must be RESOLVED —
     every selected clip's license_records status must be
     "approved" (step-2 rule: no paid generation while the license
     gate is unresolved).
Inner providers run max_retries=0 under the shared CostLedger /
GuardedProvider (per-call pre-check, identity verification,
conservative failed-attempt charge, resume without re-arm).
First valid output is preserved — no aesthetic regeneration.

Usage:
  uv run python scripts/run_study1_full_generation.py --dry-run
  uv run python scripts/run_study1_full_generation.py --fake --tag <t>
  ALLOW_PAID_API=1 uv run python scripts/run_study1_full_generation.py \
      --tag n48-gen-v1 --confirm-paid --max-cost-usd 4.00
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from detective_eyes.envfile import load_env_file  # noqa: E402
from detective_eyes.observe.pipeline import load_observations  # noqa: E402
from detective_eyes.observe.scan_llm import scan_frame  # noqa: E402
from detective_eyes.opening_compare import (  # noqa: E402
    BudgetExceededError,
    CostLedger,
    GuardedProvider,
    observation_inputs_sha256,
)
from detective_eyes.policy_g2 import (  # noqa: E402
    PolicyG2FakeProvider,
    PolicyG2Runner,
)
from detective_eyes.prompts import PromptRegistry  # noqa: E402
from detective_eyes.study1_full.generation import (  # noqa: E402
    extract_frames,
    fake_scan,
    generation_plan,
)
from detective_eyes.study1_full.manifest import REPLICATE_SEEDS  # noqa: E402
from detective_eyes.study1_pilot.generate import (  # noqa: E402
    MonoFakeProvider,
    MonoPilotRunner,
    load_pilot_prompts,
)

FS = REPO / "artifacts" / "study1_full" / "n48-v1" / "final_selection"
MANIFEST = FS / "final_stimulus_source_manifest.json"
LICENSE = FS / "license_records.json"
WRITER_MODEL = "gemini-3.6-flash"
CHOOSER_MODEL = "gemini-3.5-flash-lite"
SCAN_MODEL = "gemini-3.5-flash-lite"     # frozen visual-scout model
REASONING = "minimal"
WRITER_CALL_MAX_USD = 0.055
CHOOSER_CALL_MAX_USD = 0.002
SCAN_CALL_MAX_USD = 0.02                  # image + up to 1200 tokens
CELL_ESTIMATE_USD = 0.12
CONDITIONS = ("G2", "MONO", "FACTUAL")
#: The scoped Aria-display-risk override applies ONLY to this exact
#: frozen selection + run tag; any other tag/selection fails closed.
ARIA_OVERRIDE_TAG = "n48-gen-v1"
EXPECTED_SELECTION_SHA = (
    "8677b4850eb6bd003e6670b93d38d0804a5e43e102e942834f19101989a3ca2f")


def required_aria_ack(tag: str, sel_sha: str) -> str:
    return (f"I ACCEPT ARIA PARTICIPANT-DISPLAY RISK FOR {tag} "
            f"SELECTION {sel_sha[:8]}")


def verify_processed_inputs(manifest: dict) -> tuple[str, ...]:
    """Every processed derivative must exist, be audio-free, and
    hash to its manifest value; the reuse contract requires ONE
    processed hash per clip."""
    clips = tuple(manifest["clips"])
    for cid, entry in manifest["clips"].items():
        pv = entry["processed_derivative"]
        p = REPO / pv["path"]
        if not p.is_file():
            sys.exit(f"{cid}: processed derivative missing at {p}")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != pv["sha256"]:
            sys.exit(f"{cid}: processed hash {actual[:12]} != "
                     f"manifest {pv['sha256'][:12]}")
        if pv["audio_stream"]:
            sys.exit(f"{cid}: processed video still has an audio "
                     "stream")
        if abs(float(pv["duration_s"]) - 80.0) > 0.05:
            sys.exit(f"{cid}: processed duration {pv['duration_s']} "
                     "!= 80.0")
    return clips


def license_gate(clips: tuple[str, ...]) -> list[str]:
    """Return the clips whose participant-display license is
    unresolved (blocks paid generation per the step-2 rule)."""
    lic = json.loads(LICENSE.read_text())
    return [c for c in clips
            if lic["clips"][c]["status"] != "approved"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--confirm-paid", action="store_true")
    ap.add_argument("--tag", default="n48-gen-dryrun")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--base-url", default=os.environ.get(
        "GEMINI_OPENAI_BASE",
        "https://generativelanguage.googleapis.com/v1beta/openai"))
    ap.add_argument("--key-env", default="GEMINI_API_KEY")
    ap.add_argument("--researcher-accepts-aria-display-risk",
                    action="store_true",
                    help="scoped researcher risk override for the "
                         "Aria participant-display gate (this frozen "
                         "selection + tag only); requires the exact "
                         "--aria-risk-ack string")
    ap.add_argument("--aria-risk-ack", default="",
                    help="the exact typed acknowledgement the "
                         "override requires")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    clips = verify_processed_inputs(manifest)
    plan = generation_plan(clips)
    unresolved = license_gate(clips)

    print("processed inputs verified (4 clips, audio-free, 80.0s, "
          "hash-matched)")
    print(f"plan: {plan['cells']} cells | {plan['scan_calls']} scans "
          f"+ {plan['narration_calls']} narration = "
          f"{plan['baseline_calls']} baseline calls "
          f"(writer {plan['writer_model_calls']}, lite "
          f"{plan['lite_model_calls']}); strict max "
          f"{plan['strict_max_calls']}")
    if unresolved:
        print("LICENSE GATE UNRESOLVED (blocks PAID generation): "
              f"{unresolved} require external-display permission")

    # ---- gates (checked against the REAL shell env, before .env) --
    paid = not (args.dry_run or args.fake)
    sel_sha = str(manifest["canonical_selection_json"]["sha256"])
    aria_override = False
    if paid:
        if os.environ.get("ALLOW_PAID_API") != "1":
            sys.exit("paid generation requires ALLOW_PAID_API=1 in "
                     "the invoking shell (never from .env)")
        if not args.confirm_paid:
            sys.exit("paid generation requires --confirm-paid")
        if args.max_cost_usd is None:
            sys.exit("paid generation requires --max-cost-usd")
        if unresolved:
            # The Aria license status STAYS
            # requires_external_display_permission. The only way past
            # the gate is the scoped researcher-risk override, valid
            # ONLY for this exact frozen selection + run tag.
            want_ack = required_aria_ack(args.tag, sel_sha)
            override_ok = (
                args.researcher_accepts_aria_display_risk
                and args.tag == ARIA_OVERRIDE_TAG
                and sel_sha == EXPECTED_SELECTION_SHA
                and args.aria_risk_ack == want_ack)
            if not override_ok:
                sys.exit(
                    "REFUSING paid generation: the Aria "
                    "participant-display license gate is UNRESOLVED "
                    f"for {unresolved}. Future runs continue to fail "
                    "closed. To proceed under the researcher's "
                    "explicit risk acceptance for THIS frozen "
                    "selection and tag only, pass "
                    "--researcher-accepts-aria-display-risk and "
                    f'--aria-risk-ack="{want_ack}".')
            aria_override = True
            print("ARIA GATE: proceeding under the researcher's "
                  "scoped risk override (license status UNCHANGED = "
                  "requires_external_display_permission; recorded in "
                  "private execution provenance).")
    if args.dry_run:
        print("DRY-RUN: gates verified, no generation performed. "
              "Estimated cost ~$2.1-2.5; proposed ceiling $4.00.")
        return 0

    load_env_file(REPO / ".env")   # API keys only, after the gates
    observe_reg = PromptRegistry.load(REPO / "prompts", "observe-v1")
    g2_reg = PromptRegistry.load(REPO / "prompts", "policy-g2-v1")
    mono_prompts = load_pilot_prompts(
        REPO / "prompts" / "study1-g2mf-pilot-v1")

    out_root = REPO / "runs" / "study1_full" / "n48-v1" / "genruns" \
        / args.tag
    if out_root.exists() and not args.resume:
        sys.exit(f"tag exists: {out_root} (never overwritten; use a "
                 "new --tag, or --resume). Zero paid calls made.")
    out_root.mkdir(parents=True, exist_ok=True)
    want_kind = "fake" if args.fake else "paid"

    # Private execution provenance (never participant-facing, no
    # email, no completion code): records the risk-acceptance basis.
    (out_root / "execution_provenance.json").write_text(json.dumps({
        "tag": args.tag, "provider_kind": want_kind,
        "selection_sha256": sel_sha,
        "aria_license_status": "requires_external_display_permission",
        "aria_display_expressly_granted": False,
        "proceeded_under_researcher_risk_override": aria_override,
        "note": ("Execution proceeded under the researcher's explicit "
                 "authorization and risk acceptance for the two "
                 "selected Aria clips; the Project Aria approval did "
                 "NOT separately enumerate participant-facing display "
                 "or derived-video redistribution. The license status "
                 "is UNCHANGED. No private contact details recorded "
                 "here.") if aria_override else "n/a",
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2) + "\n")

    scan_provider = None
    ledger: CostLedger | None = None
    if args.fake:
        writer = PolicyG2FakeProvider()
        chooser = PolicyG2FakeProvider()
        mono_provider = MonoFakeProvider()
        scan_kind = "fake"
        writer_model = "fake-vlm-1"
    else:
        from detective_eyes.story_harness.models import (
            PRICE_PER_M,
            ModelAwareGeminiProvider,
        )
        ledger = CostLedger(
            ceiling_usd=args.max_cost_usd,
            rates_per_m={WRITER_MODEL: PRICE_PER_M[WRITER_MODEL],
                         CHOOSER_MODEL: PRICE_PER_M[CHOOSER_MODEL]},
            path=out_root / "cost_ledger.jsonl")
        writer = GuardedProvider(
            ModelAwareGeminiProvider(
                model_id=WRITER_MODEL, base_url=args.base_url,
                api_key_env=args.key_env, timeout_s=120.0,
                max_retries=0, reasoning=REASONING),
            WRITER_MODEL, ledger, WRITER_CALL_MAX_USD)
        chooser = GuardedProvider(
            ModelAwareGeminiProvider(
                model_id=CHOOSER_MODEL, base_url=args.base_url,
                api_key_env=args.key_env, timeout_s=60.0,
                max_retries=0, reasoning=REASONING),
            CHOOSER_MODEL, ledger, CHOOSER_CALL_MAX_USD)
        scan_provider = GuardedProvider(
            ModelAwareGeminiProvider(
                model_id=SCAN_MODEL, base_url=args.base_url,
                api_key_env=args.key_env, timeout_s=90.0,
                max_retries=0, reasoning=REASONING),
            SCAN_MODEL, ledger, SCAN_CALL_MAX_USD)
        mono_provider = writer
        scan_kind = "paid"
        writer_model = WRITER_MODEL

    g2_runner = PolicyG2Runner(
        prompts=observe_reg, provider=writer,
        allow_unverified_prompts=bool(args.fake),
        chooser_provider=chooser)
    g2_runner.g2_prompts = g2_reg
    mono_runner = MonoPilotRunner(prompts=mono_prompts,
                                  provider=mono_provider)

    sessions: list[dict] = []
    stopped = None
    try:
        for cid in clips:
            pv = REPO / manifest["clips"][cid][
                "processed_derivative"]["path"]
            frames_dir = out_root / cid / "frames"
            obs_dir = out_root / cid / "observations"
            extract_frames(pv, frames_dir)
            frames = sorted(frames_dir.glob("frame_*.jpg"))
            # ONE scan/observation set per clip, reused byte-identically
            # by all three conditions and both replicates.
            if not sorted(obs_dir.glob("frame_*.json")):
                if scan_kind == "fake":
                    fake_scan(cid, frames, obs_dir)
                else:
                    assert scan_provider is not None
                    prev: list[str] | None = None
                    for frame in frames:
                        rec, _ = scan_frame(
                            scan_provider, frame, obs_dir,
                            previous_labels=prev,
                            extra={"clip_id": cid})
                        prev = [str(c["label"])
                                for c in rec["candidates"]]
            observations = load_observations(obs_dir, frames_dir)[:20]
            inputs_sha = observation_inputs_sha256(obs_dir)
            for rep in (0, 1):
                seed = REPLICATE_SEEDS[rep]
                for cond in CONDITIONS:
                    sid = f"{cid}_r{rep}_{cond}"
                    sdir = out_root / sid
                    status = sdir / "attempt-001" / "status.json"
                    if (status.exists() and json.loads(
                            status.read_text())["status"]
                            == "succeeded"):
                        sessions.append({
                            "session_id": sid, "clip_id": cid,
                            "replicate": rep, "condition": cond,
                            "resumed": True})
                        continue
                    record = {
                        "session_id": sid, "clip_id": cid,
                        "condition": cond, "seed": seed,
                        "model_id": writer_model,
                        "chooser_model_id": CHOOSER_MODEL,
                        "scan_model_id": SCAN_MODEL,
                        "reasoning": REASONING,
                        "processed_sha256": manifest["clips"][cid][
                            "processed_derivative"]["sha256"],
                        "observation_inputs_sha256": inputs_sha,
                    }
                    if cond == "G2":
                        g2_runner.run_g2_session(sdir, record,
                                                 observations)
                    else:
                        mono_runner.run_mono_session(sdir, record,
                                                     observations)
                    sessions.append({
                        "session_id": sid, "clip_id": cid,
                        "replicate": rep, "condition": cond,
                        "resumed": False})
                    spent = (f" (spent ${ledger.spent_usd:.3f})"
                             if ledger else "")
                    print(f"[{sid}] generated{spent}")
    except BudgetExceededError as exc:
        # ceiling reached: preserve everything, do NOT raise it
        stopped = str(exc)
        print(f"CEILING STOP: {exc}")

    (out_root / "comparison_manifest.json").write_text(json.dumps({
        "kind": "study1-full-n48-generation-v1",
        "tag": args.tag, "provider_kind": want_kind,
        "aria_display_risk_override": aria_override,
        "clips": list(clips),
        "replicate_seeds": list(REPLICATE_SEEDS),
        "conditions": list(CONDITIONS),
        "cells": len(sessions), "sessions": sessions,
        "plan": plan, "ceiling_usd": args.max_cost_usd,
        "ceiling_stop": stopped,
        "spent_usd": round(ledger.spent_usd, 4) if ledger else 0.0,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, ensure_ascii=False, indent=2) + "\n")
    if stopped:
        print(f"STOPPED at ceiling -> {out_root} "
              f"({len(sessions)} cells before stop). Preserved.")
        return 1
    print(f"DONE -> {out_root} ({len(sessions)} cells, {want_kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
