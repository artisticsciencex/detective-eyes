"""Deterministic diagnostics for story-harness sessions.

These metrics inform review but never decide the winning condition, and
fiction is never scored as failure unless the fiction CONTRACT is
violated (contract adherence is the editor's job at generation time;
here we only audit mechanical properties).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

_STOP = {"the", "a", "an", "and", "of", "to", "in", "on", "at", "with",
         "his", "her", "its", "their", "that", "this", "as", "is", "was",
         "while", "near", "under", "over", "for", "from", "by"}


def _content_words(text: str) -> list[str]:
    return [w.strip(".,!?…\"'").lower() for w in text.split()
            if w.strip(".,!?…\"'").lower() not in _STOP
            and any(c.isalnum() for c in w)]


def _ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def run_diagnostics(session_dir: Path) -> dict[str, Any]:
    final = json.loads(
        (session_dir / "final.json").read_text(encoding="utf-8"))
    beats = [json.loads(line) for line in
             (session_dir / "beats.jsonl").read_text(
                 encoding="utf-8").splitlines()]
    calls = []
    for raw in sorted(
            (session_dir / "raw_provider_responses").glob("*.json")):
        calls.append(json.loads(raw.read_text(encoding="utf-8")))

    sentences = [str(s["text"]) for s in final["sentences"]]
    n = len(sentences)

    # duplication / repetition
    exact_dupes = n - len(set(sentences))
    openings = Counter(" ".join(s.split()[:2]).lower() for s in sentences)
    repeated_openings = {k: v for k, v in openings.items() if v > 1}
    all_words = _content_words(" ".join(sentences))
    four_grams = Counter(_ngrams(all_words, 4))
    repeated_4grams = {" ".join(k): v for k, v in four_grams.items()
                       if v > 1}
    overlaps: list[float] = []
    for i, s in enumerate(sentences):
        cur = set(_content_words(s))
        if not cur:
            continue
        window = set()
        for prev in sentences[max(0, i - 5):i]:
            window |= set(_content_words(prev))
        if window:
            overlaps.append(len(cur & window) / len(cur))
    high_overlap = sum(1 for o in overlaps if o >= 0.6)

    # budgets
    def wc(s: str) -> int:
        return len([w for w in s.split() if any(c.isalnum() for c in w)])

    word_ok = sum(1 for s in sentences if 9 <= wc(s) <= 16)
    beat_word_ok = 0
    for b in beats:
        total = sum(int(w) for w in b["delta"]["word_counts"])
        expected = (9, 16) if len(b["delta"]["sentences"]) == 1 else (18, 32)
        if expected[0] <= total <= expected[1]:
            beat_word_ok += 1
    sentence_count_ok = all(
        len(b["delta"]["sentences"]) == b["beat_card"]["sentence_count"]
        for b in beats)

    # state consistency where represented
    state_errors = sum(
        1 for b in beats if b.get("state_after") == b.get("state_before"))
    protagonist_first = beats[0]["beat_card"].get("canon_used", []) \
        if beats else []

    # causality audit: the declared bound AND every actual image input
    leakage = [c["call"] for c in calls
               if float(c.get("max_input_time_s", 0.0)) - 1e-9
               > _beat_time_of(c, beats)]
    image_leakage = [
        c["call"] for c in calls
        if any(float(img.get("time_s", 0.0)) - 1e-9
               > float(c.get("max_input_time_s", 0.0))
               for img in c.get("images", []))]

    # prefix boundary completeness
    boundaries_complete = (
        len(final["sentences"]) == final["n_sentences"]
        and all("beat_time_s" in s and "sentence_index" in s
                for s in final["sentences"]))

    role_latency = final.get("role_latency_ms", {})
    critical = [float(b["critical_path_ms"]) for b in beats] or [0.0]

    return {
        "n_sentences": n,
        "exact_duplicate_sentences": exact_dupes,
        "repeated_openings": repeated_openings,
        "repeated_content_4grams": len(repeated_4grams),
        "high_recent_overlap_sentences": high_overlap,
        "session_max_recent_overlap": max(overlaps) if overlaps else 0.0,
        "word_budget_compliant_sentences": word_ok,
        "beat_word_budget_compliant": beat_word_ok,
        "sentence_count_compliant": sentence_count_ok,
        "state_update_noop_beats": state_errors,
        "future_frame_leakage_calls": leakage,
        "future_image_leakage_calls": image_leakage,
        "calls_with_images": sum(
            1 for c in calls if c.get("images")),
        "prefix_boundaries_complete": boundaries_complete,
        "role_latency_ms": role_latency,
        "critical_path_ms_mean": sum(critical) / len(critical),
        "critical_path_ms_max": max(critical),
        "api_calls": final.get("api_calls"),
        "repairs_used": sum(1 for b in beats if b.get("repair_used")),
        "note": ("diagnostics are advisory; fiction is not a failure "
                 "unless it violates the selected fiction contract; "
                 "protagonist/canon spot-check fields: "
                 f"{protagonist_first[:2]}"),
    }


def _beat_time_of(call: dict[str, Any], beats: list[dict[str, Any]]) -> float:
    name = str(call.get("call", ""))
    if not name.startswith("beat_"):
        return 8.0  # initialization calls are bounded by the obs window
    idx = int(name.split("_")[1])
    for b in beats:
        if int(b["beat_index"]) == idx:
            return float(b["beat_time_s"])
    return float("inf")
