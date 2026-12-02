"""Typed state channels for the story-harness 2x2 lane.

Three strictly separated channels (docs/design/story_harness_2x2_v1.md):
the visual-affordance ledger (observation-derived only — fiction can
never enter it), the story canon (binding spoken commitments), and the
dramatic state. All records are pydantic-validated; a malformed update
fails BEFORE anything is committed, so partial mutation is impossible.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

BeatPurpose = Literal[
    "advance", "deepen", "reframe", "payoff", "atmosphere_hold", "landing"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LedgerEntry(_Strict):
    """One observed frame, derived ONLY from the frozen scan records."""

    time_s: float
    frame_file: str
    labels: list[str] = Field(default_factory=list)
    negatives: list[str] = Field(default_factory=list)
    occlusions: list[str] = Field(default_factory=list)
    changes: list[str] = Field(default_factory=list)
    confidences: list[float] = Field(default_factory=list)
    source_record: str = ""
    #: Scout "uncertain" items: creative affordances surfaced to the
    #: planner as EXPLICITLY unverified — never visual fact.
    uncertain_affordances: list[str] = Field(default_factory=list)


class VisualLedger(_Strict):
    clip_id: str
    entries: list[LedgerEntry] = Field(default_factory=list)

    def view_until(self, time_s: float) -> list[LedgerEntry]:
        return [e for e in self.entries if e.time_s <= time_s]


class StoryCanon(_Strict):
    """Binding fictional commitments already spoken."""

    roles: dict[str, str] = Field(default_factory=dict)
    relationships: list[str] = Field(default_factory=list)
    histories: list[str] = Field(default_factory=list)
    object_properties: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    promises: list[str] = Field(default_factory=list)
    secrets: list[str] = Field(default_factory=list)
    discoveries: list[str] = Field(default_factory=list)
    resolved: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)


class DramaticState(_Strict):
    protagonist: str = ""
    want: str = ""
    obstacle: str = ""
    stakes: str = ""
    secret: str = ""
    relationship: str = ""
    emotional_note: str = ""
    scene_location: str = ""
    motif: str = ""
    open_loops: list[str] = Field(default_factory=list)
    resolved_loops: list[str] = Field(default_factory=list)
    arc_position: str = "opening"
    canonical_events: list[str] = Field(default_factory=list)
    recent_images: list[str] = Field(default_factory=list)
    recent_openings: list[str] = Field(default_factory=list)
    recent_ideas: list[str] = Field(default_factory=list)


class StoryBible(_Strict):
    clip_id: str
    fiction_scope: Literal["H", "E"]
    replicate: int
    premise: str
    focal_character: str
    want: str
    obstacle: str
    stakes: str
    secret: str
    relationship: str
    motif: str
    voice: str
    open_loops: list[str] = Field(default_factory=list)
    visual_anchors: list[str] = Field(default_factory=list)
    initial_canon: StoryCanon = Field(default_factory=StoryCanon)


class BeatCard(_Strict):
    """The showrunner's locked plan handed verbatim to BOTH writers."""

    beat_index: int
    beat_time_s: float
    sentence_count: Literal[1, 2]
    purpose: BeatPurpose
    link_to_previous: str
    visual_anchors: list[str] = Field(default_factory=list)
    canon_used: list[str] = Field(default_factory=list)
    permitted_new_fiction: list[str] = Field(default_factory=list)
    stakes_or_relationship_change: str = ""
    open_loop_open: list[str] = Field(default_factory=list)
    open_loop_close: list[str] = Field(default_factory=list)
    future_direction: str = ""
    do_not_repeat: list[str] = Field(default_factory=list)
    safe_landing: str = ""


class ProseCandidate(_Strict):
    """A writer's typed envelope: the prose plus the delta it claims to
    have REALIZED. Permission (the beat card) is not evidence; only the
    selected candidate's validated realized delta may be committed."""

    text: str
    realized_new_fiction: list[str] = Field(default_factory=list)
    loops_opened: list[str] = Field(default_factory=list)
    loops_closed: list[str] = Field(default_factory=list)
    realized_stakes_or_relationship: str = ""


class EditorVerdict(_Strict):
    decision: Literal["A", "B", "repair"]
    reasons: list[str] = Field(default_factory=list)
    hard_gate_failures: list[str] = Field(default_factory=list)


class StateSnapshot(_Strict):
    canon: StoryCanon
    dramatic: DramaticState


def state_hash(snapshot: StateSnapshot) -> str:
    return hashlib.sha256(
        snapshot.model_dump_json().encode("utf-8")
    ).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_sentences(text: str) -> list[str]:
    """Deterministic sentence split on terminal punctuation."""
    out: list[str] = []
    buf: list[str] = []
    for token in text.replace("\n", " ").split():
        buf.append(token)
        if token.endswith((".", "!", "?", "…", '."', '!"', '?"')):
            out.append(" ".join(buf))
            buf = []
    if buf:
        out.append(" ".join(buf))
    return [s.strip() for s in out if s.strip()]


def word_count(sentence: str) -> int:
    return len([w for w in sentence.split() if any(c.isalnum() for c in w)])


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a model reply; raises ValueError."""
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                parsed = json.loads(text[start:i + 1])
                if not isinstance(parsed, dict):
                    raise ValueError("top-level JSON is not an object")
                return parsed
    raise ValueError(f"unterminated JSON object in reply: {text[:120]!r}")


def canonize(
    snapshot: StateSnapshot, card: BeatCard, candidate: ProseCandidate,
) -> tuple[StateSnapshot, dict[str, Any]]:
    """Deterministically validate + commit ONLY the selected candidate's
    REALIZED delta (correction pass 2026-07-23).

    The beat card grants permission; the candidate declares what its
    prose actually realized. Validation rules: realized fiction must be
    a subset of the card's permitted fiction; opened/closed loops must
    be permitted by the card; a closed loop must currently be open; a
    realized stakes/relationship update requires the card to have
    declared one. Any violation raises ValueError BEFORE any state is
    built, so the committed prior state is untouched.
    """
    sentences = split_sentences(candidate.text)
    if len(sentences) != card.sentence_count:
        raise ValueError(
            f"sentence count {len(sentences)} != required "
            f"{card.sentence_count}")
    for s in sentences:
        if s[-1] not in '.!?…"':
            raise ValueError(f"orphaned fragment (no terminal): {s!r}")

    permitted = set(card.permitted_new_fiction)
    unpermitted = [f for f in candidate.realized_new_fiction
                   if f not in permitted]
    if unpermitted:
        raise ValueError(
            f"realized fiction outside beat-card permission: "
            f"{unpermitted!r}")
    bad_open = [x for x in candidate.loops_opened
                if x not in card.open_loop_open]
    if bad_open:
        raise ValueError(f"opened loops not permitted by the card: "
                         f"{bad_open!r}")
    bad_close = [x for x in candidate.loops_closed
                 if x not in card.open_loop_close]
    if bad_close:
        raise ValueError(f"closed loops not permitted by the card: "
                         f"{bad_close!r}")
    not_open = [x for x in candidate.loops_closed
                if x not in snapshot.dramatic.open_loops]
    if not_open:
        raise ValueError(f"cannot close loops that are not open: "
                         f"{not_open!r}")
    if (candidate.realized_stakes_or_relationship
            and not card.stakes_or_relationship_change):
        raise ValueError("realized stakes/relationship update without a "
                         "declared change on the beat card")

    canon = snapshot.canon.model_copy(deep=True)
    canon.events.extend(candidate.realized_new_fiction)

    dramatic = snapshot.dramatic.model_copy(deep=True)
    if candidate.realized_stakes_or_relationship:
        dramatic.stakes = candidate.realized_stakes_or_relationship
    for loop in candidate.loops_opened:
        if loop not in dramatic.open_loops:
            dramatic.open_loops.append(loop)
    for loop in candidate.loops_closed:
        dramatic.open_loops.remove(loop)
        dramatic.resolved_loops.append(loop)
    dramatic.canonical_events.extend(candidate.realized_new_fiction)
    for s in sentences:
        opening = " ".join(s.split()[:2]).lower()
        dramatic.recent_openings = [
            *dramatic.recent_openings, opening][-8:]
    dramatic.recent_ideas = (
        dramatic.recent_ideas + candidate.realized_new_fiction
        + [card.link_to_previous])[-12:]

    new_snapshot = StateSnapshot(canon=canon, dramatic=dramatic)
    delta = {
        "canon_added_events": list(candidate.realized_new_fiction),
        "permitted_not_realized": sorted(
            permitted - set(candidate.realized_new_fiction)),
        "loops_opened": list(candidate.loops_opened),
        "loops_closed": list(candidate.loops_closed),
        "stakes_update": candidate.realized_stakes_or_relationship,
        "sentences": sentences,
        "word_counts": [word_count(s) for s in sentences],
    }
    return new_snapshot, delta
