"""The immutable 48-slot assignment manifest for the confirmatory
N=48 study: 4 held-out clips x 2 stimulus replicates x 6 condition
orders, each slot completed by exactly one participant.

The comparative-item orientation (which of G2/MONO appears LEFT in
the primary seven-point item) is a DETERMINISTIC manifest rule —
(order_index + replicate_index) % 2 — never Python's randomized
hash(). Validation proves every balance invariant at build time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CONDITIONS = ("G2", "MONO", "FACTUAL")
ORDERS: tuple[tuple[str, str, str], ...] = (
    ("G2", "MONO", "FACTUAL"),
    ("G2", "FACTUAL", "MONO"),
    ("MONO", "G2", "FACTUAL"),
    ("MONO", "FACTUAL", "G2"),
    ("FACTUAL", "G2", "MONO"),
    ("FACTUAL", "MONO", "G2"),
)
N_CLIPS = 4
N_REPLICATES = 2
N_SLOTS = N_CLIPS * N_REPLICATES * len(ORDERS)  # 48
#: Configured generation seeds per replicate index (provenance).
REPLICATE_SEEDS = (1001, 2001)


@dataclass(frozen=True)
class Slot:
    """One immutable assignment slot."""

    slot_index: int
    slot_id: str
    clip_id: str
    replicate_index: int
    order_index: int          # 0-5 into ORDERS
    order: tuple[str, str, str]
    g2_left: bool             # comparative item: G2 on the left?
    seed: int                 # replicate generation seed (provenance)

    def as_record(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "slot_id": self.slot_id,
            "clip_id": self.clip_id,
            "replicate_index": self.replicate_index,
            "order_index": self.order_index,
            "order": list(self.order),
            "g2_left": self.g2_left,
            "replicate_seed": self.seed,
        }


def build_manifest(clip_ids: tuple[str, str, str, str],
                   ) -> tuple[Slot, ...]:
    """Build the 48 immutable slots in a stable, documented order:
    clip-major, then replicate, then order index."""
    if len(clip_ids) != N_CLIPS or len(set(clip_ids)) != N_CLIPS:
        raise ValueError(f"exactly {N_CLIPS} distinct clip ids "
                         f"required, got {clip_ids!r}")
    slots: list[Slot] = []
    for clip in clip_ids:
        for rep in range(N_REPLICATES):
            for o_i, order in enumerate(ORDERS):
                slots.append(Slot(
                    slot_index=len(slots),
                    slot_id=f"{clip}-r{rep}-o{o_i + 1}",
                    clip_id=clip,
                    replicate_index=rep,
                    order_index=o_i,
                    order=order,
                    g2_left=(o_i + rep) % 2 == 0,
                    seed=REPLICATE_SEEDS[rep],
                ))
    manifest = tuple(slots)
    validate_manifest(manifest)
    return manifest


def validate_manifest(slots: tuple[Slot, ...]) -> None:
    """Every locked balance invariant; raises on any violation."""
    if len(slots) != N_SLOTS:
        raise ValueError(f"{len(slots)} slots != {N_SLOTS}")
    ids = [s.slot_id for s in slots]
    if len(set(ids)) != N_SLOTS:
        raise ValueError("slot ids are not unique")
    clips = sorted({s.clip_id for s in slots})
    if len(clips) != N_CLIPS:
        raise ValueError(f"{len(clips)} clips != {N_CLIPS}")
    # each order exactly 8x
    for o_i in range(len(ORDERS)):
        n = sum(1 for s in slots if s.order_index == o_i)
        if n != 8:
            raise ValueError(f"order {o_i + 1} used {n}x != 8")
    # 12 slots per clip; 6 per clip-replicate block
    for clip in clips:
        if sum(1 for s in slots if s.clip_id == clip) != 12:
            raise ValueError(f"clip {clip} != 12 slots")
        for rep in range(N_REPLICATES):
            block = [s for s in slots
                     if s.clip_id == clip and s.replicate_index == rep]
            if len(block) != 6:
                raise ValueError(f"{clip} r{rep} != 6 slots")
            if sorted(s.order_index for s in block) != list(range(6)):
                raise ValueError(f"{clip} r{rep}: orders not the "
                                 "full permutation set")
            # comparative orientation 3/3 inside every block
            g2_left = sum(1 for s in block if s.g2_left)
            if g2_left != 3:
                raise ValueError(f"{clip} r{rep}: G2-left {g2_left} "
                                 "!= 3")
    # every condition 16x in every presentation position; 48 each
    for pos in range(3):
        for cond in CONDITIONS:
            n = sum(1 for s in slots if s.order[pos] == cond)
            if n != 16:
                raise ValueError(
                    f"{cond} in position {pos + 1}: {n} != 16")
    # overall orientation balance 24/24
    total_left = sum(1 for s in slots if s.g2_left)
    if total_left != N_SLOTS // 2:
        raise ValueError(f"G2-left total {total_left} != 24")
    # orientation not permanently confounded with order, clip, or
    # replicate: each level of each factor sees BOTH orientations
    for o_i in range(len(ORDERS)):
        subset = {s.g2_left for s in slots if s.order_index == o_i}
        if subset != {True, False}:
            raise ValueError(f"order {o_i + 1} confounded with "
                             "orientation")
    for clip in clips:
        subset = {s.g2_left for s in slots if s.clip_id == clip}
        if subset != {True, False}:
            raise ValueError(f"clip {clip} confounded with "
                             "orientation")
    for rep in range(N_REPLICATES):
        subset = {s.g2_left for s in slots if s.replicate_index == rep}
        if subset != {True, False}:
            raise ValueError(f"replicate {rep} confounded with "
                             "orientation")
