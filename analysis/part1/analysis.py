#!/usr/bin/env python3
"""Reproducible, de-identified analysis for Study 1 (N=48).

The build step reads the live participant tree once, validates the completed
slot set against the immutable manifest, and creates a de-identified source
snapshot.  It never reads answer values from identity files and never exports
Prolific identifiers.  Later verification reads only the frozen snapshot.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import random
import re
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LIVE = REPO / "runs/study1_full/n48-v1/genuine_bundle/participants"
BUNDLE = REPO / "runs/study1_full/n48-v1/genuine_bundle/bundle.json"
SLOT_MANIFEST = (
    REPO
    / "artifacts/study1_full/n48-v1/final_selection/n48_slot_manifest_final.json"
)
PROLIFIC_EXPORT = Path(
    "~/[redacted-path].csv"
)
SNAPSHOT = HERE / "source_snapshot"
DERIVED = HERE / "derived"

CONDITIONS = ("G2", "MONO", "FACTUAL")
METRICS = (
    "enjoyment",
    "anticipation",
    "followable_story",
    "carryforward",
    "scene_influence",
    "minor_significance",
    "repetitiveness",
    "natural_scene_connection",
    "beyond_visible_content",
)
QUALITY_METRICS = METRICS[:-1]
PAIRS = (("G2", "MONO"), ("G2", "FACTUAL"), ("MONO", "FACTUAL"))
METRIC_LABELS = {
    "enjoyment": "Enjoyment",
    "anticipation": "Wanted to know what came next",
    "followable_story": "Followable story/account",
    "carryforward": "Earlier developments carried forward",
    "scene_influence": "Visible scene shaped development",
    "minor_significance": "Minor details felt significant",
    "repetitiveness": "Repetitive/formulaic (higher is worse)",
    "natural_scene_connection": "Naturally connected to the scene",
    "beyond_visible_content": "Content beyond what was directly visible",
}

THEMES: dict[str, tuple[str, ...]] = {
    "story_interest_or_mystery": (
        r"\binterest",
        r"\bengag",
        r"\benjoy",
        r"\bmystery",
        r"\bsuspense",
        r"\bplot\b",
        r"\bstory\b",
        r"\bdrew me",
        r"\bemotive",
        r"\bhumou?r",
    ),
    "coherence_or_followability": (
        r"\bcoher",
        r"\bflow",
        r"\bfollow",
        r"\bmade sense",
        r"\bmake sense",
        r"\bunderstood",
        r"\bconfus",
        r"\bword salad",
    ),
    "visual_grounding_or_accuracy": (
        r"\bmatch",
        r"\btied to",
        r"\bscene",
        r"\bon.?screen",
        r"\baccur",
        r"\bvisual",
        r"\bdescrib",
        r"\benvironment",
        r"\bvideo",
    ),
    "pacing_or_readability": (
        r"\bpace",
        r"\bpacing",
        r"\btoo fast",
        r"\bslower",
        r"\bread",
        r"\bsubtitle",
        r"\bwords dis",
        r"\btiming",
        r"\bhurried",
        r"\bkeep up",
    ),
    "repetition": (
        r"\brepet",
        r"\bredund",
        r"\bformulaic",
    ),
    "fiction_calibration": (
        r"\bmade up",
        r"\bspurious",
        r"\boutlandish",
        r"\bridiculous",
        r"\bover the top",
        r"\bhidden meaning",
        r"\babstract",
        r"\bdrama",
        r"\bimplied",
        r"\binvent",
    ),
    "general_dislike_or_no_good_option": (
        r"\bdid not like",
        r"\bdidn't like",
        r"\bawful",
        r"\bboring",
        r"\birritat",
        r"\bnever watch",
        r"\bno preference",
        r"\bnone of",
        r"\bforced to choose",
    ),
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires at least one value")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def iqr(values: Sequence[float]) -> float:
    return quantile(values, 0.75) - quantile(values, 0.25)


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float],
    *,
    seed_key: str,
    iterations: int = 20_000,
) -> tuple[float, float]:
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    source = list(float(value) for value in values)
    n = len(source)
    estimates = [
        statistic([source[rng.randrange(n)] for _ in range(n)])
        for _ in range(iterations)
    ]
    return quantile(estimates, 0.025), quantile(estimates, 0.975)


def exact_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    tail = min(wins, losses)
    lower = sum(math.comb(n, k) for k in range(tail + 1)) / (2**n)
    return min(1.0, 2 * lower)


def average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        average = ((i + 1) + j) / 2
        for k in range(i, j):
            ranks[indexed[k][0]] = average
        i = j
    return ranks


def wilcoxon_signed_rank(values: Sequence[float]) -> dict[str, float | int]:
    nonzero = [float(value) for value in values if value != 0]
    if not nonzero:
        return {
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "z": 0.0,
            "p_two_sided": 1.0,
            "rank_biserial": 0.0,
        }
    abs_values = [abs(value) for value in nonzero]
    ranks = average_ranks(abs_values)
    w_plus = sum(rank for rank, value in zip(ranks, nonzero) if value > 0)
    w_minus = sum(rank for rank, value in zip(ranks, nonzero) if value < 0)
    n = len(nonzero)
    tie_counts = Counter(abs_values)
    variance = n * (n + 1) * (2 * n + 1) / 24
    variance -= sum(
        count**3 - count for count in tie_counts.values() if count > 1
    ) / 48
    mean = n * (n + 1) / 4
    delta = w_plus - mean
    correction = 0.5 if delta > 0 else (-0.5 if delta < 0 else 0.0)
    z = (delta - correction) / math.sqrt(variance) if variance > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    total_rank = w_plus + w_minus
    rbc = (w_plus - w_minus) / total_rank if total_rank else 0.0
    return {
        "n_nonzero": n,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "z": z,
        "p_two_sided": p,
        "rank_biserial": rbc,
    }


def friedman_test(rows: Sequence[Sequence[float]]) -> dict[str, float]:
    n = len(rows)
    k = len(rows[0])
    rank_sums = [0.0] * k
    tie_total = 0.0
    for row in rows:
        ranks = average_ranks(row)
        for index, rank in enumerate(ranks):
            rank_sums[index] += rank
        counts = Counter(row)
        tie_total += sum(count**3 - count for count in counts.values())
    q = (12 / (n * k * (k + 1))) * sum(value**2 for value in rank_sums)
    q -= 3 * n * (k + 1)
    correction = 1 - tie_total / (n * (k**3 - k))
    if correction > 0:
        q /= correction
    # k=3, so df=2 and the chi-square survival function is exp(-q/2).
    p = math.exp(-q / 2)
    kendalls_w = q / (n * (k - 1))
    return {"q": q, "df": float(k - 1), "p": p, "kendalls_w": kendalls_w}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * len(p_values)
    previous = 0.0
    m = len(p_values)
    for rank, (original_index, p_value) in enumerate(indexed):
        candidate = min(1.0, (m - rank) * p_value)
        previous = max(previous, candidate)
        adjusted[original_index] = previous
    return adjusted


def two_group_permutation_p(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    seed_key: str,
    iterations: int = 100_000,
) -> float:
    a = list(float(value) for value in values_a)
    b = list(float(value) for value in values_b)
    observed = abs(statistics.mean(a) - statistics.mean(b))
    combined = a + b
    n_a = len(a)
    rng = random.Random(
        int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:16], 16)
    )
    extreme = 0
    for _ in range(iterations):
        shuffled = combined[:]
        rng.shuffle(shuffled)
        difference = abs(
            statistics.mean(shuffled[:n_a]) - statistics.mean(shuffled[n_a:])
        )
        if difference >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (iterations + 1)


def condition_ratings(record: dict[str, Any]) -> dict[str, dict[str, int]]:
    return {
        condition: record["version_ratings"][version]
        for version, condition in record["version_conditions"].items()
    }


def snapshot_files() -> list[Path]:
    return sorted(path for path in SNAPSHOT.rglob("*") if path.is_file())


def snapshot_digest_lines() -> list[str]:
    return [
        f"{sha256_file(path)}  {path.relative_to(SNAPSHOT).as_posix()}"
        for path in snapshot_files()
        if path.name != "SHA256SUMS.txt"
    ]


def validate_snapshot_hashes() -> None:
    manifest_path = SNAPSHOT / "SHA256SUMS.txt"
    expected = manifest_path.read_text(encoding="utf-8").splitlines()
    actual = snapshot_digest_lines()
    if expected != actual:
        raise AssertionError("Frozen source snapshot hash verification failed")


def build_snapshot() -> None:
    if SNAPSHOT.exists():
        validate_snapshot_hashes()
        return
    response_paths = sorted((LIVE / "responses").glob("*/deblinded.json"))
    if len(response_paths) != 48:
        raise AssertionError(f"Expected 48 completed responses, found {len(response_paths)}")
    records = [(path, load_json(path)) for path in response_paths]
    records.sort(key=lambda pair: pair[1]["slot_id"])
    SNAPSHOT.mkdir(parents=True)
    shutil.copyfile(BUNDLE, SNAPSHOT / "bundle.json")
    shutil.copyfile(SLOT_MANIFEST, SNAPSHOT / "slot_manifest.json")

    source_rows: list[dict[str, Any]] = []
    for index, (deblinded_path, record) in enumerate(records, start=1):
        participant = f"P{index:03d}"
        source_dir = deblinded_path.parent
        session_dir = LIVE / "sessions" / source_dir.name
        target_dir = SNAPSHOT / "responses" / participant
        target_dir.mkdir(parents=True)
        required = {
            "answers.json": source_dir / "answers.json",
            "deblinded.json": deblinded_path,
            "events.jsonl": source_dir / "events.jsonl",
            "record.json": session_dir / "record.json",
            "preference.json": session_dir / "preference.json",
        }
        hashes: dict[str, str] = {}
        for name, source in required.items():
            if not source.exists():
                raise AssertionError(f"Missing source file for {participant}: {name}")
            shutil.copyfile(source, target_dir / name)
            hashes[name] = sha256_file(source)
        source_rows.append(
            {
                "participant": participant,
                "slot_id": record["slot_id"],
                "hashes": hashes,
            }
        )

    reopen_rows: list[dict[str, Any]] = []
    reopen_path = LIVE / "reopen_audit.jsonl"
    if reopen_path.exists():
        for line in reopen_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            reopen_rows.append(
                {
                    "action": event["action"],
                    "slot_id": event["slot_id"],
                    "displaced_pid_present": bool(event["displaced_pid_present"]),
                    "reason_category": "confirmed Prolific return",
                    "at": event["at"],
                }
            )
    dump_json(SNAPSHOT / "source_index.json", source_rows)
    dump_json(SNAPSHOT / "recovery_audit_deidentified.json", reopen_rows)
    (SNAPSHOT / "SHA256SUMS.txt").write_text(
        "\n".join(snapshot_digest_lines()) + "\n",
        encoding="utf-8",
    )
    validate_snapshot_hashes()


def load_snapshot_records() -> list[dict[str, Any]]:
    validate_snapshot_hashes()
    records: list[dict[str, Any]] = []
    for path in sorted((SNAPSHOT / "responses").glob("P*/deblinded.json")):
        record = load_json(path)
        record["_participant"] = path.parent.name
        record["_response_dir"] = path.parent
        records.append(record)
    return sorted(records, key=lambda record: record["slot_id"])


def validate_records(records: list[dict[str, Any]]) -> list[str]:
    checks: list[str] = []
    manifest = load_json(SNAPSHOT / "slot_manifest.json")
    expected_slots = {slot["slot_id"]: slot for slot in manifest["slots"]}
    assert len(records) == 48
    assert len({record["_participant"] for record in records}) == 48
    assert len({record["slot_id"] for record in records}) == 48
    assert {record["slot_id"] for record in records} == set(expected_slots)
    checks.append("48 de-identified completions fill all 48 immutable slots exactly once.")

    for record in records:
        slot = expected_slots[record["slot_id"]]
        assert record["preview"] is False
        assert record["consent"] is True
        assert record["clip_id"] == slot["clip_id"]
        assert record["replicate_index"] == slot["replicate_index"]
        assert record["order_index"] == slot["order_index"]
        assert record["order"] == slot["order"]
        assert set(record["version_conditions"].values()) == set(CONDITIONS)
        presented_conditions = tuple(
            condition
            for version, condition in sorted(
                record["version_conditions"].items(),
                key=lambda item: int(item[0].split()[-1]),
            )
        )
        assert presented_conditions == tuple(record["order"])
        assert record["best_condition"] in CONDITIONS
        assert record["worst_condition"] in CONDITIONS
        assert record["best_condition"] != record["worst_condition"]
        assert record["compare_signed_g2"] in range(-3, 4)
        expected_left = "G2" if slot["g2_left"] else "MONO"
        assert record["compare_left_condition"] == expected_left
        expected_signed = (
            4 - record["compare_choice"]
            if expected_left == "G2"
            else record["compare_choice"] - 4
        )
        assert record["compare_signed_g2"] == expected_signed
        assert len(record["best_why"].strip()) >= 50
        assert len(record.get("disconnect_comment", "")) <= 2000

        ratings = condition_ratings(record)
        for condition in CONDITIONS:
            assert set(ratings[condition]) == set(METRICS)
            assert all(
                type(ratings[condition][metric]) is int
                and 1 <= ratings[condition][metric] <= 7
                for metric in METRICS
            )

        response_dir: Path = record["_response_dir"]
        answers = load_json(response_dir / "answers.json")
        preference = load_json(response_dir / "preference.json")
        session = load_json(response_dir / "record.json")
        for key in (
            "consent",
            "version_ratings",
            "best",
            "worst",
            "compare_choice",
            "best_why",
            "disconnect_comment",
            "attention_choice",
            "demographics",
        ):
            assert answers[key] == record[key]
        for key in (
            "best",
            "worst",
            "compare_choice",
            "best_why",
            "disconnect_comment",
        ):
            assert preference[key] == record[key]
        expected_attention = (
            int(record["attention_choice"]) == int(session["secret"]["attention_correct_index"])
        )
        assert bool(record["attention_passed"]) == expected_attention

    checks.append("All condition mappings, signed scores, ratings, locks, and attention grades reconcile.")
    assert Counter(record["clip_id"] for record in records) == Counter(
        {
            "aria_ea_loc2": 12,
            "aria_g2_play": 12,
            "neon_ps1_5": 12,
            "neon_ps1_6": 12,
        }
    )
    assert Counter(record["replicate_index"] for record in records) == Counter({0: 24, 1: 24})
    assert Counter(record["order_index"] for record in records) == Counter(
        {index: 8 for index in range(6)}
    )
    assert Counter(record["compare_left_condition"] for record in records) == Counter(
        {"G2": 24, "MONO": 24}
    )
    checks.append("Clip, replicate, order, position, and comparison orientation remain exactly balanced.")
    return checks


def event_summary(record: dict[str, Any]) -> dict[str, Any]:
    path: Path = record["_response_dir"] / "events.jsonl"
    events = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    timestamps = [
        dt.datetime.fromisoformat(event["t_server"])
        for event in events
        if event.get("t_server")
    ]
    submitted = dt.datetime.fromisoformat(record["submitted"])
    return {
        "event_count": len(events),
        "version_starts": sum(event.get("type") == "version_start" for event in events),
        "version_ends": sum(event.get("type") == "version_ended" for event in events),
        "version_ratings": sum(event.get("type") == "version_rated" for event in events),
        "preference_locks": sum(
            event.get("type") == "preference_locked" for event in events
        ),
        "pause_events": sum(event.get("type") == "pause" for event in events),
        "stall_events": sum(event.get("type") == "stalled" for event in events),
        "validation_blocked_events": sum(
            event.get("type") == "validation_blocked" for event in events
        ),
        "first_event_to_submit_seconds": (
            submitted - min(timestamps)
        ).total_seconds(),
        "playback_wall_seconds": [
            int(event["wall_ms"]) / 1000
            for event in events
            if event.get("type") == "version_ended"
            and event.get("wall_ms") is not None
        ],
    }


def condition_summary_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in METRICS:
        for condition in CONDITIONS:
            values = [condition_ratings(record)[condition][metric] for record in records]
            ci_low, ci_high = bootstrap_ci(
                values,
                statistics.mean,
                seed_key=f"condition-{condition}-{metric}",
            )
            rows.append(
                {
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "condition": condition,
                    "n": len(values),
                    "mean": round(statistics.mean(values), 3),
                    "sd": round(statistics.stdev(values), 3),
                    "median": statistics.median(values),
                    "q1": quantile(values, 0.25),
                    "q3": quantile(values, 0.75),
                    "mean_ci_low": round(ci_low, 3),
                    "mean_ci_high": round(ci_high, 3),
                }
            )
    return rows


def paired_result_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in METRICS:
        for left, right in PAIRS:
            differences = [
                condition_ratings(record)[left][metric]
                - condition_ratings(record)[right][metric]
                for record in records
            ]
            wins = sum(value > 0 for value in differences)
            ties = sum(value == 0 for value in differences)
            losses = sum(value < 0 for value in differences)
            wilcoxon = wilcoxon_signed_rank(differences)
            ci_low, ci_high = bootstrap_ci(
                differences,
                statistics.mean,
                seed_key=f"paired-{metric}-{left}-{right}",
            )
            direction = -1 if metric == "repetitiveness" else 1
            family = (
                "manipulation_check"
                if metric == "beyond_visible_content"
                else ("architecture" if (left, right) == ("G2", "MONO") else "whole_design")
            )
            rows.append(
                {
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "left": left,
                    "right": right,
                    "family": family,
                    "n": len(differences),
                    "left_higher": wins,
                    "tie": ties,
                    "right_higher": losses,
                    "mean_difference_raw": round(statistics.mean(differences), 3),
                    "mean_difference_desirability": round(
                        direction * statistics.mean(differences), 3
                    ),
                    "mean_diff_ci_low": round(ci_low, 3),
                    "mean_diff_ci_high": round(ci_high, 3),
                    "median_difference": statistics.median(differences),
                    "sign_test_p": exact_sign_p(wins, losses),
                    "wilcoxon_z": wilcoxon["z"],
                    "wilcoxon_p": wilcoxon["p_two_sided"],
                    "rank_biserial": wilcoxon["rank_biserial"],
                }
            )
    for family in ("architecture", "whole_design", "manipulation_check"):
        family_rows = [row for row in rows if row["family"] == family]
        adjusted = holm_adjust([float(row["wilcoxon_p"]) for row in family_rows])
        for row, value in zip(family_rows, adjusted):
            row["wilcoxon_p_holm"] = value
    return rows


def friedman_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in METRICS:
        matrix = [
            [condition_ratings(record)[condition][metric] for condition in CONDITIONS]
            for record in records
        ]
        result = friedman_test(matrix)
        rows.append(
            {
                "metric": metric,
                "metric_label": METRIC_LABELS[metric],
                "family": (
                    "manipulation_check"
                    if metric == "beyond_visible_content"
                    else "quality"
                ),
                **result,
            }
        )
    quality_rows = [row for row in rows if row["family"] == "quality"]
    for row, value in zip(
        quality_rows,
        holm_adjust([float(row["p"]) for row in quality_rows]),
    ):
        row["p_holm"] = value
    for row in rows:
        if row["family"] == "manipulation_check":
            row["p_holm"] = row["p"]
    return rows


def primary_summary(
    records: list[dict[str, Any]],
    *,
    attention_only: bool = False,
) -> dict[str, Any]:
    subset = [
        record
        for record in records
        if not attention_only or bool(record["attention_passed"])
    ]
    values = [int(record["compare_signed_g2"]) for record in subset]
    wins = sum(value > 0 for value in values)
    ties = sum(value == 0 for value in values)
    losses = sum(value < 0 for value in values)
    wilcoxon = wilcoxon_signed_rank(values)
    ci_low, ci_high = bootstrap_ci(
        values,
        statistics.mean,
        seed_key=f"primary-attention-{attention_only}",
    )
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values),
        "median": statistics.median(values),
        "q1": quantile(values, 0.25),
        "q3": quantile(values, 0.75),
        "mean_ci_low": ci_low,
        "mean_ci_high": ci_high,
        "g2_preferred": wins,
        "no_preference": ties,
        "mono_preferred": losses,
        "g2_share_all": wins / len(values),
        "g2_share_decisive": wins / (wins + losses),
        "probability_of_superiority": (wins + 0.5 * ties) / len(values),
        "sign_test_p": exact_sign_p(wins, losses),
        **wilcoxon,
    }


def subgroup_primary_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    dimensions: dict[str, Callable[[dict[str, Any]], str]] = {
        "clip": lambda record: record["clip_id"],
        "replicate": lambda record: f"r{record['replicate_index']}",
        "order": lambda record: f"o{record['order_index'] + 1}",
        "comparison_orientation": lambda record: (
            "G2 left" if record["compare_left_condition"] == "G2" else "G2 right"
        ),
        "relative_presentation": lambda record: (
            "G2 after MONO"
            if record["order"].index("G2") > record["order"].index("MONO")
            else "G2 before MONO"
        ),
    }
    rows: list[dict[str, Any]] = []
    for dimension, getter in dimensions.items():
        grouped: dict[str, list[int]] = defaultdict(list)
        for record in records:
            grouped[getter(record)].append(int(record["compare_signed_g2"]))
        for level, values in sorted(grouped.items()):
            rows.append(
                {
                    "dimension": dimension,
                    "level": level,
                    "n": len(values),
                    "mean": round(statistics.mean(values), 3),
                    "median": statistics.median(values),
                    "g2_preferred": sum(value > 0 for value in values),
                    "tie": sum(value == 0 for value in values),
                    "mono_preferred": sum(value < 0 for value in values),
                }
            )
    return rows


def qualitative_theme_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for theme, patterns in THEMES.items():
        compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
        why_participants: set[str] = set()
        disconnect_participants: set[str] = set()
        all_participants: set[str] = set()
        by_best = Counter()
        for record in records:
            participant = record["_participant"]
            why = record["best_why"]
            disconnect = record.get("disconnect_comment", "")
            why_hit = any(pattern.search(why) for pattern in compiled)
            disconnect_hit = any(pattern.search(disconnect) for pattern in compiled)
            if why_hit:
                why_participants.add(participant)
                by_best[record["best_condition"]] += 1
            if disconnect_hit:
                disconnect_participants.add(participant)
            if why_hit or disconnect_hit:
                all_participants.add(participant)
        rows.append(
            {
                "theme": theme,
                "participants_any_text": len(all_participants),
                "participants_best_why": len(why_participants),
                "participants_optional_comment": len(disconnect_participants),
                "best_reason_g2": by_best["G2"],
                "best_reason_mono": by_best["MONO"],
                "best_reason_factual": by_best["FACTUAL"],
                "method": "transparent keyword-assisted multiple coding; descriptive only",
            }
        )
    return rows


def aggregate_prolific_export() -> dict[str, Any] | None:
    if not PROLIFIC_EXPORT.exists():
        return None
    with PROLIFIC_EXPORT.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    status_counts = Counter((row.get("Status") or "").strip() for row in rows)
    return {
        "source_note": "Pre-recovery Prolific export; excludes the final two replacements.",
        "rows": len(rows),
        "status_counts": dict(status_counts),
        "completion_code_count": sum(
            (row.get("Completion code") or "").strip() == "[redacted-code]"
            for row in rows
        ),
    }


def build_outputs() -> dict[str, Any]:
    if DERIVED.exists():
        raise FileExistsError(
            f"{DERIVED} already exists; use --verify to check the frozen analysis."
        )
    build_snapshot()
    records = load_snapshot_records()
    validation_checks = validate_records(records)
    recovery = load_json(SNAPSHOT / "recovery_audit_deidentified.json")
    replacement_slots = {event["slot_id"] for event in recovery}

    participant_rows: list[dict[str, Any]] = []
    rating_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    for record in records:
        participant = record["_participant"]
        ratings = condition_ratings(record)
        timing = event_summary(record)
        timing_rows.append(
            {
                "participant": participant,
                "slot_id": record["slot_id"],
                "completed": True,
                "replacement": record["slot_id"] in replacement_slots,
                **{key: value for key, value in timing.items() if key != "playback_wall_seconds"},
                "playback_wall_seconds": "|".join(
                    f"{value:.3f}" for value in timing["playback_wall_seconds"]
                ),
            }
        )
        participant_rows.append(
            {
                "participant": participant,
                "slot_id": record["slot_id"],
                "clip_id": record["clip_id"],
                "replicate_index": record["replicate_index"],
                "order_index": record["order_index"] + 1,
                "order": "→".join(record["order"]),
                "g2_position": record["order"].index("G2") + 1,
                "mono_position": record["order"].index("MONO") + 1,
                "factual_position": record["order"].index("FACTUAL") + 1,
                "compare_left_condition": record["compare_left_condition"],
                "compare_signed_g2": record["compare_signed_g2"],
                "best_condition": record["best_condition"],
                "worst_condition": record["worst_condition"],
                "best_position": record["order"].index(record["best_condition"]) + 1,
                "worst_position": record["order"].index(record["worst_condition"]) + 1,
                "attention_passed": bool(record["attention_passed"]),
                "replacement": record["slot_id"] in replacement_slots,
                "age": record["demographics"]["age"],
                "gender": record["demographics"]["gender"],
                "ai_familiarity": record["demographics"]["ai_familiarity"],
                "commute": record["demographics"]["commute"],
                "first_event_to_submit_seconds": timing["first_event_to_submit_seconds"],
            }
        )
        for condition in CONDITIONS:
            for metric in METRICS:
                rating_rows.append(
                    {
                        "participant": participant,
                        "clip_id": record["clip_id"],
                        "replicate_index": record["replicate_index"],
                        "order_index": record["order_index"] + 1,
                        "position": record["order"].index(condition) + 1,
                        "condition": condition,
                        "metric": metric,
                        "metric_label": METRIC_LABELS[metric],
                        "rating": ratings[condition][metric],
                        "attention_passed": bool(record["attention_passed"]),
                    }
                )

    condition_rows = condition_summary_rows(records)
    paired_rows = paired_result_rows(records)
    friedman_result_rows = friedman_rows(records)
    subgroup_rows = subgroup_primary_rows(records)
    theme_rows = qualitative_theme_rows(records)

    primary = primary_summary(records)
    primary_attention = primary_summary(records, attention_only=True)
    primary_distribution = Counter(
        int(record["compare_signed_g2"]) for record in records
    )
    primary_distribution_rows = [
        {
            "score": score,
            "meaning": (
                "Strongly prefer MONO"
                if score == -3
                else "Prefer MONO"
                if score == -2
                else "Slightly prefer MONO"
                if score == -1
                else "No preference"
                if score == 0
                else "Slightly prefer G2"
                if score == 1
                else "Prefer G2"
                if score == 2
                else "Strongly prefer G2"
            ),
            "count": primary_distribution[score],
            "share": primary_distribution[score] / len(records),
        }
        for score in range(-3, 4)
    ]

    best_counts = Counter(record["best_condition"] for record in records)
    worst_counts = Counter(record["worst_condition"] for record in records)
    preference_rows = [
        {
            "condition": condition,
            "best_count": best_counts[condition],
            "best_share": best_counts[condition] / len(records),
            "worst_count": worst_counts[condition],
            "worst_share": worst_counts[condition] / len(records),
        }
        for condition in CONDITIONS
    ]
    best_positions = Counter(
        record["order"].index(record["best_condition"]) + 1 for record in records
    )
    worst_positions = Counter(
        record["order"].index(record["worst_condition"]) + 1 for record in records
    )
    position_rows = [
        {
            "position": position,
            "best_count": best_positions[position],
            "worst_count": worst_positions[position],
        }
        for position in (1, 2, 3)
    ]

    def chi_square_uniform(counts: Sequence[int]) -> dict[str, float]:
        expected = sum(counts) / len(counts)
        q = sum((count - expected) ** 2 / expected for count in counts)
        return {"chi_square": q, "df": 2.0, "p": math.exp(-q / 2)}

    relative_after = [
        int(record["compare_signed_g2"])
        for record in records
        if record["order"].index("G2") > record["order"].index("MONO")
    ]
    relative_before = [
        int(record["compare_signed_g2"])
        for record in records
        if record["order"].index("G2") < record["order"].index("MONO")
    ]
    timing_values = [
        float(row["first_event_to_submit_seconds"]) for row in timing_rows
    ]
    attention_pass_n = sum(bool(record["attention_passed"]) for record in records)
    validation_blocked_n = sum(
        int(row["validation_blocked_events"]) for row in timing_rows
    )

    demographics = {
        "age": dict(Counter(record["demographics"]["age"] for record in records)),
        "gender": dict(Counter(record["demographics"]["gender"] for record in records)),
        "ai_familiarity": dict(
            Counter(str(record["demographics"]["ai_familiarity"]) for record in records)
        ),
        "commute": dict(
            Counter(record["demographics"]["commute"] for record in records)
        ),
    }

    summary = {
        "analysis_kind": "confirmatory primary endpoint with secondary/exploratory analyses",
        "study": "study1-full-n48-v1",
        "completed_n": len(records),
        "local_started_sessions": len(list((LIVE / "sessions").glob("*/record.json"))),
        "local_incomplete_sessions": len(list((LIVE / "sessions").glob("*/record.json")))
        - len(records),
        "local_completion_rate": len(records)
        / len(list((LIVE / "sessions").glob("*/record.json"))),
        "replacement_completions": len(replacement_slots),
        "validation_checks": validation_checks,
        "primary_endpoint": {
            "definition": "Signed seven-point G2-versus-MONO preference; positive favors G2.",
            "all_completers": primary,
            "attention_pass_only": primary_attention,
        },
        "attention": {
            "pass_n": attention_pass_n,
            "fail_n": len(records) - attention_pass_n,
            "pass_rate": attention_pass_n / len(records),
            "handling": "All completed responses are primary; pass-only is sensitivity.",
        },
        "overall_preference": {
            "best_counts": dict(best_counts),
            "worst_counts": dict(worst_counts),
            "best_uniform_test": chi_square_uniform(
                [best_counts[condition] for condition in CONDITIONS]
            ),
            "worst_uniform_test": chi_square_uniform(
                [worst_counts[condition] for condition in CONDITIONS]
            ),
        },
        "presentation_position": {
            "best_counts": {str(k): best_positions[k] for k in (1, 2, 3)},
            "worst_counts": {str(k): worst_positions[k] for k in (1, 2, 3)},
            "best_uniform_test": chi_square_uniform(
                [best_positions[position] for position in (1, 2, 3)]
            ),
            "worst_uniform_test": chi_square_uniform(
                [worst_positions[position] for position in (1, 2, 3)]
            ),
            "g2_after_mono_mean": statistics.mean(relative_after),
            "g2_before_mono_mean": statistics.mean(relative_before),
            "difference_after_minus_before": statistics.mean(relative_after)
            - statistics.mean(relative_before),
            "permutation_p": two_group_permutation_p(
                relative_after,
                relative_before,
                seed_key="g2-after-before",
            ),
            "interpretation": "Exploratory carryover diagnostic; counterbalancing protects the overall condition contrast but not individual preference noise.",
        },
        "timing_and_telemetry": {
            "first_playback_event_to_submit_seconds": {
                "mean": statistics.mean(timing_values),
                "median": statistics.median(timing_values),
                "q1": quantile(timing_values, 0.25),
                "q3": quantile(timing_values, 0.75),
                "min": min(timing_values),
                "max": max(timing_values),
            },
            "validation_blocked_events": validation_blocked_n,
            "participants_with_validation_block": sum(
                int(row["validation_blocked_events"]) > 0 for row in timing_rows
            ),
            "participants_with_pause": sum(
                int(row["pause_events"]) > 0 for row in timing_rows
            ),
            "participants_with_stall_event": sum(
                int(row["stall_events"]) > 0 for row in timing_rows
            ),
        },
        "demographics": demographics,
        "prolific_pre_recovery_export": aggregate_prolific_export(),
        "analysis_policy": {
            "quality_composite_computed": False,
            "beyond_visible_content_role": "manipulation check only",
            "primary_inference": "two-sided Wilcoxon signed-rank plus exact sign test and bootstrap mean CI",
            "secondary_inference": "Friedman omnibus and paired Wilcoxon tests; Holm families documented in paired_results.csv",
            "post_hoc_diagnostics": "clip, replicate, order, presentation position, comparison orientation, text themes",
        },
    }

    write_csv(
        DERIVED / "participants.csv",
        participant_rows,
        list(participant_rows[0]),
    )
    write_csv(DERIVED / "ratings_long.csv", rating_rows, list(rating_rows[0]))
    write_csv(
        DERIVED / "condition_summary.csv",
        condition_rows,
        list(condition_rows[0]),
    )
    write_csv(
        DERIVED / "paired_results.csv",
        paired_rows,
        list(paired_rows[0]),
    )
    write_csv(
        DERIVED / "friedman_results.csv",
        friedman_result_rows,
        list(friedman_result_rows[0]),
    )
    write_csv(
        DERIVED / "primary_distribution.csv",
        primary_distribution_rows,
        list(primary_distribution_rows[0]),
    )
    write_csv(
        DERIVED / "preference_counts.csv",
        preference_rows,
        list(preference_rows[0]),
    )
    write_csv(
        DERIVED / "presentation_position.csv",
        position_rows,
        list(position_rows[0]),
    )
    write_csv(
        DERIVED / "primary_subgroups.csv",
        subgroup_rows,
        list(subgroup_rows[0]),
    )
    write_csv(DERIVED / "timing.csv", timing_rows, list(timing_rows[0]))
    write_csv(
        DERIVED / "qualitative_themes.csv",
        theme_rows,
        list(theme_rows[0]),
    )
    dump_json(DERIVED / "analysis_summary.json", summary)
    return summary


def verify_outputs() -> dict[str, Any]:
    validate_snapshot_hashes()
    records = load_snapshot_records()
    validate_records(records)
    summary = load_json(DERIVED / "analysis_summary.json")
    if summary["completed_n"] != 48:
        raise AssertionError("Frozen analysis summary does not contain N=48")
    if len(list(csv.DictReader((DERIVED / "participants.csv").open()))) != 48:
        raise AssertionError("Participant table row count mismatch")
    if len(list(csv.DictReader((DERIVED / "ratings_long.csv").open()))) != 48 * 3 * 9:
        raise AssertionError("Ratings-long row count mismatch")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    summary = build_outputs() if args.build else verify_outputs()
    primary = summary["primary_endpoint"]["all_completers"]
    print(
        "verified",
        summary["completed_n"],
        "completions; primary mean",
        f"{primary['mean']:.3f}",
        "G2/MONO/tie",
        f"{primary['g2_preferred']}/{primary['mono_preferred']}/{primary['no_preference']}",
    )


if __name__ == "__main__":
    main()
