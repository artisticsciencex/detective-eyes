#!/usr/bin/env python3
"""De-identified descriptive analysis for the 20 completed Part II sessions.

The script reads the three authoritative field roots, includes only sessions
with a passing ``completion.json``, and never writes recruitment identifiers,
raw feedback, camera frames, or recordings into the derived outputs.
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


PROJECT = Path(__file__).resolve().parents[4]
OUTPUT = Path(__file__).resolve().parent
ROOTS = (
    ("initial_6", PROJECT / "runs/part2_prolific_softlaunch_n6_v3"),
    ("continuation_6", PROJECT / "runs/part2_prolific_continuation_n6_v2"),
    ("final_8", PROJECT / "runs/part2_prolific_final_n8_v1"),
)

ITEMS = {
    "q1": "Enjoyed exploring with the narration",
    "q2": "Narration made surroundings more interesting",
    "q3": "Noticed normally overlooked details",
    "q4": "Developing story felt coherent",
    "q5": "Narration stayed meaningfully connected to surroundings",
    "q6": "Camera direction meaningfully influenced the story",
    "q7": "Could comfortably look around and read at saved pace",
    "q8": "Would like to try the system in another place",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def elapsed_seconds(start: str | None, end: str | None) -> float | None:
    start_dt = parse_time(start)
    end_dt = parse_time(end)
    if start_dt is None or end_dt is None:
        return None
    return (end_dt - start_dt).total_seconds()


def percentile(values: Iterable[float], probability: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def rounded(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def bootstrap_mean_ci(
    values: list[float], *, seed: int, repetitions: int = 20_000
) -> tuple[float, float]:
    generator = random.Random(seed)
    sample_size = len(values)
    estimates = []
    for _ in range(repetitions):
        estimates.append(
            sum(values[generator.randrange(sample_size)] for _ in range(sample_size))
            / sample_size
        )
    return (
        float(percentile(estimates, 0.025)),
        float(percentile(estimates, 0.975)),
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def completion_is_valid(completion: dict[str, Any]) -> bool:
    checks = completion.get("checks", {})
    return bool(
        checks.get("complete")
        and checks.get("survey_present")
        and checks.get("replay_manifest_present")
        and checks.get("recording_present")
        and checks.get("recording_verified")
        and checks.get("formal_updates_complete")
        and checks.get("not_withdrawn")
        and checks.get("formal_updates_displayed")
        == checks.get("formal_updates_required")
        == 15
    )


def identity_records(root: Path) -> list[dict[str, Any]]:
    return [
        read_json(path)
        for path in sorted((root / "identities").glob("*.json"))
        if path.name != "salt.json"
    ]


def main() -> None:
    participants: list[dict[str, Any]] = []
    completed_identity_keys: list[tuple[str, str]] = []
    structural_failures: list[str] = []

    for cohort, root in ROOTS:
        identity_by_session = {
            record.get("internal_session"): record
            for record in identity_records(root)
            if record.get("internal_session")
        }
        for session_dir in sorted((root / "sessions").iterdir()):
            completion_path = session_dir / "completion.json"
            if not completion_path.exists():
                continue
            completion = read_json(completion_path)
            if not completion_is_valid(completion):
                structural_failures.append(f"{cohort}:{session_dir.name}")
                continue

            survey = read_json(session_dir / "survey.json")
            session = read_json(session_dir / "session.json")
            timing = read_jsonl(session_dir / "timing.jsonl")
            events = read_jsonl(session_dir / "events.jsonl")

            ratings = survey.get("ratings", {})
            if set(ratings) != set(ITEMS) or any(
                not isinstance(ratings[item], int) or not 1 <= ratings[item] <= 7
                for item in ITEMS
            ):
                structural_failures.append(f"{cohort}:{session_dir.name}:ratings")
                continue

            identity = identity_by_session.get(session_dir.name)
            if identity is None:
                structural_failures.append(f"{cohort}:{session_dir.name}:identity")
                continue
            completed_identity_keys.append(
                (
                    str(identity.get("prolific_pid", "")),
                    str(identity.get("prolific_session_id", "")),
                )
            )

            main_ticks = [record for record in timing if record.get("kind") == "main_tick"]
            main_displays = sorted(
                (
                    event
                    for event in events
                    if event.get("type") == "main_display"
                    and isinstance(event.get("t_display"), (int, float))
                ),
                key=lambda event: event["round"],
            )
            display_intervals = [
                (current["t_display"] - previous["t_display"]) / 1000
                for previous, current in zip(main_displays, main_displays[1:])
            ]
            server_latencies = [
                float(record["server_ms"]) / 1000
                for record in main_ticks
                if isinstance(record.get("server_ms"), (int, float))
            ]
            event_counts = Counter(str(event.get("type")) for event in events)

            audio_ref = survey.get("audio_ref")
            audio_path = session_dir / str(audio_ref) if audio_ref else None
            open_text = survey.get("open_text") or ""
            participants.append(
                {
                    "cohort": cohort,
                    "completed_at": session.get("completed_at"),
                    **{item: int(ratings[item]) for item in ITEMS},
                    "saved_pace": session.get("saved_pace_label"),
                    "saved_interval_s": rounded(
                        float(session.get("saved_pace_interval_ms", 0)) / 1000, 1
                    ),
                    "calibration_updates": int(session.get("calibration_update_count", 0)),
                    "main_updates": int(session.get("main_update_count", 0)),
                    "main_duration_s": rounded(
                        float(session.get("actual_main_duration_ms", 0)) / 1000, 3
                    ),
                    "first_passage_latency_s": rounded(
                        float(session.get("begin_to_passage1_server_ms", 0)) / 1000, 3
                    ),
                    "generation_latency_median_s": rounded(
                        statistics.median(server_latencies) if server_latencies else None, 3
                    ),
                    "display_interval_median_s": rounded(
                        statistics.median(display_intervals) if display_intervals else None, 3
                    ),
                    "total_task_duration_s": rounded(
                        elapsed_seconds(session.get("created"), session.get("completed_at")), 3
                    ),
                    "survey_duration_s": rounded(
                        elapsed_seconds(
                            session.get("survey_started_at"), session.get("completed_at")
                        ),
                        3,
                    ),
                    "pace_changes": event_counts.get("pace_change", 0),
                    "unusable_input_events": sum(
                        count for name, count in event_counts.items() if "unusable" in name
                    ),
                    "feedback_method": survey.get("open_method"),
                    "typed_feedback_length": len(open_text.strip()),
                    "audio_present": bool(audio_path and audio_path.exists()),
                    "audio_bytes": audio_path.stat().st_size
                    if audio_path and audio_path.exists()
                    else 0,
                }
            )

    participants.sort(key=lambda row: (row["cohort"], row["completed_at"] or ""))
    for index, participant in enumerate(participants, start=1):
        participant["participant_code"] = f"P{index:02d}"
        participant.pop("completed_at", None)

    participant_fields = [
        "participant_code",
        "cohort",
        *ITEMS,
        "saved_pace",
        "saved_interval_s",
        "calibration_updates",
        "main_updates",
        "main_duration_s",
        "first_passage_latency_s",
        "generation_latency_median_s",
        "display_interval_median_s",
        "total_task_duration_s",
        "survey_duration_s",
        "pace_changes",
        "unusable_input_events",
        "feedback_method",
        "typed_feedback_length",
        "audio_present",
        "audio_bytes",
    ]
    write_csv(OUTPUT / "participants_deidentified.csv", participants, participant_fields)

    rating_rows: list[dict[str, Any]] = []
    for seed, (item, wording) in enumerate(ITEMS.items(), start=1):
        values = [float(row[item]) for row in participants]
        ci_low, ci_high = bootstrap_mean_ci(values, seed=20260804 + seed)
        rating_rows.append(
            {
                "item": item,
                "wording": wording,
                "n": len(values),
                "mean": rounded(statistics.mean(values)),
                "sd": rounded(statistics.stdev(values)),
                "median": rounded(statistics.median(values), 1),
                "q1": rounded(percentile(values, 0.25), 1),
                "q3": rounded(percentile(values, 0.75), 1),
                "agreement_n": sum(value >= 5 for value in values),
                "agreement_rate": rounded(sum(value >= 5 for value in values) / len(values), 3),
                "mean_ci95_low": rounded(ci_low),
                "mean_ci95_high": rounded(ci_high),
            }
        )
    write_csv(
        OUTPUT / "ratings_summary.csv",
        rating_rows,
        [
            "item",
            "wording",
            "n",
            "mean",
            "sd",
            "median",
            "q1",
            "q3",
            "agreement_n",
            "agreement_rate",
            "mean_ci95_low",
            "mean_ci95_high",
        ],
    )

    pace_rows: list[dict[str, Any]] = []
    for pace in ("Faster", "Balanced", "Slower"):
        subset = [row for row in participants if row["saved_pace"] == pace]
        if not subset:
            continue
        pace_rows.append(
            {
                "pace": pace,
                "n": len(subset),
                "share": rounded(len(subset) / len(participants), 3),
                "interval_s": subset[0]["saved_interval_s"],
                "main_duration_mean_s": rounded(
                    statistics.mean(float(row["main_duration_s"]) for row in subset), 1
                ),
                "main_duration_median_s": rounded(
                    statistics.median(float(row["main_duration_s"]) for row in subset), 1
                ),
                "display_interval_median_s": rounded(
                    statistics.median(
                        float(row["display_interval_median_s"]) for row in subset
                    ),
                    2,
                ),
                "q1_enjoyment_mean": rounded(
                    statistics.mean(float(row["q1"]) for row in subset)
                ),
                "q4_coherence_mean": rounded(
                    statistics.mean(float(row["q4"]) for row in subset)
                ),
                "q7_pace_comfort_mean": rounded(
                    statistics.mean(float(row["q7"]) for row in subset)
                ),
            }
        )
    write_csv(
        OUTPUT / "pace_summary.csv",
        pace_rows,
        [
            "pace",
            "n",
            "share",
            "interval_s",
            "main_duration_mean_s",
            "main_duration_median_s",
            "display_interval_median_s",
            "q1_enjoyment_mean",
            "q4_coherence_mean",
            "q7_pace_comfort_mean",
        ],
    )

    cohort_rows: list[dict[str, Any]] = []
    for cohort, _ in ROOTS:
        subset = [row for row in participants if row["cohort"] == cohort]
        cohort_rows.append(
            {
                "cohort": cohort,
                "n": len(subset),
                "q1_enjoyment_mean": rounded(
                    statistics.mean(float(row["q1"]) for row in subset)
                ),
                "q4_coherence_mean": rounded(
                    statistics.mean(float(row["q4"]) for row in subset)
                ),
                "q5_connection_mean": rounded(
                    statistics.mean(float(row["q5"]) for row in subset)
                ),
                "q7_pace_comfort_mean": rounded(
                    statistics.mean(float(row["q7"]) for row in subset)
                ),
                "main_duration_mean_s": rounded(
                    statistics.mean(float(row["main_duration_s"]) for row in subset), 1
                ),
            }
        )
    write_csv(
        OUTPUT / "cohort_summary.csv",
        cohort_rows,
        [
            "cohort",
            "n",
            "q1_enjoyment_mean",
            "q4_coherence_mean",
            "q5_connection_mean",
            "q7_pace_comfort_mean",
            "main_duration_mean_s",
        ],
    )

    feedback_counts = Counter(row["feedback_method"] for row in participants)
    quality = {
        "included_completed_sessions": len(participants),
        "expected_completed_sessions": 20,
        "completed_by_cohort": dict(Counter(row["cohort"] for row in participants)),
        "structural_failures": structural_failures,
        "unique_prolific_pids": len({key[0] for key in completed_identity_keys}),
        "unique_prolific_submission_ids": len({key[1] for key in completed_identity_keys}),
        "duplicate_prolific_pids": len(completed_identity_keys)
        - len({key[0] for key in completed_identity_keys}),
        "duplicate_prolific_submission_ids": len(completed_identity_keys)
        - len({key[1] for key in completed_identity_keys}),
        "all_have_15_updates": all(row["main_updates"] == 15 for row in participants),
        "all_have_complete_ratings": all(
            all(isinstance(row[item], int) and 1 <= row[item] <= 7 for item in ITEMS)
            for row in participants
        ),
        "feedback_methods": dict(feedback_counts),
        "nonempty_typed_feedback": sum(
            row["feedback_method"] == "typed" and row["typed_feedback_length"] > 5
            for row in participants
        ),
        "nonempty_audio_feedback": sum(
            row["feedback_method"] == "recorded"
            and row["audio_present"]
            and row["audio_bytes"] > 0
            for row in participants
        ),
        "raw_identifiers_written_to_derived_outputs": False,
    }
    (OUTPUT / "data_quality.json").write_text(
        json.dumps(quality, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    summary = {
        "n": len(participants),
        "ratings": {row["item"]: row for row in rating_rows},
        "pace": pace_rows,
        "cohorts": cohort_rows,
        "timing": {
            "main_duration_mean_s": rounded(
                statistics.mean(float(row["main_duration_s"]) for row in participants), 1
            ),
            "main_duration_median_s": rounded(
                statistics.median(float(row["main_duration_s"]) for row in participants), 1
            ),
            "first_passage_latency_median_s": rounded(
                statistics.median(
                    float(row["first_passage_latency_s"]) for row in participants
                ),
                2,
            ),
            "generation_latency_median_s": rounded(
                statistics.median(
                    float(row["generation_latency_median_s"]) for row in participants
                ),
                2,
            ),
            "total_task_duration_median_s": rounded(
                statistics.median(
                    float(row["total_task_duration_s"]) for row in participants
                ),
                1,
            ),
            "survey_duration_median_s": rounded(
                statistics.median(float(row["survey_duration_s"]) for row in participants),
                1,
            ),
        },
        "interaction": {
            "calibration_updates_median": rounded(
                statistics.median(row["calibration_updates"] for row in participants), 1
            ),
            "pace_changes_median": rounded(
                statistics.median(row["pace_changes"] for row in participants), 1
            ),
            "participants_with_unusable_input_events": sum(
                row["unusable_input_events"] > 0 for row in participants
            ),
        },
        "feedback": {
            "methods": dict(feedback_counts),
            "nonempty_typed": quality["nonempty_typed_feedback"],
            "nonempty_audio": quality["nonempty_audio_feedback"],
        },
        "quality": quality,
    }
    (OUTPUT / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
