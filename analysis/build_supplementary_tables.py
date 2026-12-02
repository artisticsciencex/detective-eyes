#!/usr/bin/env python3
"""Build supplementary de-identified tables for the combined paper analysis.

The script never reads or writes Prolific participant identifiers.  It writes
free-text and audio-location metadata only to the restricted_qualitative
directory; raw recordings, camera video, and sampled frames remain in place.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PART1_SNAPSHOT = (
    PROJECT
    / "artifacts/study1_full/n48-v1/final_analysis_20260726/source_snapshot/responses"
)
PART2_ROOTS = (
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


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o600)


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


def part2_sessions() -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []
    for cohort, root in PART2_ROOTS:
        for session_dir in sorted((root / "sessions").iterdir()):
            completion_path = session_dir / "completion.json"
            survey_path = session_dir / "survey.json"
            session_path = session_dir / "session.json"
            if not (completion_path.exists() and survey_path.exists() and session_path.exists()):
                continue
            if not completion_is_valid(read_json(completion_path)):
                continue
            survey = read_json(survey_path)
            session = read_json(session_path)
            sessions.append(
                {
                    "cohort": cohort,
                    "completed_at": session.get("completed_at") or "",
                    "root": root,
                    "session_dir": session_dir,
                    "survey": survey,
                }
            )
    sessions.sort(key=lambda row: (row["cohort"], row["completed_at"]))
    assert len(sessions) == 20
    return sessions


def build_part1_comments() -> None:
    rows: list[dict[str, Any]] = []
    for participant_dir in sorted(PART1_SNAPSHOT.iterdir()):
        if not participant_dir.is_dir():
            continue
        answers = read_json(participant_dir / "answers.json")
        deblinded = read_json(participant_dir / "deblinded.json")
        rows.append(
            {
                "participant": participant_dir.name,
                "best_condition": deblinded.get("best_condition", ""),
                "worst_condition": deblinded.get("worst_condition", ""),
                "best_why": answers.get("best_why", ""),
                "disconnect_comment": answers.get("disconnect_comment", ""),
            }
        )
    assert len(rows) == 48
    write_csv(
        HERE / "restricted_qualitative/part1_comments_deidentified.csv",
        rows,
        [
            "participant",
            "best_condition",
            "worst_condition",
            "best_why",
            "disconnect_comment",
        ],
    )


def build_part2_tables() -> None:
    with (HERE / "part2/participants.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        participants = list(csv.DictReader(handle))
    sessions = part2_sessions()
    assert len(participants) == len(sessions) == 20

    rating_rows: list[dict[str, Any]] = []
    feedback_rows: list[dict[str, Any]] = []
    audio_rows: list[dict[str, Any]] = []
    for participant, source in zip(participants, sessions):
        assert participant["cohort"] == source["cohort"]
        code = participant["participant_code"]
        survey = source["survey"]
        ratings = survey.get("ratings", {})
        assert set(ratings) == set(ITEMS)
        for item, wording in ITEMS.items():
            rating_rows.append(
                {
                    "participant_code": code,
                    "cohort": source["cohort"],
                    "saved_pace": participant["saved_pace"],
                    "item": item,
                    "wording": wording,
                    "rating": int(ratings[item]),
                }
            )

        open_text = str(survey.get("open_text") or "")
        feedback_rows.append(
            {
                "participant_code": code,
                "cohort": source["cohort"],
                "feedback_method": survey.get("open_method", ""),
                "open_text": open_text,
            }
        )

        audio_ref = survey.get("audio_ref")
        if audio_ref:
            audio_path = source["session_dir"] / str(audio_ref)
            assert audio_path.is_file()
            audio_rows.append(
                {
                    "participant_code": code,
                    "cohort": source["cohort"],
                    "bytes": audio_path.stat().st_size,
                    "sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                    "source_path": str(audio_path.relative_to(PROJECT)),
                    "transcription_status": "not_transcribed",
                }
            )

    assert len(rating_rows) == 160
    assert len(feedback_rows) == 20
    assert len(audio_rows) == 5
    write_csv(
        HERE / "part2/ratings_long.csv",
        rating_rows,
        ["participant_code", "cohort", "saved_pace", "item", "wording", "rating"],
    )
    write_csv(
        HERE / "restricted_qualitative/part2_feedback_deidentified.csv",
        feedback_rows,
        ["participant_code", "cohort", "feedback_method", "open_text"],
    )
    write_csv(
        HERE / "restricted_qualitative/part2_audio_index.csv",
        audio_rows,
        [
            "participant_code",
            "cohort",
            "bytes",
            "sha256",
            "source_path",
            "transcription_status",
        ],
    )


def main() -> None:
    build_part1_comments()
    build_part2_tables()


if __name__ == "__main__":
    main()
