#!/usr/bin/env python3
"""Locally transcribe the five indexed Part II voice responses.

The source recordings remain in their protected run roots. This script writes
only de-identified transcripts and timing/confidence diagnostics into the
restricted qualitative directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
INDEX = HERE / "restricted_qualitative/part2_audio_index.csv"
OUT = HERE / "restricted_qualitative/part2_audio_transcripts_deidentified.csv"
DIAGNOSTICS = HERE / "restricted_qualitative/part2_audio_transcription_diagnostics.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/whisper_models"))
    args = parser.parse_args()

    from faster_whisper import WhisperModel

    model = WhisperModel(
        args.model,
        device="cpu",
        compute_type="int8",
        download_root=str(args.model_dir),
    )

    with INDEX.open(newline="", encoding="utf-8") as handle:
        indexed = list(csv.DictReader(handle))

    transcripts: list[dict[str, str]] = []
    diagnostics: list[dict[str, Any]] = []
    for row in indexed:
        source = PROJECT / row["source_path"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise RuntimeError(f"Hash mismatch for {row['participant_code']}")

        segments_iter, info = model.transcribe(
            str(source),
            language="en",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=True,
            word_timestamps=True,
        )
        segments = list(segments_iter)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        words = [word for segment in segments for word in (segment.words or [])]
        avg_probability = (
            sum(float(word.probability) for word in words) / len(words) if words else None
        )
        transcripts.append(
            {
                "participant_code": row["participant_code"],
                "cohort": row["cohort"],
                "transcript": text,
                "review_status": "machine_transcript_requires_human_check",
            }
        )
        diagnostics.append(
            {
                "participant_code": row["participant_code"],
                "source_sha256": digest,
                "model": args.model,
                "detected_language": info.language,
                "language_probability": info.language_probability,
                "duration_seconds": info.duration,
                "speech_seconds_after_vad": info.duration_after_vad,
                "segments": len(segments),
                "words": len(words),
                "average_word_probability": avg_probability,
            }
        )

    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["participant_code", "cohort", "transcript", "review_status"],
        )
        writer.writeheader()
        writer.writerows(transcripts)
    OUT.chmod(0o600)
    DIAGNOSTICS.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    DIAGNOSTICS.chmod(0o600)
    print(f"transcribed {len(transcripts)} recordings locally")


if __name__ == "__main__":
    main()
