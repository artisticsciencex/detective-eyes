> Public release: this codebook was written for the internal analysis package. Participant-level tables it mentions (e.g. participants, ratings_long, timing, demographics, restricted qualitative files) are NOT included; only the aggregate tables in ../results/ are.

# Part II codebook

## Study structure

Twenty participants used Detective Eyes with their own rear camera. After a
practice calibration, they selected a minimum passage duration of 4, 6, or 8
seconds, began a fresh environmental scan, and received 15 live generated
passages. Pace was self-selected and is not a randomized condition.

## Core tables

- `participants.csv`: one row per validated participant (P01--P20), containing
  eight ratings, selected pace, timing, interaction counts, and response-mode
  metadata. It contains no recruitment identifiers or raw qualitative text.
- `ratings_long.csv`: 160 rows (20 participants x 8 items), suitable for
  plotting and participant-level exploratory models.
- `ratings_summary.csv`: mean, SD, quartiles, agreement counts, and deterministic
  participant-bootstrap intervals for each item.
- `pace_summary.csv`: descriptive summaries by self-selected pace. These are
  associations, not causal pace effects.
- `cohort_summary.csv`: sensitivity summaries for the three collection roots.
- `qualitative_synthesis_final.csv`: aggregate multiple coding of all 20 responses
  (19 substantive), combining 15 typed and five locally transcribed voice responses.
- `../restricted_qualitative/part2_audio_transcripts_deidentified.csv`: local
  Whisper medium.en transcripts cross-checked against small.en; one short phrase is
  flagged as acoustically ambiguous and all transcripts still require human review.
- `../restricted_qualitative/part2_qualitative_codes.csv`: row-level,
  single-researcher multiple coding. Keep restricted and do not publish verbatim.
- `prolific_demographics_deidentified.csv`: de-identified join of the 20
  validated local completions to their approved Prolific demographic rows.
- `demographics_summary.csv`: paper-oriented aggregate counts for the Part II
  sample. The normalized participant-level table and combined Part I/II
  workbook are in `../prolific_demographics/cleaned/`.

## Rating items (1--7)

- `q1`: I enjoyed exploring my surroundings with the narration.
- `q2`: The narration made my surroundings feel more interesting.
- `q3`: I noticed details that I would normally overlook.
- `q4`: The developing story felt coherent.
- `q5`: The narration remained meaningfully connected to my surroundings.
- `q6`: Where I pointed the camera meaningfully influenced the story.
- `q7`: I could comfortably look around and read at my saved pace.
- `q8`: I would like to try the system in another place.

Agreement in the summary table means a response of 5--7.

