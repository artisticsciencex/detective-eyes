> Public release: this codebook was written for the internal analysis package. Participant-level tables it mentions (e.g. participants, ratings_long, timing, demographics, restricted qualitative files) are NOT included; only the aggregate tables in ../results/ are.

# Part I codebook

## Study structure

Forty-eight participants each experienced all three conditions for one
80-second clip and one frozen stimulus replicate. The design contains four
clips, two replicates, and all six condition orders. `G2` is the structured
environment-responsive architecture, `MONO` is a strong monolithic
limited-fiction narrator, and `FACTUAL` is the factual baseline.

## Core tables

- `participants.csv`: one row per participant. `compare_signed_g2` ranges from
  -3 (strong MONO preference) to +3 (strong G2 preference); zero is no
  preference. Position fields are 1--3. `replacement` records the two reopened
  counterbalancing cells. Study-collected demographics are included here.
- `ratings_long.csv`: one row per participant, condition, and metric (48 x 3 x
  9 = 1,296). Ratings are 1--7. Higher `repetitiveness` is worse. The
  `beyond_visible_content` item is a manipulation check, not a quality score.
- `primary_distribution.csv`: exact distribution of the signed G2-vs-MONO
  primary endpoint.
- `condition_summary.csv`: descriptive summaries by condition and metric.
- `paired_results.csv`: paired condition contrasts and corrected inference.
- `friedman_results.csv`: within-participant omnibus tests.
- `presentation_position.csv`: best/worst choices by display position.
- `primary_subgroups.csv`: descriptive primary-endpoint sensitivity cuts.
- `timing.csv`: playback-to-submission timing and telemetry summaries.
- `qualitative_themes.csv`: descriptive keyword-assisted comment themes.
- `prolific_demographics_deidentified.csv`: external Prolific demographics
  joined to P001--P048; no recruitment identifiers.

## Rating metrics

- `enjoyment`: enjoyment.
- `anticipation`: wanted to know what came next.
- `followable_story`: followable story/account.
- `carryforward`: earlier developments carried forward.
- `scene_influence`: visible scene shaped development.
- `minor_significance`: minor details felt significant.
- `repetitiveness`: repetitive/formulaic; higher is worse.
- `natural_scene_connection`: naturally connected to the scene.
- `beyond_visible_content`: content beyond what was directly visible;
  manipulation check only.

