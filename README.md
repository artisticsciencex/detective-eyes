# Detective Eyes: code, prompts and study materials

This is the public artifact release for the IUI 2027 paper "Detective Eyes: Environment-Responsive Narrative Interfaces that Turn Looking into Storytelling".

- **Paper:** In *32nd International Conference on Intelligent User Interfaces (IUI '27)*, February 08-11, 2027, Helsinki, Finland. ACM. https://doi.org/10.1145/3817122.3872907
- **Archive:** version 1.0.0 is archived on Zenodo, https://doi.org/10.5281/zenodo.24745311. The repository is https://github.com/artisticsciencex/detective-eyes.
- **Authors and contact:** as listed on the paper.

It contains the code that ran both studies, all prompts, the 24 frozen Part I narrations, the questionnaires, and the aggregate result tables. It contains no participant-level data and no video (see "Deliberately excluded").

`SHA256SUMS.txt` lists every file. The same content, with identifying details removed, was the anonymised copy prepared during review; the differences are listed under "Changes made for this release".

## What is here, mapped to the paper

| Paper | Files |
|---|---|
| §3.2 See: one vision-language scan per frame (Gemini 3.5 Flash-Lite), up to eight objects tagged notable / ordinary / overlooked | `code/src/detective_eyes/observe/scan_llm.py` (offline, Part I) and `code/src/detective_eyes/part2_live/live_scan.py` (live, Part II); the scan prompt is defined in `scan_llm.py` and imported by `live_scan.py` |
| §3.2 focus selection and the Overlooked-Detail Path (called "Beyond-AOI" in the code and in the submitted version of the paper) | `code/src/detective_eyes/observe/pipeline.py` |
| §3.2 Tell and Remember: opening slots, text-only director, writer, six-field state refreshed every five accepted passages, output checks | `code/src/detective_eyes/policy_g2.py`, `code/src/detective_eyes/part2_live/session.py` |
| §3.3 live delivery: minimum display time and readiness | `code/scripts/live_app/part2_server.py`, `code/scripts/live_app/static/part2.html` |
| §3.3 unusable-frame preflight (no model call) | `code/src/detective_eyes/part2_live/live_scan.py` (`frame_preflight`) |
| Table 2 models and request parameters | `docs/MODEL_CONFIG.md`, `code/src/detective_eyes/story_harness/models.py` |
| §4-5 Part I conditions: STRUCTURED (internal id G2), MONOLITHIC (MONO), FACTUAL | `code/src/detective_eyes/policy_g2.py`, `code/src/detective_eyes/study1_pilot/generate.py`, `code/prompts/` |
| §5 Part I stimulus generation (4 clips x 2 replicates x 3 conditions) | `code/scripts/run_study1_full_generation.py`, `code/src/detective_eyes/study1_full/` |
| §5 the 24 frozen Part I narrations with passage onsets (Appendix A shows one of them) | `data/part1_frozen_narrations.csv` (and `.json`) |
| §5.1 clips, source windows and the 0-76 s frame schedule | `data/part1_clips.json` |
| §5.1 attention items | `data/part1_attention_items.json` |
| §5.1 and §6.2 questionnaires, verbatim | `docs/QUESTIONNAIRES.md`; the study pages are in `code/scripts/live_app/static/` |
| §5.2-5.3 and §6.2-6.3 analyses | `analysis/part1/analysis.py`, `analysis/part2/analysis.py`, `analysis/final_deep_analysis.py` |
| Reported statistics (aggregate tables only), including Cronbach's alpha | `analysis/results/part1/`, `analysis/results/part2/`, `analysis/results/reliability.csv` |

The prompt files in `code/prompts/`:

- `observe-v1`: scan support files
- `policy-g2-v1`: the structured narrator, Part I
- `policy-g2-live-v1`: Part II; it differs from policy-g2-v1 only in pacing wording
- `study1-g2mf-pilot-v1`: the shared MONOLITHIC / FACTUAL template

The scan prompt itself is defined in `observe/scan_llm.py`.

## Internal names and legacy labels

- `G2` = STRUCTURED, `MONO` = MONOLITHIC
- `chooser` = the director
- "Study 1" = Part I, "Part 2" = Part II
- **`Beyond-AOI` / `beyond_aoi`:** the paper's Overlooked-Detail Path.
- **`Beyond-AOI`, `low_saliency`, `saliency_mean`, `det_score`, "eye-path":** legacy names. No gaze, detector or saliency model is involved. These fields are fixed values derived from the scan's notability tag (see `docs/MODEL_CONFIG.md`).
- **Replicate seeds (1001 / 2001):** labels only. The provider adapter drops seed and sampler fields before the request is sent, so the two Part I replicates are independent samples.
- **Some module docstrings** describe earlier development phases (e.g. "prototype pass", "fake providers only"). The code paths used in the studies are those listed above.

## Changes made for this release

The code is the code that ran, with these edits only:

- **Package renamed** from an internal codename to `detective_eyes`.
- **Moved helper:** the Part I runner's `.env` helper (`envfile.py`) moved, unchanged, out of an unrelated legacy module that is not shipped.
- **Unused code removed:** the provider registry's unused `make_provider` was dropped, and the fake provider lost its branches for that legacy module.
- **Docstrings rewritten:** two module docstrings that described earlier development phases were replaced with neutral ones.
- **Prompt front matter shortened:** internal provenance notes were replaced and `verified: true` was kept. **All 64 prompt bodies are byte-identical to those used in the studies.** The raw-file hashes that the runners record for provenance will therefore differ from the original run records.
- **Identifiers removed:** the researcher's name, role and email in the study pages, recruitment-platform study and participant identifiers, completion codes, temporary server addresses and local file paths. They appear as bracketed notes such as `[contact removed; see the paper]` or `[redacted-id]`.

## Running it

Python 3.12. Install the dependencies, e.g. `pip install -e code`.

**Part II app with the built-in fake model (no API key, no cost):**

```
cd code
python scripts/live_app/part2_server.py --provider fake --port 8890
```

Then open `http://127.0.0.1:8890/part2` on the same machine, in a browser with a camera. The fake provider returns deterministic placeholder text, so the full flow can be inspected without calling a model: pace calibration, guided scan, 15 passages, survey.

**Real providers.** These need a Gemini API key in the environment and every cost gate: `ALLOW_PAID_API=1`, `--provider gemini`, `--confirm-paid`, `--max-cost-usd`, plus either `--preview` or `--field` (field mode also needs its own options). These gates are deliberate.

**Not runnable from this copy:**

- **Part I regeneration** (`code/scripts/run_study1_full_generation.py`). It needs the processed clips and their internal manifests, which are not included, and it stops at start-up without them. Because hosted models change, regeneration would be approximate anyway. The frozen narrations in `data/` are the exact stimuli participants saw.
- **The Part I study server** (`code/scripts/live_app/study1_full_server.py`). It needs the internal stimulus bundle. Its content (narrations, attention items) is provided in `data/`.
- **The analysis scripts.** They expect restricted per-participant inputs that are not part of this copy; their aggregate outputs are in `analysis/results/`. They also need packages not listed in `code/pyproject.toml`: numpy, pandas, scipy and matplotlib, plus faster-whisper for the transcription script.

## Deliberately excluded

- **Participant-level data**: individual ratings, comments, per-participant qualitative codes, timing logs and demographics. The consent forms state that data are not shared as a public dataset, so only aggregate tables are released.
- **Recordings and sampled frames** from Part II.
- **The two researcher-recorded Neon clips.** They show passers-by and a consenting companion.
- **The two Project Aria clips** (see Third-party material).
- **API keys, access tokens, recruitment-platform identifiers and completion codes.**

## Third-party material

- **`aria_ea_loc2`.** Source: Aria Everyday Activities (AEA) dataset v1.0.0, obtained under the AEA Dataset License Agreement (https://www.projectaria.com/datasets/aea/license/). Required statement: [Aria Everyday Activities Dataset, Meta Reality Labs-R].
- **`aria_g2_play`.** Source: Aria Gen 2 Pilot Dataset (A2PD) v1.0, obtained under CC BY-NC 4.0. Citation: Kong et al., Aria Gen 2 Pilot Dataset, 2025, arXiv:2510.16134.

Changes made to both: an 80 s window, re-encoded to at most 720p H.264 with audio removed, one frame sampled every 4 s, and narrations generated from those frames. The clips are not redistributed; `data/part1_clips.json` gives the source file names, windows and file hashes.

## Licence

- **Code:** MIT (see `LICENSE`).
- **Prompts, documentation, questionnaires, attention items, the clip manifest, aggregate tables and the narrations of the two Neon clips:** CC BY 4.0.
- **Narrations of `aria_ea_loc2`:** non-commercial research use only, under the AEA terms.
- **Narrations of `aria_g2_play`:** CC BY-NC 4.0.

Details are in `LICENSE-CONTENT`.
