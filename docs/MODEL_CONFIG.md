# Models, request parameters and pipeline details

Everything below describes the configuration that was actually run. Request fields were checked against the persisted request payloads: 646 in Part I, and 877 in the three analysed Part II roots (1,417 including an unanalysed soft launch). Scan request payloads were not persisted, so the scan's max_tokens is taken from the code (1200 x a headroom factor of 4).

## Models and requests

All calls went through the Gemini API's OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai`) on the paid tier. Part I and Part II used the same model allocation and the same request fields.

| Role | Model id | Input | max_tokens | Other fields |
|---|---|---|---|---|
| Scan (one call per frame) | `gemini-3.5-flash-lite` | one frame | 4800 | reasoning_effort `minimal` |
| Director ("chooser") | `gemini-3.5-flash-lite` | text only | 40 | reasoning_effort `minimal` |
| Openings (scene, pressure, hook) and writer | `gemini-3.6-flash` | frame (+ crops) and text | 3800 | reasoning_effort `minimal` |
| MONOLITHIC and FACTUAL baselines (Part I) | `gemini-3.6-flash` | frame and text | 3800 | reasoning_effort `minimal` |
| State refresh | `gemini-3.6-flash` | text only | 4280 | reasoning_effort `minimal` |

**Sampling:** no temperature, top_p or seed is sent. The code sets nominal values (scan 0.2 / 0.9, writer 0.8 / 0.95, state 0.4), but the provider adapter drops sampler fields for these two models (`code/src/detective_eyes/story_harness/models.py`). Default API decoding therefore applies, so outputs are not deterministic.

**Call dates (UTC):** Part I stimulus generation on 26 July 2026. Part II field sessions from 3 to 4 August 2026.

**Whisper:** `faster-whisper` ran locally on CPU. `medium.en` is recorded in the transcription diagnostics; as the paper reports, transcripts were cross-checked against `small.en`. The shipped script's default model is `small.en`. It was used only to transcribe the five optional Part II voice responses after the sessions, and is not part of the narration pipeline.

## Per-passage pipeline (Part II live; Part I runs the same steps offline)

1. **Frame.** One JPEG is captured from the rear camera per passage, on the pacing schedule; passage 1 uses the last usable frame of the 8 s formal scan. No gaze, motion or orientation data are used. Camera direction, dwell and movement influence the story only through what the sampled frame shows.
2. **Preflight (local, no model call).** A dark, covered, blown-out or undecodable frame makes zero model calls, and the current passage stays on screen.
3. **Scan.** One `gemini-3.5-flash-lite` call returns at most eight objects, each with a box, a depth and a notability tag (`notable`, `ordinary` or `overlooked`). It also returns up to two absences and two occlusions, and changes since the previous frame. There is no separate detector or saliency model. The candidate scores are fixed constants per tag (notable 0.9 / 0.8, ordinary 0.6 / 0.4, overlooked 0.5 / 0.05).
4. **Focus selection (code, no model).**
   - Default: score = det x (0.5 + sal), which ranks notable first. The score is multiplied by 0.3 if the label is among the last two narrated labels.
   - Relation moves take the top two distinct labels, preferring different depths.
   - Overlooked-Detail Path (`beyond_aoi` in the code): the opening hook (passage 3), and detail or trace moves on every fourth passage (tick % 4 == 0), take the best `overlooked` object not used in the last three such picks. If none exists, they fall back to the top-scoring object.
5. **Director.** A text-only call sees the narrative state, the last three passages, the object list, the number of passages since the last abstraction move and the recent moves. It picks one of five moves: detail, relation, trace, doubt or abstraction. The three opening passages make no director call.
6. **Writer.** One `gemini-3.6-flash` call receives:
   - the full frame, plus 1 crop (detail, trace) or 2 crops (relation);
   - the object list;
   - the move-specific focus;
   - the last three accepted passages;
   - the narrative state.

   It writes one passage; prompts ask for 60-140 characters.
7. **State.**
   - After the three openings, a six-field state is seeded mechanically.
   - Every five accepted passages after that, one text-only call rewrites the six fields: story so far, active question, recent world material, narrative turn, thread to carry, rest for now. Its inputs are the previous state, the passages since the last refresh, and recent absences and occlusions.
   - The state then goes to later director and writer calls.
   - "Thread to carry" is defined in the prompt (`code/prompts/policy-g2-v1/g2_state.txt`) as "the minimum relationship, object, tone, question, or consequence that keeps continuity".
8. **Display.** The passage stays visible until both the participant's minimum display time (4, 6 or 8 s) has elapsed and the next passage is ready. The formal task has 15 passages; Part I used a fixed 4 s schedule with 20 passages.

## Automatic checks and retries

A failed check triggers one logged retry unless noted otherwise. The checks are:

- **Displayed text:** empty after trimming; longer than 140 characters; last character not one of `. ! ? … " '`. There is no minimum length and no semantic check. An empty first writer reply is not retried; it counts as a persistent failure at once.
- **Director:** the reply is not one of the five move words.
- **State:** a required field is missing.
- **Scan:** an unparseable reply. Offline (Part I) scans allow up to three attempts, and an empty object list also triggers a retry. The live scan allows one repair and accepts an empty object list as valid.
- **Duplicates** (exact, case-insensitive match):
  - STRUCTURED compares each passage with the last three and only flags a repeat that survives its retry.
  - MONOLITHIC and FACTUAL compare with the full history and stop if a repeat survives its retry.
- **Rate limits:** Part I made no rate-limit retries; a 429/503 would stop the cell. In Part II a 429/5xx surfaces as a server error, and the next cycle retries with a new frame. The backoff wrapper in `part2_live/paid.py` is never reached on this path. No such error occurred in the analysed sessions.

**Persistent failure** (still failing after the retry):

- **Part I:** generation stops, and a cell counts only when all 20 passages succeed. It never occurred. Six display retries (all over 140 characters, all STRUCTURED) and one scan retry each succeeded on their first retry.
- **Part II:** the server returns an error, the current passage stays on screen, and the next cycle tries again with a new frame. This happened once in the 300 analysed passages (formal passage 11 of one session).
