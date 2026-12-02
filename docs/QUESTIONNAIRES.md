# Questionnaires (verbatim)

All rating items were written for this project; none was adapted from a validated scale. Each rating item is a 7-point scale whose endpoints are labelled "Strongly disagree" (1) and "Strongly agree" (7). The study pages that presented these items are in `code/scripts/live_app/static/` (`study1_full.html` for Part I, `part2.html` for Part II).

## Part I (controlled comparison, desktop)

### After each of the three versions (shown as "Version 1/2/3")

| Analysis key | Item |
|---|---|
| enjoyment | I enjoyed watching the video with this narration. |
| anticipation | I wanted to know what the narration would say next. |
| followable_story | The narration developed into a story or account I could follow. |
| carryforward | Later updates meaningfully carried forward earlier developments. |
| scene_influence | What happened in the visible scene meaningfully shaped how the narration developed. |
| minor_significance | The narration made otherwise minor details in the video feel significant. |
| repetitiveness | The narration felt repetitive or formulaic. (higher is worse; reverse-scored for alpha) |
| natural_scene_connection | The narration felt naturally connected to what I was seeing in the video. |
| beyond_visible_content | The narration described or implied things that were not directly visible in the video. (manipulation check; not a quality item) |

The first eight items are the "eight quality items" used in the analyses. Cronbach's alpha over them is 0.90, pooled over 144 participant x condition rows from 48 participants (non-independent); it is 0.88-0.91 within each condition. See `analysis/results/reliability.csv`.

### After all three versions

- **Best:** Which version would you most want playing during a dull moment of your day? (Version 1 / 2 / 3)
- **Worst:** Which version would you least want? (Version 1 / 2 / 3)
- **Primary endpoint (blinded STRUCTURED vs MONOLITHIC comparison):** Thinking only about [Version X] and [Version Y]: which would you prefer to have playing during a dull moment of your day? The seven options run from "Strongly prefer [X]", "Prefer [X]" and "Slightly prefer [X]", through "No preference", to "Slightly prefer [Y]", "Prefer [Y]" and "Strongly prefer [Y]". Left/right placement was counterbalanced.
- **Why:** Why did you choose that version as the best? (at least 50 characters)
- **Optional:** What, if anything, made any version feel disconnected from the video or less enjoyable?
- **Attention item:** "Which of these was mentioned in the narrations you just watched?" There are three options per clip and replicate; the option sets and correct answers are in `data/part1_attention_items.json`.
- **Demographics:**
  - age band;
  - gender (with a self-description option);
  - "How familiar are you with AI-generated stories?" (scale from "not at all" to "very familiar", or "Prefer not to say");
  - "Your typical daily commute" (No regular commute / Under 15 min / 15-45 min / Over 45 min / Prefer not to say).

## Part II (in situ deployment, phone)

### After the 15-passage exploration

| Key | Item |
|---|---|
| q1 | I enjoyed exploring my surroundings with the narration. |
| q2 | The narration made my surroundings feel more interesting. |
| q3 | I noticed details that I would normally overlook. |
| q4 | The developing story felt coherent. |
| q5 | The narration remained meaningfully connected to my surroundings. |
| q6 | Where I pointed the camera meaningfully influenced the story. |
| q7 | I could comfortably look around and read at my saved pace. |
| q8 | I would like to try the system in another place. |

Cronbach's alpha over q1-q8 is 0.82 (N = 20; `analysis/results/reliability.csv`).

### Open feedback (typed, or a voice recording transcribed offline)

> Please describe one or two moments from your exploration. When did your surroundings seem to shape the story, and what felt enjoyable, surprising, confusing, or disconnected?
