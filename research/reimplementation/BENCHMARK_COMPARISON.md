# Our retrieval method against the learned baselines

**Written:** 27 November 2026. Collects recorded numbers, plus one new run: our method on the 1,034-clip external test.

| | Source |
|---|---|
| **Ours** | Low-shot projected-3D DTW: per-channel KISSME, hub penalty, mirror-min, rest-pose trimming, hand gate. Results in `research/experiments/bank_v2_experiments/RESULTS_lowshot.md` and `ABLATIONS.md` §9. |
| **Baselines** | SPOTER (2D pose), I3D and Swin3D-T (RGB), plus learning-free DTW. Results in [RESULTS.md](RESULTS.md). |

**Short answer:**

- **1–5 clips per sign:** we win clearly, on VSL400 validation and on the 40-clip external pilot.
- **15 clips per sign or full training data:** the learned models catch up and then pass us.
- **The 1,034-clip external test:** with 3 templates per word we double every baseline at k = 3 (30.8% vs 15.0% Top-1). We also tie full-data Swin3D-T on Top-1 (30.9%), though it keeps a 7-point Top-5 lead.

## Shared protocol

- **Signers:** the same split for both. Templates and training data come from the 19 training signers. Queries are validation signers 013, 015 and 016. The 4 test signers (012, 019, 020, 023) were read by neither.
- **Vocabulary:** 400 words; ranking over all 400.
- **Metric:** clip-level Top-1 / Top-5 accuracy (%).

## VSL400 validation, front camera

Top-1 (%). "Ours, random" draws k templates per word at random; "Ours, curated" picks them by a retrieval margin inside the 19 training signers. The baselines use `select_k`: k clips per sign from k different signers, chosen at random with a fixed seed.

| Clips per sign | Ours, random | Ours, curated | SPOTER | Swin3D-T | I3D | Soft-DTW |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 65.8 | **80.9** | — | — | — | — |
| 2 | 75.1 | **84.0** | — | — | — | — |
| 3 | 78.3 | **85.6** | 64.2 | 55.8 | 23.0 | 38.1 |
| 5 | 82.3 | **87.3** | 76.0 | 75.3 | 46.0 | 44.9 |
| 10 | — | — | 83.9 | **87.2** | 64.5 | 52.7 |
| 15 | — | — | 88.1 | **90.3** | 69.1 | 57.1 |
| All training clips | 87.9 (every take enrolled) | | 91.7 | **95.0** | 88.3 | — |

Top-5 at k = 3: ours 97.6 (curated), SPOTER 84.9, Swin3D-T 84.1.

## VSL400 validation, side cameras

All methods enroll or train on the front view only. Ours projects its 3D templates to each query's estimated camera angle.

| Clips per sign | Ours, left | Ours, right | SPOTER, left | SPOTER, right | Swin3D-T, left | Swin3D-T, right |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.6 | 72.0 | — | — | — | — |
| 3 | **74.5** | **79.5** | 46.0 | 42.0 | 36.0 | 36.5 |
| 5 | — | — | 57.5 | 57.0 | 53.8 | 55.8 |
| All training clips | — | — | 76.9 | 80.0 | **81.7** | **85.6** |

The side views give our largest margin: at k = 3 we lead SPOTER by 28–38 points. Both side views use curated templates; side-view results with random templates aren't recorded.

## External pilot: 40 clips (20 QIPEDC + 20 VieSign)

Correct out of 40, Top-1 / Top-5, ranked over all 400 labels.

| Clips per sign | Ours | Swin3D-T | SPOTER | I3D | Soft-DTW |
|---:|---:|---:|---:|---:|---:|
| 1 | **18 / 24** | — | — | — | 4 / 7 |
| 2 | **19 / 23** | — | — | — | — |
| 3 | **21 / 24** | 9 / 17 | 9 / 12 | 3 / 8 | 3 / 9 |
| 5 | — | 16 / 23 | 12 / 15 | 7 / 13 | 4 / 12 |
| 15 | — | 17 / 25 | 13 / 21 | 9 / 17 | 9 / 13 |
| All training clips | 20 / 23 | 18 / 26 | 11 / 20 | 17 / 21 | — |

**How to read this table:**

- **It's a weak test.** The 1,034-clip test showed that this pilot's model ranking was noise: I3D led SPOTER 17 to 11 here, but they are level on 1,034 clips. One query is 2.5 points.
- **Our numbers here are optimistic.** The hand gate and visibility check were designed after inspecting failures on these same 40 clips. The baselines were never tuned on them.

## External test v2: 1,034 clips, 177 glosses

This is the fairest test here: 994 of the 1,034 clips were never looked at during either side's development, and nothing was re-tuned.

- **Our run:** `PROTOCOL=ref19 EXT_SET=v2 extq.py external_pipeline`, which is the final configuration with the visibility check and hand gate. Output is in `research/experiments/bank_v2_experiments/external_pipeline_ref19_v2.json` and the log `ext_v2.log`.
- **Reproducibility check:** before scoring, the run reproduced our cached validation Top-1 exactly: 80.85 / 84.04 / 85.62.
- **Coverage:** every clip produced a descriptor. 365 clips got a visibility warning; none were rejected.
- **Intervals:** the 95% intervals come from the same bootstrap that resamples glosses, as in [RESULTS.md](RESULTS.md).

Top-1 / Top-5 (%), ranked over all 400 labels:

| Method | Clips per sign | All 1,034 | 95% CI (Top-1) | QIPEDC 226 | VieSign 808 | Per-label Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **Ours** | **3** | **30.8** / 42.6 | 24–38 | 46.5 / 61.1 | **26.4** / 37.5 | 38.0 |
| Ours | 2 | 29.7 / 42.3 | 23–37 | 44.2 / 62.8 | 25.6 / 36.5 | 36.4 |
| Ours | 1 | 26.6 / 40.8 | 20–33 | 44.7 / 60.2 | 21.5 / 35.4 | 36.3 |
| Ours | all takes | 27.3 / 36.3 | 21–34 | 43.8 / 55.3 | 22.6 / 30.9 | 36.3 |
| Swin3D-T | all | **30.9 / 49.9** | 26–37 | **50.4 / 68.6** | 25.5 / **44.7** | **39.8** |
| Swin3D-T | 15 | 26.1 / 45.4 | 21–32 | 39.8 / 61.9 | 22.3 / 40.7 | 30.9 |
| SPOTER | all | 22.1 / 36.1 | 17–28 | 36.7 / 54.4 | 18.1 / 30.9 | 28.8 |
| I3D | all | 20.8 / 37.3 | 17–25 | 38.5 / 56.6 | 15.8 / 31.9 | 24.4 |
| Swin3D-T | 3 | 15.0 / 31.4 | 11–19 | 29.2 / 47.3 | 11.0 / 27.0 | 20.2 |
| SPOTER | 3 | 14.6 / 23.6 | 10–19 | 24.3 / 30.1 | 11.9 / 21.8 | 19.7 |
| Soft-DTW | 3 | 6.4 / 17.2 | 4–10 | 10.2 / 27.0 | 5.3 / 14.5 | 8.1 |

The table below compares ours at k = 3 with each baseline on the same clips: the Top-1 difference in percentage points, with a 95% CI from the same bootstrap.

| Ours, k = 3, minus | Difference | 95% CI |
|---|---:|---:|
| Swin3D-T, all data | −0.3 | −5.0 to +4.1 |
| Swin3D-T, k = 15 | +4.8 | +0.2 to +9.5 |
| Swin3D-T, k = 3 | +15.9 | +9.6 to +21.6 |
| SPOTER, k = 3 | +16.1 | +10.9 to +21.3 |

**What this shows:**

1. **At matched low k we double the baselines on unseen corpora:** 30.8% Top-1 against 15.0% (Swin3D-T) and 14.6% (SPOTER) at k = 3. The paired intervals exclude zero by a wide margin.
2. **With 3 templates per word, we tie full-data Swin3D-T on Top-1** (difference −0.3 points, CI −5 to +4). We beat Swin3D-T trained with 15 clips per sign.
3. **Swin3D-T keeps a clear Top-5 lead:** 49.9% against our 42.6%. When our method misses, the true word is less often near the top.
4. **More templates don't help us externally.** Enrolling every take (27.3%) scores below k = 3 (30.8%). The margin-curated templates seem to generalize better than the full set, whose extra templates add confusable neighbors.
5. **The group pattern matches the baselines'.**
   - QIPEDC Northern variants: 17.0% (Southern 51.0%, Central 42.6%).
   - VieSign "B" recordings: 0 of 48.
   - Both point to sign differences rather than method weaknesses.

The 1,034-clip test still can't remove the fairness caveats below: our metric is learned from every training take, and our templates come from three cameras.

## Why this comparison favors us, and by how much is unknown

1. **More data for learning.** At "k templates per word", our KISSME metrics, channel weights and hub penalty are fitted on every take of the 19 training signers (`ls.DB` in `logmethods.py`); only the enrolled templates are limited to k. The baselines at k learn from just the k clips. So our k = 3 row is "full training data for the metric, 3 templates per word for matching".
2. **More views per template.** Our templates are 3D skeletons fused from all three cameras of each take. The baselines train on the front camera only. This mostly explains the side-camera margin.
3. **Template choice.** "Curated" templates are picked by a margin computed inside the training signers; the "random" column is the fairer match to the baselines. It is still a different random draw from `select_k`.
4. **Tuning on the data we report.** Our configuration was chosen over many rounds on development signers inside the training set, and the external hand gate was designed on the 40 pilot clips. The baselines use one fixed recipe each.

A fair low-shot comparison would fit our metric on the same k clips per sign as the baselines (with `select_k`). It would also report our method on the 1,034-clip test.

## Where each side stands

| Setting | Leader |
|---|---|
| 1–5 templates per word, VSL400 validation, any camera | **Ours**: front, 6–14 points above the best baseline with random templates and 11–21 with curated ones; side, 28–38 points at k = 3 |
| 10–15 clips per sign, VSL400 validation | Swin3D-T; ours has no k = 10–15 run, and with every take it reaches 87.9 |
| Full training data, VSL400 validation | Swin3D-T (95.0 front), 7 points above ours with every take enrolled |
| 40-clip external pilot | Ours (21/40 at k = 3), but this test is noisy and our gate was designed on it |
| 1,034-clip external test, 1–3 clips per sign | **Ours**, by about 16 points at k = 3 (30.8% vs 15.0%) |
| 1,034-clip external test, overall | Tie on Top-1: ours at k = 3 (30.8%) vs full-data Swin3D-T (30.9%). Swin3D-T leads Top-5 (49.9% vs 42.6%) |
