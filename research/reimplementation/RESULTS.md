# VSL400 learned-baseline results: SPOTER, I3D, Swin3D-T

**Updated:** 26 November 2026  
**Status:** All runs are complete: every model on full data and at k = 3, 5, 10 and 15. Each has VSL400 validation scores, scores on the 1,034-clip external test and the 40-clip pilot, and a saved checkpoint. The reserved VSL400 test signers were not evaluated.

Every model is trained on front-view clips from the 19 training signers. It is then scored on the 3 validation signers from each camera: front, left and right. With all the training data, Swin3D-T is the most accurate model on every view. With 3–5 clips per sign, the pose model SPOTER is ahead of both RGB models; from 10 clips per sign, Swin3D-T leads on the front view.

For how these baselines compare with our projected-3D DTW retrieval method, see [BENCHMARK_COMPARISON.md](BENCHMARK_COMPARISON.md).

## Evaluation setup

- **Vocabulary:** 400 signs.
- **Queries:** 2,804 validation recordings per view (signers 013, 015 and 016).
- **Training data:** front-view clips from the training signers only, either all 18,367 or k = 3, 5, 10 or 15 clips per sign.
- **Clip selection:** fixed nested subsets (`select_k` in `data_selection.py`), with each sign's k clips coming from k different signers. These are exactly the templates used by the pose DTW baselines in [POSE_BASELINE_RESULTS.md](POSE_BASELINE_RESULTS.md): each run's `train_keys.json` was checked against `runs/pose_baselines_k_sweep/train_keys_k{k}.json`.
- **Training length:**
  - Full-data runs use the epoch counts in the [README](README.md#model-settings).
  - Low-k runs use a fixed step budget instead: 10,000 steps for SPOTER (256 clips per step) and 5,000 for I3D (64 per step) and Swin3D-T (32 per step). This keeps small-k runs from being cut short.
  - Validation runs about 40 times per run, with early stopping after 10 checks without improvement.
- **Checkpoint:** the one with the best validation front Top-1. It is then scored on all three views.
- **Metric:** clip-level Top-1 / Top-5 accuracy, in percent.

## Full training data

| Model | Input | Front | Left | Right |
|---|---|---:|---:|---:|
| SPOTER | 2D pose | 91.7 / 99.3 | 76.9 / 93.5 | 80.0 / 95.9 |
| I3D | RGB | 88.3 / 98.9 | 61.3 / 85.7 | 66.3 / 90.1 |
| Swin3D-T | RGB | **95.0 / 99.8** | **81.7 / 96.1** | **85.6 / 96.9** |

## Low template budgets

Top-1 / Top-5 accuracy (%). For comparison, the Soft-DTW row gives the best learning-free pose baseline (Top-1 only), using the same templates and queries.

| k | Method | Front | Left | Right |
|---:|---|---:|---:|---:|
| 3 | SPOTER | **64.2** / 84.9 | **46.0** / 70.0 | **42.0** / 64.4 |
| 3 | I3D | 23.0 / 48.4 | 13.2 / 30.5 | 12.8 / 32.5 |
| 3 | Swin3D-T | 55.8 / 84.1 | 36.0 / 65.3 | 36.5 / 64.3 |
| 3 | Soft-DTW | 38.1 | 16.4 | 16.2 |
| 5 | SPOTER | **76.0** / 92.0 | **57.5** / 80.2 | **57.0** / 79.9 |
| 5 | I3D | 46.0 / 75.2 | 25.1 / 49.1 | 27.2 / 54.1 |
| 5 | Swin3D-T | 75.3 / 94.9 | 53.8 / 80.0 | 55.8 / 81.5 |
| 5 | Soft-DTW | 44.9 | 19.0 | 18.1 |
| 10 | SPOTER | 83.9 / 96.6 | **67.9** / 88.7 | **68.8** / 87.7 |
| 10 | I3D | 64.5 / 90.2 | 38.3 / 66.3 | 42.4 / 71.4 |
| 10 | Swin3D-T | **87.2** / 98.4 | 65.3 / 88.2 | 67.5 / 89.9 |
| 10 | Soft-DTW | 52.7 | 20.9 | 20.6 |
| 15 | SPOTER | 88.1 / 97.2 | **72.6** / 92.1 | 74.1 / 91.7 |
| 15 | I3D | 69.1 / 92.8 | 41.4 / 68.6 | 45.6 / 75.0 |
| 15 | Swin3D-T | **90.3** / 99.2 | 71.5 / 91.9 | **74.7** / 93.5 |
| 15 | Soft-DTW | 57.1 | 22.9 | 22.0 |

The SPOTER and I3D low-k runs and the full-data Swin3D-T run were retrained after their first checkpoints were lost with a Kaggle session. SPOTER and Swin3D-T reproduced their earlier scores exactly; I3D moved by at most 0.9 points. The tables give the retrained runs, whose checkpoints are the ones tested below.

## Findings

1. **Pose is the most data-efficient input at the smallest budgets.** At k = 3, SPOTER reaches 64.2% front Top-1, against 55.8% for Swin3D-T and 23.0% for I3D. I3D needs about 15 clips per sign to approach SPOTER's k = 3–5 accuracy.
2. **Swin3D-T catches up quickly.** It nearly matches SPOTER at k = 5 (75.3% vs 76.0% front), overtakes it on the front view from k = 10 (87.2% vs 83.9%), and leads all models with the full training data. On the side views the two stay within about 3 points from k = 10 on.
3. **The learned models beat the learning-free DTW baselines at nearly every budget.** The exception is I3D at k = 3 (23.0% front against 38.1% for Soft-DTW); at k = 5 it is only just ahead (46.0% vs 44.9%).
4. **The viewpoint gap persists but shrinks with more data.** SPOTER loses 18–22 points from front to side views at k = 3 and 12–15 points with full data. I3D loses 22–27 points with full data. The DTW baselines lose about 35 points.

## External test v2: every QIPEDC and VieSign match (1,034 clips)

This test uses every QIPEDC and VieSign SI447 clip whose label exactly matches a VSL400 gloss, with no subsampling: 226 QIPEDC and 808 VieSign clips (31 signers), covering 177 glosses. See [EXTERNAL_TEST_PLAN.md](EXTERNAL_TEST_PLAN.md) test B.

- **Sources:** the same pinned sources, label normalization, QIPEDC-ID exclusion, RTMW-X poses and signer crop as the 40-clip pilot below, which this set contains.
- **Training and tuning:** nothing is retrained or tuned.
- **Scripts:**
  - Acquisition and pose extraction: `research/experiments/external_queries_v2/`.
  - Scoring: `external_test.py --set v2`.
  - Summary: `external_v2_summary.py`, which writes `runs/external_test_v2/summary.md`, also covering basic DTW and Euclidean at every k.

The table gives Top-1 / Top-5 accuracy (%), ranked over all 400 VSL400 labels. The 95% intervals come from a bootstrap that resamples glosses, because QIPEDC has no signer IDs. Per-label is the mean of per-gloss Top-1. Rows are sorted by Top-1 on all clips.

| Model or gallery | Clips per sign | All 1,034 | 95% CI (Top-1) | QIPEDC 226 | VieSign 808 | Per-label Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Swin3D-T | all | **30.9 / 49.9** | 26–37 | **50.4 / 68.6** | **25.5 / 44.7** | **39.8** |
| Swin3D-T | 10 | 26.5 / 43.6 | 21–32 | 43.4 / 60.6 | 21.8 / 38.9 | 33.5 |
| Swin3D-T | 15 | 26.1 / 45.4 | 21–32 | 39.8 / 61.9 | 22.3 / 40.7 | 30.9 |
| SPOTER | 15 | 23.0 / 36.8 | 18–29 | 38.9 / 54.9 | 18.6 / 31.8 | 29.6 |
| Swin3D-T | 5 | 23.0 / 39.7 | 18–28 | 37.6 / 57.1 | 18.9 / 34.8 | 29.2 |
| SPOTER | all | 22.1 / 36.1 | 17–28 | 36.7 / 54.4 | 18.1 / 30.9 | 28.8 |
| I3D | all | 20.8 / 37.3 | 17–25 | 38.5 / 56.6 | 15.8 / 31.9 | 24.4 |
| SPOTER | 10 | 20.4 / 31.7 | 15–26 | 29.6 / 45.6 | 17.8 / 27.8 | 25.4 |
| SPOTER | 5 | 16.5 / 24.3 | 12–22 | 25.7 / 35.0 | 14.0 / 21.3 | 22.3 |
| I3D | 15 | 15.7 / 30.7 | 12–19 | 31.9 / 48.2 | 11.1 / 25.7 | 21.6 |
| Swin3D-T | 3 | 15.0 / 31.4 | 11–19 | 29.2 / 47.3 | 11.0 / 27.0 | 20.2 |
| I3D | 10 | 14.7 / 30.7 | 11–18 | 30.1 / 53.1 | 10.4 / 24.4 | 19.2 |
| SPOTER | 3 | 14.6 / 23.6 | 10–19 | 24.3 / 30.1 | 11.9 / 21.8 | 19.7 |
| Soft-DTW | 15 | 10.3 / 22.7 | 7–14 | 18.6 / 39.8 | 7.9 / 17.9 | 11.6 |
| Soft-DTW | 10 | 10.0 / 19.7 | 7–13 | 18.1 / 32.3 | 7.7 / 16.2 | 11.1 |
| I3D | 5 | 9.2 / 20.7 | 7–12 | 21.7 / 36.7 | 5.7 / 16.2 | 12.2 |
| Soft-DTW | 5 | 7.5 / 18.5 | 5–11 | 9.3 / 28.8 | 7.1 / 15.6 | 8.2 |
| Soft-DTW | 3 | 6.4 / 17.2 | 4–10 | 10.2 / 27.0 | 5.3 / 14.5 | 8.1 |
| Soft-DTW | 1 | 6.1 / 16.0 | 3–10 | 8.4 / 24.8 | 5.4 / 13.5 | 6.4 |
| I3D | 3 | 4.2 / 12.4 | 3–6 | 11.9 / 24.3 | 2.0 / 9.0 | 5.7 |
| Resampled Euclidean | 15 | 4.7 / 12.2 | 3–7 | 5.8 / 12.4 | 4.5 / 12.1 | 4.7 |

Top-1 (%) by source group:

| Group | n | Swin3D-T (all) | I3D (all) | SPOTER (all) | Soft-DTW k15 |
|---|---:|---:|---:|---:|---:|
| QIPEDC, Northern variant (B) | 47 | 12.8 | 12.8 | 14.9 | 8.5 |
| QIPEDC, Central variant (T) | 47 | 59.6 | 48.9 | 34.0 | 27.7 |
| QIPEDC, Southern variant (N) | 49 | 67.3 | 53.1 | 44.9 | 24.5 |
| QIPEDC, single version | 83 | 56.6 | 38.6 | 45.8 | 15.7 |
| VieSign VTV | 575 | 26.8 | 14.6 | 19.8 | 7.7 |
| VieSign A | 140 | 20.7 | 18.6 | 10.7 | 6.4 |
| VieSign B | 48 | 8.3 | 4.2 | 2.1 | 2.1 |
| VieSign Y | 24 | 41.7 | 25.0 | 54.2 | 29.2 |
| VieSign T | 21 | 42.9 | 47.6 | 14.3 | 14.3 |

**Findings:**

1. **Full-data Swin3D-T transfers best:** 30.9% Top-1 and 49.9% Top-5 (95% CI 26–37%). Its interval clears full-data I3D (upper bound 25%) and everything below it. It still overlaps Swin3D-T at k = 5–15 and SPOTER at full data and k = 15. These are unpaired per-method intervals, so a paired comparison on the same clips would be sharper.
2. **The 40-clip pilot's ranking was noise.** On the pilot, full-data I3D (17/40) looked far ahead of SPOTER (11/40). On 1,034 clips, SPOTER and I3D are level (22.1% vs 20.8%, overlapping intervals).
3. **Every model loses most of its accuracy across corpora:** front validation is 88–95%, against 21–31% here. Isolated-sign classifiers trained on one studio do not yet recognize other corpora reliably.
4. **Learned models beat DTW by 2–3×:** the best learning-free gallery, Soft-DTW at k = 15, reaches 10.3%.
5. **Low-k behavior:**
   - Swin3D-T at k = 10–15 keeps about 85% of its full-data external accuracy.
   - SPOTER at k = 15 matches its full-data score (23.0% vs 22.1%).
   - I3D needs the full data: 15.7% at k = 15, 4.2% at k = 3.
6. **VSL400 matches southern and central signing.** All models score 13–15% on QIPEDC's Northern variants and 34–67% on the Central and Southern ones for the same glosses. Likely, the Northern variants are often different signs, not harder recordings; this needs a signer's check.
7. **VieSign is harder than QIPEDC for every method.** Its "B" recordings are almost never recognized (2–8%), which again points to sign differences.
8. **The pilot clips aren't distorting the result.** Excluding the 40 clips inspected during earlier development changes every Top-1 by at most 0.9 points.

**Caveats:**

- **Sign equivalence:** it is unverified for all 177 glosses; the regional-variant result above shows it matters.
- **Untrimmed clips:** clips are used untrimmed at their native frame rates (24–30 fps). The 40-clip test's caveats below also apply.

## External test: QIPEDC and VieSign (40-clip pilot)

These are the 40 cross-corpus query clips from `research/data/work/external_queries_v1`: 20 QIPEDC/SignConnect and 20 VieSign, one recording per source for each of 20 words that also appear in VSL400. Nothing is retrained or tuned on them. Each model uses its VSL400 checkpoint as is; each DTW gallery uses the same front-view templates as above.

- **Pose:** the stored RTMW2D poses, converted to the same 54 points (`prep_pose.to54`).
- **RGB:** the same keypoint-based signer crop and 256×256 encoding as the VSL400 clips. Spot checks show crops framed like the training clips.
- **Rankings:** over all 400 VSL400 labels (main result), and over only the 20 overlapping labels (an easier search, reported separately as `PROPOSAL.md` section 6 requires).

Cells are correct queries, Top-1 / Top-5, grouped by training clips per sign.

| Clips per sign | Model or gallery | QIPEDC /20 | VieSign /20 | Both /40 | Both, 20-label ranking /40 |
|---:|---|---:|---:|---:|---:|
| all | Swin3D-T | **12 / 15** | **6 / 11** | **18 / 26** | **28** / 35 |
| all | I3D | **12** / 13 | 5 / 8 | 17 / 21 | 27 / **36** |
| all | SPOTER | 8 / 12 | 3 / 8 | 11 / 20 | 22 / 32 |
| 15 | Swin3D-T | **12** / 14 | 5 / **11** | 17 / 25 | **28 / 36** |
| 15 | SPOTER | 8 / 12 | 5 / 9 | 13 / 21 | 20 / 34 |
| 15 | I3D | 7 / 10 | 2 / 7 | 9 / 17 | 27 / 34 |
| 15 | Soft-DTW | 7 / 9 | 2 / 4 | 9 / 13 | 23 / 32 |
| 15 | Basic pose DTW | 7 / 9 | 2 / 4 | 9 / 13 | 22 / 32 |
| 15 | Resampled Euclidean | 3 / 4 | 1 / 3 | 4 / 7 | 16 / 28 |
| 10 | Swin3D-T | 11 / 13 | 5 / 10 | 16 / 23 | 27 / 34 |
| 10 | I3D | 8 / 10 | 2 / 6 | 10 / 16 | **28** / 35 |
| 10 | SPOTER | 6 / 10 | 3 / 5 | 9 / 15 | 18 / 31 |
| 10 | Soft-DTW | 6 / 7 | 2 / 5 | 8 / 12 | 21 / 32 |
| 5 | Swin3D-T | 11 / 14 | 5 / 9 | 16 / 23 | 27 / 34 |
| 5 | SPOTER | 8 / 10 | 4 / 5 | 12 / 15 | 16 / 25 |
| 5 | I3D | 5 / 9 | 2 / 4 | 7 / 13 | 22 / 33 |
| 5 | Soft-DTW | 3 / 9 | 1 / 3 | 4 / 12 | 20 / 32 |
| 3 | Swin3D-T | 9 / 14 | 0 / 3 | 9 / 17 | 24 / 33 |
| 3 | SPOTER | 5 / 7 | 4 / 5 | 9 / 12 | 15 / 20 |
| 3 | I3D | 3 / 6 | 0 / 2 | 3 / 8 | 15 / 32 |
| 3 | Soft-DTW | 2 / 7 | 1 / 2 | 3 / 9 | 17 / 32 |
| 1 | Soft-DTW | 3 / 6 | 1 / 1 | 4 / 7 | 14 / 28 |

`runs/external_test/results.json` holds every method and k (basic DTW and Euclidean at each k), the per-query Top-5 lists and the per-source counts.

**Findings:**

1. **Full-data Swin3D-T transfers best:** 18/40 Top-1 and 26/40 Top-5. That equals the earlier tuned retrieval pipeline's 18/40 Top-1 (the structural-fix weighted DTW in `research/experiments/EXTERNAL_QUERY_EXPERIMENT_LOG.md`). That pipeline used a different 8,855-template gallery and trimming, so this is a reference point, not a matched comparison.
2. **Swin3D-T barely loses anything with fewer clips:** 16–17/40 at k = 5–15, against 18 with all the data. It drops only at k = 3 (9/40).
3. **The ranking on external clips differs from validation.** Full-data I3D, the weakest full-data model on VSL400 validation, gets 17/40; SPOTER, with 91.7% on validation front, gets 11/40. SPOTER's external score does not rise with more data (9–13/40 at every budget), which suggests its errors here come from the domain shift, not from too few training clips.
4. **Swin3D-T beats the pose methods at every matched budget except k = 3,** where it ties SPOTER at 9/40. I3D trails SPOTER at every low budget.
5. **VieSign is much harder than QIPEDC for every method,** at best 6/20 Top-1. The QIPEDC clips share one studio setup; VieSign mixes recording setups.

**Caveats specific to this test:**

- **Small sample:** 40 queries, so one query is 2.5 points, and a 95% interval on 18/40 spans roughly 31–60%. Differences of a few queries are not meaningful.
- **Sign equivalence is unverified.** Buổi sáng, Mùa hè and Yếu are visibly signed differently across sources (`research/experiments/external_queries_v1/VISUAL_REVIEW.md`).
- **These clips were inspected repeatedly** during earlier retrieval development, so they are exploratory evidence, not an untouched final benchmark.
- **No trimming, and a frame-rate mismatch.** Clips are used untrimmed, and the source videos run at their own frame rates (QIPEDC at 29.97 fps; VieSign at 25 fps for 15 clips and about 30 fps for 5) against VSL400's 25 fps. The RGB models sample 16 segments, so this doesn't affect them. SPOTER sees every frame, but the difference is within its ±20% speed augmentation.

Re-run (the default scores every run folder that has both `best.pt` and `metrics.json`, plus all DTW budgets):

```bash
research/.venv-da3/bin/python research/reimplementation/external_test.py
```

## Limitations

- **Checkpoint selection is on validation.** The same validation front score both selects the checkpoint and is reported, so front scores are slightly optimistic. The side-view scores are not used for selection.
- **One fixed clip draw per k.** The variance across enrollment draws is not measured.
- **Pretraining differs from Multi-VSL.** I3D and Swin3D-T start from Kinetics, not AUTSL. SPOTER uses batched AdamW training (see the README's deviations section).
- **The low-k runs share a step budget per model,** so larger k gets fewer passes over each clip.

## Saved results

Each `runs/<model>_front[_k<k>]/` holds `metrics.json`, `log.txt`, the per-view validation logits (`val_<view>_logits.npz`, with keys, labels and signers) and the `best.pt` / `last.pt` checkpoints. Low-k runs also hold `train_keys.json`. `runs/swin3d_t_front/old_run/` keeps the metrics and logits of the first, lost full-data Swin3D-T run.
