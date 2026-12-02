# VSL400 Low Template Pose Baseline Results

**Evaluation date:** 25 November 2026  
**Status:** Completed validation evaluation; reserved test signers were not evaluated.

DTW substantially improves front-view accuracy over resampled Euclidean matching. Soft-DTW usually performs best, but its gains over basic DTW are small. All three methods remain much less accurate on side views when enrollment uses only front-view templates.

## Evaluation setup

- **Vocabulary:** 400 signs.
- **Queries:** 2,804 validation recordings per view, or 8,412 view-specific queries in total, from three validation signers disjoint from the training signers.
- **Gallery:** Front-view recordings from training signers only, with k = 1, 3, 5, 10 or 15 templates per sign. Total gallery sizes are 400, 1,200, 2,000, 4,000 and 6,000 templates respectively.
- **Selection:** Fixed, nested template subsets shared with the classifier experiments. Each method uses the same templates and queries at each budget.
- **Learning:** These methods require template enrollment, not model training. No learned metric or encoder is fitted.
- **Metric:** Clip-level Top-1 accuracy, expressed as a percentage. Each query contributes equally; the table is not label-macro averaged. Labels are ranked by their minimum template distance, with ties broken by ascending label ID.

All methods use the same 54-joint 2D pose representation, centered on the clip-median shoulder midpoint and scaled by median shoulder width. Observations at or below the confidence threshold of 0.3 are treated as missing and interpolated over time. Entirely unobserved joints are filled with zeros. Sequences are capped at 64 frames. There is no view projection, rotation fitting, mirroring or learned feature weighting.

The resampled Euclidean baseline uses 32 uniform samples without time warping. Basic pose DTW uses unrestricted global alignment with squared Euclidean frame costs and the square root of the accumulated cost. Soft-DTW uses the same frame costs with a soft-min recurrence and a fixed gamma of 1.0.

## Top-1 accuracy by template budget and view

All values are percentages. Front, left and right columns refer to the query camera; every gallery contains front-view templates only.

| Templates per sign (k) | Method | Front | Left | Right |
|---:|---|---:|---:|---:|
| 1 | Resampled Euclidean | 19.72 | 11.84 | 10.20 |
| 1 | Basic pose DTW | 27.14 | 13.27 | 10.95 |
| 1 | Soft-DTW | 27.32 | 13.37 | 11.09 |
| 3 | Resampled Euclidean | 28.67 | 14.09 | 14.44 |
| 3 | Basic pose DTW | 37.66 | 15.80 | 16.16 |
| 3 | Soft-DTW | 38.12 | 16.41 | 16.23 |
| 5 | Resampled Euclidean | 33.77 | 16.73 | 17.12 |
| 5 | Basic pose DTW | 44.58 | 18.54 | 17.76 |
| 5 | Soft-DTW | 44.90 | 19.01 | 18.12 |
| 10 | Resampled Euclidean | 40.91 | 19.83 | 20.44 |
| 10 | Basic pose DTW | 52.07 | 21.08 | 19.90 |
| 10 | Soft-DTW | 52.67 | 20.90 | 20.58 |
| 15 | Resampled Euclidean | 44.65 | 21.86 | 21.26 |
| 15 | Basic pose DTW | 56.81 | 22.43 | 21.29 |
| 15 | Soft-DTW | 57.10 | 22.90 | 22.04 |

## Findings

1. **More templates improve accuracy.** Top-1 accuracy increases from k = 1 to k = 15 for every method and view. Soft-DTW front accuracy rises from 27.32% to 57.10%.
2. **Time warping mainly benefits front-view retrieval.** At k = 15, basic DTW exceeds Euclidean matching by 12.16 percentage points on front queries, compared with 0.57 points on left queries and 0.04 points on right queries.
3. **Soft-DTW adds small gains over basic DTW.** It has the highest Top-1 accuracy in 14 of the 15 budget/view settings. The exception is k = 10 on the left view, where basic DTW scores 21.08% versus 20.90% for Soft-DTW. No statistical significance claim is made for these small differences.
4. **The viewpoint gap remains large.** At k = 15, Soft-DTW reaches 57.10% on front queries, 22.90% on left queries and 22.04% on right queries. The side-view drops are 34.20 and 35.06 percentage points relative to front. These results measure transfer from a front-only gallery, not multiview enrollment.

## Verification and limitations

All 45 method/budget/view combinations completed. All selected templates were usable, every label had valid templates at every budget, and there were zero input failures. The saved Top-1, Top-5 and label-macro Top-1 metrics were independently recomputed. Verification also checked query identities and counts, nested-gallery distance minima, sampled checkpoint agreement, and unchanged input and code hashes.

These are results on the provisional validation split, not final-test estimates. Soft-DTW uses the raw score rather than the self-cost-corrected divergence; raw scores can favor longer sequences. Gamma was fixed rather than tuned. Temporal interpolation and zero filling do not make these baselines occlusion-aware. The single fixed template selection does not measure variability across enrollment draws.

## Saved results and reproduction

- [Full metrics, including Top-5 and label-macro Top-1](./runs/pose_baselines_k_sweep/metrics.json)
- [Frozen evaluation protocol](./runs/pose_baselines_k_sweep/protocol.json)
- [Verification checks](./runs/pose_baselines_k_sweep/verification.json)
- [Sweep runner](./run_pose_sweep.py)
- [Baseline implementation](./pose_baselines.py)

Re-run or resume the same evaluation with:

```bash
../.venv/bin/python \
  ./run_pose_sweep.py --workers 6
```

The runner reuses saved query checkpoints when the frozen protocol matches. Recorded execution time for the completed sweep was 33.15 minutes.
