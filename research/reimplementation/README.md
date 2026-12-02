# Reimplemented baselines: learned models and pose nearest-template matching

Full-data, front-view training on the provisional VSL400 signer split, scored on every validation view. Results: [RESULTS.md](RESULTS.md) (learned models) and [POSE_BASELINE_RESULTS.md](POSE_BASELINE_RESULTS.md) (DTW baselines). This split is the same one the DTW results use. Test signers are never prepared or uploaded.

## Learning-free pose baselines

`pose_baselines.py` implements three nearest-template baselines. It uses the existing
`data/poses.npz` and `data/splits.csv`, enrolls train/front only, and scores validation
front/left/right. It never selects test rows. No GPU or model training is needed.
Dependencies: NumPy and `g++`; the small native kernel compiles automatically under
`.native/`. The k-shot selector is shared with `train.py`, with identical nested
template sets (including the existing classifier runs).

From the repository root:

```bash
research/.venv/bin/python -m unittest discover -s reimplement -p 'test_pose_baselines.py' -v
research/.venv/bin/python research/reimplementation/pose_baselines.py \
  --k 1 --limit 2 --out research/reimplementation/runs/pose_baselines_k1_smoke
research/.venv/bin/python research/reimplementation/pose_baselines.py \
  --k 3 --out research/reimplementation/runs/pose_baselines_k3
```

Use `--k 1`, `3`, `5`, `10`, `15`, or `0` (all templates), and optionally
`--method euclidean`, `dtw`, or `soft_dtw` (default: all three). `--limit` limits
queries per view, not the gallery. Each run requires a fresh output directory.

- **Resampled Euclidean:** linear resampling to 32 frames, flattened Euclidean
  distance; no time warping.
- **Basic pose DTW:** unrestricted global DTW, squared Euclidean frame cost,
  square root of accumulated cost. No block weights, velocity, angles or handshape
  descriptors. Variable sequence lengths are capped at 64 frames.
- **Soft-DTW:** same local cost and sequence lengths, stable soft-min recurrence,
  `--gamma 1` by default. This is **raw Soft-DTW**, matching
  [tslearn's definition](https://tslearn.readthedocs.io/en/stable/gen_modules/metrics/tslearn.metrics.soft_dtw.html),
  not the self-cost-corrected divergence. Scores can be negative and favor longer
  sequences. `--gamma 0` equals squared hard DTW. Gamma is not auto-tuned.

All three share plain xy coordinates for all 54 cached joints, centered on the
clip-median shoulder midpoint and scaled by median shoulder width. Confidence
threshold: 0.3. Missing observations are interpolated along native frame index;
leading/trailing gaps use the nearest observation. Entirely missing joints become
zero, so these baselines are **not occlusion-aware**. Missing clips or unusable
shoulder anchors count as query misses; invalid selected templates are recorded
and not replaced. No mirroring, rotation fitting, view projection or augmentation.

Outputs: `train_keys.json`, `protocol.json`, `input_errors.json`, per-view score
arrays and `metrics.json` with Top-1/5, label-macro Top-1 and failed-query counts.
Label distance is the minimum over its templates; ties use ascending label IDs.
Limited runs are marked smoke tests. Full-gallery DTW can be expensive; begin
with k=1. These are provisional-split validation results, not final-test results.

For the complete k=1/3/5/10/15 comparison, compute distances to the largest nested
gallery once and reduce them separately for every budget:

```bash
research/.venv/bin/python research/reimplementation/run_pose_sweep.py --workers 6
```

This writes `runs/pose_baselines_k_sweep/`: per-query checkpoints, exact template
keys for each k, input/code hashes, per-view scores and `metrics.json`. Repeating
the same command resumes completed queries after checking the frozen protocol.
`progress.json` records completion and estimated remaining time; `DONE.json`
appears only when all requested validation queries have been processed. The
native frame-cost reduction uses CPU vectorization; its numerical agreement is
tested against the independent Python recurrence and the original smoke scores.

## Split

The split follows [`PROPOSAL.md`](../research/experiments/evaluation_1_1/PROPOSAL.md):

- **Train:** 19 signers, 18,367 takes.
- **Validation:** signers 013, 015 and 016, 2,804 takes.
- **Test:** signers 012, 019, 020 and 023, 3,484 takes. Reserved.

Exclusions:

- Duplicate-affected takes are dropped from every split.
- Known-exposure takes are dropped from validation and test.
- `019442_front` is dropped (a broken 44-byte source).

`make_splits.py` asserts the proposal's take counts.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Split | `make_splits.py` | `data/splits.csv` (keys like `000123_front`, labels 0–399 from sorted gloss) |
| Pose | `prep_pose.py` | `data/poses.npz`, built from the existing RTMW2D caches. 54 points: 11 upper-body points, a neck point and 2×21 hand points. |
| Crop boxes | `prep_pose.py` | `data/boxes.json`: a square signing-space crop from the keypoints |
| RGB | `prep_rgb.py` | `data/rgb/<key>.mp4`: a 256×256 H.264 crop (about 50 KB per clip). By default only train/front and all validation views. |
| Train | `train.py` | `runs/<model>_front/`: `log.txt`, `best.pt`, `last.pt`, `metrics.json`, `val_<view>_logits.npz` |

`train.py` runs on one GPU or under `torchrun`. It resumes from `last.pt` and uses validation front Top-1 for checkpoint selection and early stopping (patience 10). The best checkpoint is then scored on validation front, left and right.

## Model settings

| Model | Input | Init | Optimiser |
|---|---|---|---|
| I3D | 16 frames, Multi-VSL segment sampling, 224 crop, [-1, 1] | Kinetics `rgb_imagenet.pt` (piergiaj/pytorch-i3d) | AdamW 1e-4, wd 1e-4, cosine, 2-epoch warm-up, 40 epochs, 16/GPU |
| Swin3D-T | Same sampling, Kinetics mean/std | torchvision `swin3d_t` KINETICS400_V1 | AdamW 1e-4, wd 0.02, 40 epochs, 8/GPU |
| SPOTER | All frames (at most 256), body normalised by shoulder width, each hand in its own box, affine and speed augmentation | Scratch | AdamW 3e-4, 150 epochs, 64/GPU |

Every run uses bf16 autocast and gradient clipping at 1.0.

## Deviations

- **I3D and Swin3D-T start from Kinetics, not AUTSL.** Multi-VSL fine-tuned from AUTSL checkpoints, which are not available here.
- **SPOTER is batched with a padding mask, uses AdamW and uses a per-frame position embedding.** The official code uses batch size 1, SGD and one shared embedding.

## Running on several GPUs

`run_queue.sh` trains each job on every visible GPU through `torchrun --nproc_per_node <GPUs>` and
resumes from `runs/<job>/last.pt`, so it can run on any multi-GPU machine or cloud notebook:

```bash
bash run_queue.sh i3d                          # full data
bash run_queue.sh spoter:3 i3d:3 swin3d_t:3     # 3 clips per gloss (fixed step budget)
CUDA_VISIBLE_DEVICES=0,1 bash run_queue.sh spoter swin3d_t
```

The published runs used two 4×L4 machines. `../src/12a_baselines_retrain.ipynb` runs the whole sequence
and `../src/12b_baselines_evaluate.ipynb` reads the results.
