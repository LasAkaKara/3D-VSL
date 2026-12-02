# VSL400 isolated-sign retrieval: research code

Quality-controlled 3D skeleton templates from three-camera recordings, matched to a single-camera query by
view-projected, channel-decomposed DTW with per-channel KISSME metrics, mirroring and hub correction. No
classifier is trained, so a word is added by enrolling templates.

The pipeline lives in the notebooks under `src/`: each step is written out in cells, with explanations and
worked examples. `vsl/` is a small library for what does not belong in a notebook cell.

```
research/
  src/              the pipeline and the experiments, as notebooks (below)
  vsl/              library: data paths and loading, protocols, C++ DTW kernels, the multi-GPU pose
                    runner, result tables, and reconstruct/ (multi-view geometry: cameras, triangulation,
                    source consensus, EKF/RTS fusion)
  reimplementation/ supervised baselines: SPOTER, I3D, Swin3D-T, pose DTW baselines
  reviews/          human review decisions the pipeline applies (camera mapping, fusion overrides, exposure)
  results/          small JSON results written by the notebooks
  scripts/          import_legacy_data.py (only for the machine that produced the published runs)
  data/             (git-ignored) VSL400 zips, poses, bank, artifacts; or set VSL_DATA
  archive/          (git-ignored) superseded scripts, experiments and logs, kept for provenance
```

## Notebooks

| Notebook | Contents |
|---|---|
| `00_setup` | install check, data layout, protocols |
| `01_dataset_prep` | VSL400 → poses → capture clocks → timing → plans → 3D reconstruction → bank status |
| `02_method` | the retrieval method: descriptor, projection and yaw, channels, DTW, KISSME, matrices, scoring, hub term, curation, configuration search, visibility gate, deployed scoring |
| `03_recognize_clip` | one video → five ranked glosses, step by step |
| `04_external_corpora` | QIPEDC / VieSign query set: selection rule, download and SHA-256 check against `manifests/external_v2.json`, pose |
| `05_main_results` | template budget (Table *budget*), side cameras (*side*), external corpora with paired bootstrap (*external*) |
| `06_reimplementation` | supervised and pose-DTW baselines (*classifiers*); `RETRAIN=True` retrains |
| `07a_ablation_buildup_design` | component build-up (*buildup*), design choices (*design*), bank size |
| `07b_ablation_negative` | negative results, missing-hand stress test and gate |

Notebooks 03–07 load the method with `%run -i ./02_method.ipynb`. Results are cached in `results/` and the
distance matrices in `data/artifacts/`; set `RECOMPUTE = True` in a notebook to rebuild them with its code.
The four test signers (012, 019, 020, 023) are never read; `vsl.protocols` refuses them.

## Data

`data/` is not included. VSL400 is controlled-access: complete the Data Usage Agreement
(<https://zenodo.org/records/21366957>) and request access on the dataset record
(<https://doi.org/10.5281/zenodo.17943573>); its terms forbid redistributing the videos or human-derived files.
Then place the zips in `data/VSL400/`, or point `VSL_DATA` at another folder:

```bash
VSL_DATA=/path/to/data jupyter lab src/
```

Without data, the notebooks still open with their saved outputs (tables, plots and numbers from the full runs);
figures that showed source video frames are removed from the submitted copies. `00_setup` checks the tools and
lists which data folders are present. To run the method itself without the data, use the website (`../web`), which
ships the same method with a 20-word skeleton sample.

## Install

```bash
cd research
python -m venv .venv
.venv/bin/pip install -e ".[notebooks]"          # numpy, scipy, opencv, jupyter, matplotlib
.venv/bin/pip install rtmlib "onnxruntime-gpu[cuda,cudnn]==1.30.0"    # pose, with its CUDA/cuDNN wheels
.venv/bin/pip install --force-reinstall --no-deps onnxruntime-gpu==1.30.0  # rtmlib pulls in CPU onnxruntime, which hides the GPU build
.venv/bin/pip install torch                       # batched GPU camera solver; baseline training
.venv/bin/python -m ipykernel install --user --name vsl
```

`g++` and `ffmpeg`/`ffprobe` must be on `PATH`. DTW kernels compile on first use into `~/.cache/vsl`. If ONNX
Runtime cannot load CUDA, add the CUDA and cuDNN library folders (e.g. a torch install's `nvidia/*/lib`) to
`LD_LIBRARY_PATH`.

## Dataset preparation on several GPUs

Put the VSL400 zips in `data/VSL400/` and run `01_dataset_prep` with `VSL_STEPS` set; by default it only walks through one take. Its settings cell reads environment
variables, so long runs can go headless:

```bash
# poses for every clip: 4 GPUs, 2 workers each
VSL_TAKES=all VSL_STEPS=index,pose VSL_GPUS=0,1,2,3 VSL_PER_GPU=2 \
  jupyter nbconvert --execute --to notebook --output prep_pose.ipynb src/01_dataset_prep.ipynb
# timing features and plans on 16 CPU workers
VSL_TAKES=all VSL_STEPS=features,plan VSL_WORKERS=16 jupyter nbconvert --execute --to notebook --output prep_plan.ipynb src/01_dataset_prep.ipynb
# reconstruction: one process per GPU, each a shard of the takes
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g VSL_TAKES=all VSL_STEPS=reconstruct VSL_SHARD=$g VSL_NUM_SHARDS=2 VSL_BATCH=32 \
  jupyter nbconvert --execute --to notebook --output prep_rec_$g.ipynb src/01_dataset_prep.ipynb & done
```

| Variable | Meaning (default) |
|---|---|
| `VSL_TAKES` | comma-separated takes, or `all` (three example takes) |
| `VSL_STEPS` | stages to run, any of `index,pose,features,plan,reconstruct` (empty: walk-through only, nothing written) |
| `VSL_GPUS`, `VSL_PER_GPU` | pose GPUs and workers per GPU (`0`, `1`) |
| `VSL_WORKERS`, `VSL_BATCH` | CPU processes; takes per batched camera solve (`8`, `32`) |
| `VSL_SHARD`, `VSL_NUM_SHARDS` | this process's share of the reconstruction (`0`, `1`) |
| `VSL_SOLVER` | `gpu` (torch, FP64) or `cpu` (scipy) |
| `VSL_POSE_PYTHON` | interpreter with rtmlib + onnxruntime-gpu for the pose workers |

Throughput reference: pose ≈ 25–30 frames/s per L4 GPU; the 9,714-take reconstruction took ≈ 3 h on 2×4×L4.
Checked against the published run on five takes, one of each outcome (usable, remapped cameras, reviewed
exclusion, motion-screen flag, held): identical plans (mapping, clocks, timing offsets, flags), identical bank
status, and 3D skeletons equal within 2e-10. Pose differs only by GPU numeric noise (median 0 px, 99th
percentile 1.3 px). After a multi-shard run, call `bank_index()` once (last cell of `01`).

## Notes on the paper's numbers

The notebooks report what this code produces. The paper's full-bank figures (93.4% in-domain, 41.7% / 51.3%
external) have no logged run behind them; the code gives the values in `05_main_results`.

## Protocols

| Name | Template bank and metric data | Queries |
|---|---|---|
| `ref19` | 19 reference signers | validation signers 013, 015, 016 |
| `dev` | 10 signers (001 003 004 007 008 009 010 018 021 025) | tune 002 011 022 026; report 006 014 024 027 028 |
| `swap` | the other 9 reference signers | the 10 dev database signers |

The external QIPEDC / VieSign query set (`data/external/v2`) is fetched by `04_external_corpora` from the pinned
manifest `manifests/external_v2.json` (source URL or Zenodo archive member and SHA-256 per clip); the source
inventories it was selected from are optional and only used to re-check the selection rule.
