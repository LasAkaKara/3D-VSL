# Isolated Vietnamese Sign Language recognition by 3D template retrieval (COMP1682.3)

Three-camera recordings become quality-controlled 3D skeleton templates; a single-camera query is matched
against those templates projected to its viewpoint (channel-decomposed DTW with KISSME metrics). No classifier is
trained, so a new word is added by recording templates.

| Folder | What it is | Start with |
|---|---|---|
| `research/` | the method, dataset preparation and every experiment, as executed Jupyter notebooks | `research/README.md` |
| `web/` | **VSL Studio**, a local website: upload or live-camera recognition, add a word (1 or 3 cameras) | `web/README.md` |
| `paper/` | final paper (`paper.pdf`) and its figures | |
| `report/` | final report (`report.pdf`) and its figures | |
| `presentation/` | pitch deck: `pitch/index.html` (open in a browser) and `pitch_deck.pdf` | |

## Quick start (website on the included 20-word sample)

Linux or macOS, Python 3.11–3.13, `ffmpeg`/`ffprobe` and `g++` on `PATH`:

```bash
cd research
python3 -m venv .venv
.venv/bin/pip install -e ".[notebooks]"
.venv/bin/pip install -r ../web/packaging/requirements.txt
cd ..
research/.venv/bin/python web/download_models.py      # pose models, ~700 MB, SHA-256 checked
research/.venv/bin/python web/server.py --threads 4
```

Open <http://127.0.0.1:8765>. Upload a short video of one of the 20 sample words
(`web/data/sample-words.json`) or press **Start live camera**. GPU setup: `web/README.md`.

## Data: what is included and what is not

The project is built on **VSL400** (Nguyen Quoc & Šindelář, 2026; DOI 10.5281/zenodo.17943574). Its videos and
human-derived files are released under controlled access, and the VSL400 Data Usage Agreement forbids
redistributing them. This archive therefore contains **no VSL400 video, frame or metadata file**.

Included, so that the website runs after downloading the pose models (`web/download_models.py`: YOLOX-M and RTMW-X
from OpenMMLab, RTMW3D-X from its Hugging Face mirror; not stored in git because each is over 100 MB):

- `web/data/projected-sample/`: the deployed 3D library restricted to **20 words** (351 fused 3D skeleton templates,
  with precomputed views).
- `web/data/native-2d/`: the 2D library for the same 20 words (433 templates: features and 2D pose keypoints).

These are skeleton coordinates and numeric features only (no images, faces or video), kept to the minimum the demo
needs, as the agreement allows for derived data that cannot re-identify participants (§7). They must be cited as
VSL400 and must not be re-published. The metrics, calibration and scores are the deployed 400-word model's, so the
sample's recognition rate is higher than on the full vocabulary (fewer words to confuse).

To use the **full data**:

1. Request VSL400 access: complete the Data Usage Agreement (<https://zenodo.org/records/21366957>) and submit it
   through the access request on the dataset record (<https://doi.org/10.5281/zenodo.17943573>).
2. Put the zips in `research/data/VSL400/` (or set `VSL_DATA=/path/to/data`) and run the notebooks in
   `research/src/` (`research/README.md`).
3. Build the full website libraries from the research outputs (`web/README.md`, "Full 400-word libraries"). The
   website uses the full libraries automatically when they exist and the 20-word sample otherwise.

No personal recordings are included: the website starts with no added words and no stored queries.

The external test clips (QIPEDC, VieSign) are not included either; `research/src/04_external_corpora.ipynb`
downloads them from their sources and checks each SHA-256 against `research/manifests/external_v2.json`.
