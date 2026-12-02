# External test plan: what overlaps with VSL400 and how to use it

**Drafted:** 26 November 2026. Survey of local sources. Test B is done (section 2); tests A, C and D are not started.

The current external test is 40 clips (20 QIPEDC + 20 VieSign, 20 glosses; see [RESULTS.md](RESULTS.md)). With one query worth 2.5 points, it cannot separate models that differ by a few queries. Four larger sources are available.

## 1. What overlaps

Labels are matched exactly after Unicode NFC, lower-casing, whitespace and VieSign underscore normalization, as in `external_queries_v1`.

| Source | VSL400 glosses covered | Clips | Signers | Status |
|---|---:|---:|---|---|
| VSL400 reserved test signers (012, 019, 020, 023) | 400 | 3,484 per view | 4 | On disk, never scored |
| QIPEDC dictionary (SignConnect mirror) | 131 | 227 | Dictionary signers; 46 glosses have North/Central/South variants (B/T/N) | Inventory on disk; 20 clips downloaded |
| VieSign SI447 (VieSign10K archive) | 92 | 808 | 31 | Inventory on disk; 20 clips downloaded; 331 MB to fetch the rest |
| QIPEDC ∪ VieSign | 177 (46 in both) | 1,035 | | |
| Multi-VSL (`Videos_demo/` is a 1,000-clip sample) | Unknown: numeric labels | 1,000 local; about 84,000 in the full release | 30 | Needs a label-to-gloss mapping |

### 1.1 QIPEDC

- 131 of its 3,314 labels match: 81 have one video, 46 have three regional variants and 4 have two.
- Treat the regional variants as separate queries but report them grouped. A Southern variant can be a different sign from the one VSL400 recorded.

### 1.2 VieSign SI447

- 95 labels match. Removing recordings that are QIPEDC videos (IDs found in the QIPEDC inventory, as the pilot did) leaves 92 labels and 808 recordings from 31 signers.
- Each label has 1 to 24 recordings (median 8). Report per-label averages next to per-clip accuracy so the common labels don't dominate.
- ID prefixes: VTV 575, A 140, B 48, Y 24, T 21. These are probably different recording sources, so report per prefix as well.

### 1.3 Near-matches needing a human decision

14 unmatched VSL400 glosses have a near-identical label elsewhere:

- **Probably the same sign, include after a visual check:** bàn phím (máy vi tính), chú (người), cái chảo / ghế / kéo / nồi / áo → chảo / ghế / kéo / nồi / áo, trung quốc (nước trung quốc).
- **Different meaning, exclude:** anh → anh (nước Anh), the country, not "older brother"; màu vàng → vàng (kim loại), meaning gold; tháng chín / năm / tám → chín / năm / tám, the numbers; quen → người quen.

### 1.4 Multi-VSL and `Videos_demo`

- **A separate corpus.** `Videos_demo/` holds 1,000 Multi-VSL clips: 1,000 numeric classes, 30 signers, center/left/right views. A frame comparison for one sign, Bàn phím, shows different people in a different studio (white wall, against VSL400's green screen) performing the same sign. So Multi-VSL is an independent corpus with an overlapping vocabulary, not a copy of VSL400.
- **The class numbering is not VSL400's.** Full-data Swin3D-T predicts VSL400 label *i* for Multi-VSL class *i* on only 0.2% of the 430 clips with class < 400.
- **Some classes map cleanly.** In 31 of the 276 classes with two or more demo clips, Swin3D-T gives the same gloss at least twice. Examples: 597 → Bàn phím (3 of 4 clips, confidence 0.86–1.0), 332 → Bút chì, 697 → Bơi lội, 585 → Vở, 821 → Gió. VSL400's 400 glosses look like a subset of Multi-VSL's 1,000, in a different order.
- **No gloss names locally.** The repository (`Multi-VSL_WACV_2025/data/`) has no gloss names, only file names and class numbers. The pilot excluded Multi-VSL for this reason.
- **Too sparse to map from.** `Videos_demo` has about one clip per class, too few to build a mapping from.

## 2. Proposed tests

### Test A: VSL400 reserved test signers (in-domain, final)

- **What:** score every saved checkpoint once on signers 012, 019, 020 and 023, all three views. This is the number a paper reports; the validation scores so far were also used for checkpoint selection.
- **Cost:** 10,452 clips per model. None have been preprocessed yet (0 in `data/rgb/`, 0 in `data/poses.npz`), so pose extraction and RGB cropping come first, like train and val.
- **Rule:** run it once, after every model and setting is frozen.

### Test B: External v2, all exact QIPEDC and VieSign overlap

- **Queries:** 1,035 queries over 177 glosses, about 26 times the current test.
- **Pipeline:** reuses `external_queries_v1`'s acquisition (pinned URLs, hashes, ZIP byte ranges) and `research/reimplementation/external_test.py` (RTMW poses → `to54`, keypoint crop → 256×256 RGB).
- **Reporting:**
  - Rank over all 400 labels, and over the 177 overlapping labels.
  - Break results down per source, per VieSign prefix, and with or without QIPEDC regional variants.
  - Give per-clip and per-label accuracy, with signer-grouped bootstrap confidence intervals.
  - Report the original 40 queries separately: they were inspected during development, so they are not clean.
- **Sign equivalence:** generate contact sheets (`review.py` already does this) for all 177 glosses, and have a VSL signer flag mismatches. Report all glosses and the verified subset.
- **Downloaded (26 November):** `research/experiments/external_queries_v2/acquire.py` → `research/data/work/external_queries_v2/`.
  - Contents: 1,034 clips (226 QIPEDC, 808 VieSign), 177 labels, 455 MB; manifest in `acquisition.json`.
  - QIPEDC has 226 clips, not 227, because the inventory lists D0002 twice.
  - Checks: every clip decodes, every VieSign member matched its archive CRC, the 40 v1 clips are byte-identical, and no two clips share a hash.
  - Formats: QIPEDC is 1280×720 at 30 fps (6 clips at 24). VieSign sizes vary from 4K to roughly 480×450 crops, at 25 fps (570 clips), 30 fps (234) or 24 fps (4).
- **Done (27 November):** all 1,034 clips have valid RTMW poses, and every model and DTW gallery is scored. Results are in [RESULTS.md](RESULTS.md#external-test-v2-every-qipedc-and-viesign-match-1034-clips).

### Test C: Multi-VSL cross-studio

This is the best match in recording style, with 30 new signers and three views, but it needs a gloss mapping first. In order of preference:

1. **Find an official label list:** in the Google Drive release folder, the paper's supplement, or by asking the authors.
2. **Otherwise, infer the mapping without biasing the test:**
   - Download Multi-VSL's train signers for the center view.
   - Assign each class to a VSL400 gloss by majority vote of DTW and the pose models, requiring a clear margin.
   - Confirm each assignment visually against a VSL400 reference.
   - Score the models only on Multi-VSL's test signers.
   - Caveat: the voting models are among those tested, so classes they can't recognize at all are under-represented. Keep a list of rejected classes.
3. **Use the unmatched classes too:** the roughly 600 Multi-VSL classes not in VSL400 become an open-set test, measuring whether a model can say "unknown sign" (score threshold, AUROC).

### Test D: Open-set on QIPEDC (optional)

The 3,183 QIPEDC labels outside VSL400 give a second unknown-sign set for the same rejection metric, from a different source.

## 3. Recommended order

1. **Test B now.** It needs no new decisions beyond the download, and the inventories, scripts and scorer already exist.
2. **Look for the Multi-VSL label list** in the Drive release (a small metadata download). Plan Test C only once it is clear whether a mapping exists.
3. **Run Test A last,** once, when every model is frozen.

## 4. Downloads that need approval

- QIPEDC: about 227 videos (~120 MB) from the pinned SignConnect Hugging Face mirror.
- VieSign: 808 members (331 MB) by byte range from the Zenodo VieSign10K archive.
- Multi-VSL: first the metadata only, from the Google Drive folder in `Multi-VSL_WACV_2025/README.md`; then, depending on the mapping route, the train and test signers' center-view videos (size unknown until listed).

The survey scripts are in the session scratchpad: `demo_map.py` and its output in `demo/`, and the frame comparison `cmp/banphim_006.jpg`.
