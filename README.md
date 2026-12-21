# GeoVision Explorer

Fine-grained recognition of points of interest (restaurants, shops) in urban images and videos,
combining visual, textual (OCR) and temporal information.

Project for the course *Advanced Machine Learning and Computer Vision*.

- **Topic:** Real-Time Multimodal Point-of-Interest Recognition from Urban Videos
- **Reference paper:** TextInPlace (IROS 2025) — [arXiv](https://arxiv.org/abs/2503.06501) · [code](https://github.com/HqiTao/TextInPlace)
- **Research question:** does an adaptive fusion of visual, textual and temporal cues improve
  fine-grained POI recognition under occlusions and viewpoint changes?

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

```bash
python download_dataset.py          # downloads the MMS-VPR sample into data/mms_vpr
python prepare_dataset.py           # creates data/mms_reference and data/mms_test (split by condition)
python baseline_visual.py           # OpenCLIP baseline, saves results/baseline_visual.csv
python extract_frames.py data/videos/video1.mp4 --every 1.0   # extracts one frame per second
```

`prepare_dataset.py --split condition` (default): reference = day/sun and social photos 2019–2021,
test = night/rain and social photos 2022–2025. `--split alternate` (even/odd) is only a sanity
check: nearly identical images end up in both groups (data leakage).

The MMS-VPR sample is licensed CC BY-NC-SA 4.0 and is not included in the repository: everyone
downloads it with `download_dataset.py`.

## Results

### Visual-only baseline on the MMS-VPR sample (4 places, OpenCLIP ViT-B-32 laion2b_s34b_b79k)

| Split | Reference | Test | Top-1 | Recall@3 |
|---|---|---|---|---|
| condition (day → night/rain) | 23 | 37 | 0.892 (33/37) | 1.000 |
| alternate (even/odd) | 30 | 30 | 0.800 (24/30) | 1.000 |

### Visual-only baseline on 25 nearby places of the full MMS-VPR

```bash
python download_mms_subset.py      # downloads Images.tar.gz (2.1 GB), extracts 25 places, deletes the archive
python prepare_mms_subset.py       # split by source video/date, max 5 images per group
python baseline_visual.py --reference data/mms_full_reference --test data/mms_full_test --k 5 --out results/baseline_visual_mms25.csv
```

Places: crossroads N-1-\*, N-2-\*, N-3-\* and streets Eh-1-\*, Eh-2-\*, Eh-3-\* (first three rows of the map).
Most images are video frames (`IMG_0996_frame_155.jpg`): nearby frames are almost identical, so the
split groups them by source video (or by date, for social photos).

| Split | Reference | Test | Top-1 | Recall@5 |
|---|---|---|---|---|
| by video/date (no leakage) | 1732 | 805 | **0.481** | 0.793 |
| random by image (`--random`, with leakage) | 1764 | 773 | 0.580 | 0.865 |

- The random split inflates accuracy by about 10 points: the official benchmark uses a random
  80/20 split (CLIP 0.885 on 208 places, with a trained classifier), so the numbers are not
  directly comparable.
- The top1–top2 margin is a useful uncertainty signal: median 0.033 on correct predictions,
  0.013 on wrong ones. Answering only on the 50% most confident images raises accuracy to
  0.622, on the 25% to 0.761.
- The images are 256 px wide: fine for visual recognition, not for reading signs with OCR.
  OCR needs our own full-resolution videos.

With 4 classes and 30–37 images, the sample numbers only serve to check the pipeline.

### Rome shops — outing 1 (2 December, day)

```bash
python prepare_rome.py      # photos -> data/rome_reference, video frames (1 every 0.5 s) -> data/rome_test
python baseline_visual.py --reference data/rome_reference --test data/rome_test --k 3 --scoring centered --out results/rome_visual_centered.csv
python baseline_ocr.py      # EasyOCR + matching against annotations/poi_names.csv
python fusion_fixed.py      # fixed-weight fusion ("centered" visual), weight chosen leave-one-video-out
```

Annotations: `annotations/rome_day1.csv` (file -> shop) and `annotations/poi_names.csv` (names and
sign keywords). Database: 15 shops with reference photos (39 photos; the Pezzotti bar and ice-cream
shop are the same place, P04). Test: 400 frames from 15 videos of 12 shops. Calzedonia (P01) only has
the video and is used as an "unknown" shop.

| Method | Top-1 | Notes |
|---|---|---|
| A. Visual-only (OpenCLIP, max) | 0.820 (328/400) | Recall@3 0.920; majority vote per video: 15/15 |
| A'. Visual-only (OpenCLIP, centered) | 0.840 (336/400) | Recall@3 0.955; errors towards Il Fagottino from 47 to 19 |
| B. OCR-only (EasyOCR + fuzzy matching) | 0.600 (240/400) | answers on 65% of frames; when it answers it is right 92.3% of the time |
| C. Fixed fusion (max visual), alpha leave-one-video-out | 0.887 | |
| C'. Fixed fusion (centered visual), alpha = 0.5 | 0.868 | |
| C'. Fixed fusion (centered visual), alpha leave-one-video-out | **0.915** | chosen alpha = 0.1 for every video; 15/15 videos with majority vote |

Fusion: `P = alpha * softmax(sim/0.01) + (1 - alpha) * softmax(score_ocr)`. When OCR reads no name,
the text part is uniform and the decision is left to the visual part. The weight alpha is chosen
leave-one-video-out (for each video, the best on the other 14), so not on the test.

#### The Il Fagottino problem (hubness)

With the "max" score, 47 of 72 visual errors went to Il Fagottino (P07). Cause: 3 of its 4 reference
photos are among the most "generic" of the album (wide shots with trees, sidewalk and other shops),
so they resemble many facades and attract uncertain frames. This is the phenomenon known as
*hubness* in similarity search.

Scoring methods compared (`--scoring`; all use only the reference photos, never the test):

| Scoring | Rome (15 shops) | MMS-VPR (25 places) | Errors towards P07 |
|---|---|---|---|
| max (baseline) | 0.820 | 0.481 | 47 |
| mean (one prototype per shop) | 0.733 | 0.358 | 69 |
| **centered** (subtracts the mean embedding of the album) | **0.840** | 0.475 | 19 |
| csls (subtracts the "genericness" of each photo) | 0.715 | 0.481 | 12 |

"centered" is the best on Rome and practically neutral on MMS-VPR: it is the default of `fusion_fixed.py`.
Caution: the choice among the 4 methods was made looking at the Rome test; it must be confirmed on
the night footage. CSLS almost removes the errors towards P07 but creates others towards other shops.

Observations:
- The two methods fail on different cases: in 32 frames OCR is right and the (max) visual is wrong.
- Fixed fusion with softmax already adapts partly by itself: if OCR reads nothing, only the visual
  part counts. The adaptive method (Experiment D) must therefore beat 0.915, not 0.840.
- Remaining errors with fusion (34): now spread over several shops, none dominates.
- OCR errors: signs with stylised or slanted letters are not read (Bonellino P17, Il Cannolo
  Siciliano P18); words shared by several shops ("gastronomia") cause confusion.
- "Moca" on the Pezzotti bar sign is the coffee brand, not the shop name: supplier logos can
  appear on several shops and mislead OCR.
- For Calzedonia (unknown) the visual score is lower (median 0.638 against 0.733 for known
  shops): a threshold can help reject unknown shops.
- Photos and videos come from the same outing: optimistic results. The final evaluation must use
  the night footage or another day as the test.

Of the 4 errors of the condition split, 3 have a top1–top2 margin of about 0.01: a first hint that
the margin can serve as an uncertainty signal for adaptive fusion.
Per-image details in `results/`.

### Zone 2 (university) — generalisation test on a new street

Method **frozen from zone 1** (no parameter chosen on zone 2): OpenCLIP "centered" + OCR,
fixed fusion with alpha = 0.10. Database = photos + day video frames (9 Dec, 11 shops,
162 images); test = night video frames (6 Dec, 121 images of 9 shops) + 11 images of a
billboard (not a shop). Annotations: `annotations/rome_zone2.csv` (segments with t_start/t_end
checked frame by frame, every 0.5 s), names: `annotations/poi_names_zone2.csv`.

```bash
python prepare_zone2.py     # extracts the frames from the 4K videos (about 6 minutes)
python evaluate_zone2.py    # results in results/zone2_eval.csv
```

| Method | Night top-1 (zone 2) | Before revising the segments |
|---|---|---|
| Visual only (centered) | **0.545** | 0.375 |
| OCR only | 0.149 (reads a name in 19% of frames, right in 78% of those) | 0.120 |
| Fixed fusion alpha = 0.10 | **0.529** | 0.365 |
| Oracle (visual or OCR right) | 0.579 | 0.417 |
| Majority vote per segment | 7/13 | 5/12 |

Chance level: 1/11 = 0.09. For comparison, on the zone 1 night CLIP reaches 0.726.

What we see:
- **Labels mattered a lot**: the first draft of the segments included sidewalk and nearby shops.
  Restricting the segments to the frames where the shop is really visible raises the visual score
  from 0.375 to 0.545. Segment P21 (Libreria Universitaria) is excluded: the same shot contains the
  "Caffè" sign of the bar-tobacconist P22 (registered as On The Road Immobiliare S.r.l.), so a known
  and an unknown shop appear together.
- **A drop of about 18 points remains compared with zone 1**: much darker night videos (mean
  brightness about 45 of 255), oblique shots while walking, closed shutters (Bar Pasticceria
  P28: 0/8, Solo Pizza P30: 0/7).
- **A new "magnet" shop**: many errors go to Fabula Pâtisserie (P31), like Il Fagottino in
  zone 1. "centered" is not enough to remove it completely.
- **Fusion does not help at night**: OCR reads a name in only 19% of frames, so the visual part
  almost always decides; with alpha = 0.10 fusion actually loses 1–2 points.
- **Open-set**: the fusion confidence separates the billboard from the shops poorly (AUROC 0.64 on
  only 11 unknown images): a better signal than confidence alone is needed.

Analysis (not results, because it looks at the test): with the "max" score the visual part drops to
0.372, so the zone 1 "centered" correction helps here too (+17 points); alpha between 0.2 and 0.4
would give 0.554, i.e. the zone 1 alpha leans a bit too much towards text for the night.

## Video demo with boxes (`demo_live.py`)

```bash
python demo_live.py --video data/rome/night1_2026-12-04_raw/IMG_9130.MOV   # night: Pane & Vino, Garden Bar
python demo_live.py --video data/rome/day1_2026-12-02_raw/IMG_9041.MOV     # day: 3 shops in a pan
python demo_live.py --video ... --render-only    # only redraws the graphics from the cached analysis
```

One frame every 0.5 s goes through the project pipeline (CLIP centered on photos + day frames,
OCR, SIFT + RANSAC, fusion alpha = 0.1). A shop gets a box only with **localised** evidence: a sign
read unambiguously (OCR confidence ≥ 0.3) or ≥ 20 RANSAC inliers falling on the sign area of the
reference photo. Tracking: the box appears after 2 confirmations out of 3 samples, moves smoothly
and fades when the shop leaves the frame. Signs that are read but not in the database are shown as
"Not in database". Offline analysis (~1 minute per 20 s of video on the Mac); if the video is a day
video, its frames are removed from the database.
Output: `results/demo_live_<video>.mp4` (H.264). `demo_video.py` is the previous version.

## Advanced demo (notebook 03)

`03_geovision_explorer_advanced_demo.ipynb` brings the adaptive fusion of notebook 02 to **raw videos**:
CLIP + DINOv2 + EasyOCR + SIFT/RANSAC → adaptive fusion → temporal averaging (N = 5) → rejection of
unknown shops → prediction, confidence, cues and annotated video. No ground truth during inference;
fusion and open-set threshold trained/calibrated on day data only. Details, results and status in
[ADVANCED_DEMO.md](ADVANCED_DEMO.md).

```bash
python3 -m pip install -r requirements_advanced.txt
python3 run_advanced_demo.py --video data/rome/night1_2026-12-04_raw/IMG_9115.MOV
```

Code: `geovision_engine.py` (engine), `geovision_experiments.py` (training and evaluation),
`geovision_render.py` (video), `run_advanced_demo.py`, `webcam_demo.py`. Outputs in `results/advanced_demo/`
(not versioned: the models rebuild themselves in about 1 minute if missing).

## Error analysis, text and ORB vs SIFT (notebook 11)

`11_analisi_errori.ipynb` collects the analyses made **after** the method was frozen, on zone 1 only. The frozen
system does not change and Piazza Bologna is not read.

**To read the results** just open the notebook and run all cells: it uses tables and figures already in the
repository, with no videos or models. Notes for the report and slides: `results/analisi_errori/NOTE_relazione_e_slide.md`.

**To redo the computations** you also need the local data and caches (`data/`, `results/open_world/cache/`,
`results/advanced_demo/`), which are not on GitHub. The commands, in order, are in the first cell of the notebook.

| Script | What it does | Tables |
|---|---|---|
| `geovision_text_ocr.py`, `geovision_errors_data.py` | photo readings and shared scores | local caches |
| `geovision_errors.py`, `geovision_errors_visual.py` | error analysis and visual check | `results/analisi_errori/` |
| `geovision_text_analysis.py` | re-ranking inspired by TextInPlace | `results/testo_riferimenti/` |
| `geovision_orb.py` | ORB vs SIFT | `results/orb_sift/` |
| `geovision_data_conditions.py` | data available for metric learning | `results/fase_E/` |
| `geovision_errors_figures.py` | figures | `results/analisi_errori/figure/` |

`annotations/controllo_visivo_testo.csv` was checked row by row by the group, together.
Frames, examples and contact sheets show passers-by and licence plates: they stay on our computers, never on GitHub (public repository).

## Structure

```
geovision-explorer/
├── data/                 # not versioned, see data/README.md
├── results/              # experiment outputs (CSV)
├── download_dataset.py         # MMS-VPR sample (4 places)
├── prepare_dataset.py
├── download_mms_subset.py      # 25 places from the full MMS-VPR
├── prepare_mms_subset.py
├── baseline_visual.py
└── extract_frames.py
```

## Status

| Phase | Description | Status |
|---|---|---|
| 1 | Visual-only baseline (OpenCLIP) on MMS-VPR | done |
| 2 | Shop dataset (split by session) | done: zone 1 day + night, zone 2, Piazza Bologna |
| 3 | Improving the visual baseline | done: "centered" scoring, CLIP + DINOv2 |
| 4 | OCR-only baseline | done |
| 5 | Fixed-weight fusion | done (0.915 by day, 0.71 at night) |
| 6 | Adaptive fusion (contribution) | done (0.856 at night, 0.866 with temporal smoothing) |
| 7 | Open-set rejection, hybrid system with OpenStreetMap | done (notebooks 03, 04, 08) |
| 8 | Sealed test in Piazza Bologna | done once on 14/12 (notebook 09) |
| 9 | Demo, error analysis, TextInPlace comparison | done (notebooks 10, 11) |

## Team

Indicative split: dataset and annotations · visual recognition · OCR and fusion · video and evaluation.
