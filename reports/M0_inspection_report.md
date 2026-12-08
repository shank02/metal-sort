# SteelSort Milestone 0: Dataset Inspection Report

## 1. Files found
`a1.zip` (11.85 GB, complete) contains 11,371 members, 13.55 GB uncompressed. No README or metadata inside.
- `a1/{train,val,test}/images/*.jpg` (JPEG, ~1.9 MB each; **not** PNG as the paper states)
- `a1/{train,val,test}/labels/*.txt` (YOLO segmentation polygons)
- `a1/{train,val,test}/videos/*.mp4` (7 videos: train 1-5, val, test; ~70-90 MB each)

| Split | Images | Labels | Runs | Notes |
|---|---|---|---|---|
| train | 3,831 | 3,812 | 5 (`a1_train1..5_#####`), 716-839 frames each, contiguous, no gaps | unlabeled = first/last 1-3 frames of each run |
| val | 907 | 900 | 3 runs concatenated in one sequence (boundaries near frames ~313, ~613) | unlabeled frames cluster at those boundaries |
| test | 956 | 945 | 3 runs concatenated (boundaries near ~303, ~620, 952+) | same pattern |

Unlabeled frames (no label file) are empty belt, not missing data. The loader treats them as zero instances.

## 2. What was extracted (`data/raw/`, originals untouched, byte-for-byte)
- **Train run 4, frames 396-545** (150 consecutive), images + labels.
- **Val, frames 150-179** (30 consecutive), images + labels (intended as held-out sequence).
- Provenance in `data/raw/extract_*.json`. Reproduce with `scripts/extract_subset.py`.

## 3. Usable frames and annotations
180 frames, 180 labels, **0 validation warnings** (no corrupt images, invalid or out-of-range polygons, zero-area polygons, unexpected classes). All images are **3840x2160** (paper says 3680x2160). 4,895 instances: **steel 4,253, copper 642** (13% copper). Per frame: train4 min 25 / mean 27.8 / max 31; val 22 / 24.2 / 25.

## 4. Annotation format (verified)
YOLO-seg: `class x1 y1 x2 y2 ...`, normalized, ~600 vertices per polygon (very dense outlines). Classes **1 = steel, 2 = copper only; background is implicit** (class 0 never appears). **No object IDs.** Overlays checked visually on 4 frames; outlines match the physical pieces.

## 5. Findings that change the plan
1. **Belt direction: top to bottom** in image coordinates. Median label-centroid shift **+13.7 px/frame in y**, ~0 in x (4,109 matches, IQR 9.7-17.1 px).
2. **Scale (measured):** belt width between the yellow rails is **3,736 px** (3 frames, train and val). With the Zenodo readme's 1.0 m belt: **~3,736 px/m**.
3. **Timing (inferred; supersedes my earlier note):** the readme states 0.4-0.5 m/s, 100 fps capture, and frames "extracted at 20 fps". Measured travel of 13.7 px = 3.67 mm per image implies a frame spacing of ~7-9 ms (about 100 fps) at that belt speed; at 50 ms the belt would be ~7 cm/s. So the images look **~10 ms apart (implied belt ~0.37 m/s)**, not 50 ms. Still unexplained: mp4 containers report 50 fps and their frame counts equal the image counts. Also: images are JPEG 3840x2160, not 3680x2160 as the readme says. a4/a5 are unlabeled per the readme.
4. **Pieces are large and heavily truncated by the field of view:** 1,284 of 4,168 instances (31%) touch the top or bottom edge. Centroids of partially visible objects are biased; the tracker/controller should use the leading edge or full-visibility events, not first-seen centroid.
5. **Objects are crumpled scrap pieces, not small shredded particles**; ~25-30 are visible per frame, spaced apart (a1 = spacing >= 1 cm). Good for tracking; actuator contention will come from density, not touching.

## 6. Storage
Raw extract 454 MB, 960x540 working set 129 MB (JPEG q95), figures 15.5 MB. SSD has 871 GB free. Archive remains the only full copy; nothing was deleted or moved.

## 7. Suitability
**Suitable** for tracking and the simulator: consecutive frames, dense clean masks, clear belt-axis motion (~14 px/frame), copper clearly distinguishable by color. Caveats: no track IDs (tracker evaluation must use sanity checks); physical scale and timing need an explicit assumption (item 2-3); controlled-lab imagery, so results will not transfer to real lines.

## Files
`scripts/` extract_subset.py, validate_and_manifest.py, visualize.py, motion_check.py, make_working_set.py; `steelsort/dataset.py` (validated loader); `data/manifest.{json,csv}`; `reports/figures/` (4 side-by-side overlays).
