# Decisions and assumptions (use in the talk)

## M0
- **Dataset:** SteelDS subset a1 (copper vs steel, spaced pieces). Why: real conveyor video of the exact materials Möbius recovers; labeled; CC BY 4.0. RGB is a proxy for material identity, not a production sensor.
- **Extraction:** one 150-frame train window (run 4) + 30 val frames; zip read selectively, labels byte-identical. Why: disk/time; frames at ~14 px apart are near-duplicates.
- **Split rule:** by run, never random frames.
- **Scale/time (inferred):** px_per_m = 3736 (rail-to-rail, assumes 1.0 m belt). Image spacing ~10 ms (~100 fps) inferred from 13.7 px/frame vs readme belt speed 0.4-0.5 m/s; the readme's '20 fps' does not fit. Belt speed is a simulation parameter; frame interval is derived as dt = d / v. Consequence for the talk: model inference rate, not camera rate, sets perception cadence.
- **Unlabeled frames = empty belt.**

## M1

### Interfaces
- `Perception` is a `Protocol` (one `detect(frame, timestamp_s) -> list[Detection]`). Oracle, synthetic, and future model modes all satisfy it. Detections carry a `source` tag so logs/UI cannot confuse oracle replay with inference.
- Pixel-only coordinate space on the raw 3840x2160 image. Labels are normalized, so the working-set resolution does not leak into the stack.

### Scale and time model (`steelsort/config.py`)
- Validated by Pydantic; loaded from `configs/default.yaml`. All physical numbers are assumptions.
- `frame_dt_s = (belt_travel_px_per_frame / px_per_m) / belt_speed_m_s`. Belt speed is the parameter, dt is derived. At defaults (13.7 px/frame, 3736 px/m, 0.37 m/s) dt ≈ 9.9 ms — matching the implied ~10 ms spacing.
- Geometry (`observation_line_frac`, `actuator_line_frac`) is fraction-of-height so the same config works at raw and working-set resolutions.

### Perception modes
- **Oracle (`OraclePerception`):** scales normalized polygons to pixels; confidence 1.0. Always tagged `source="oracle"`.
- **Synthetic noise (`SyntheticNoisyPerception`):** seeded wrapper. Per-detection: drop, class flip, confidence Gaussian, localization shift; per-frame: one spurious detection with mid-low confidence. RNG keyed on `(seed, frame_index)` so replay is bit-identical and independent of call order.
- Trained model deferred to Mode B (after M2 gate).

### Tracker (`steelsort/tracking/tracker.py`)
- Greedy gated nearest-neighbour association on predicted centroids, with a constant-velocity prior along the belt (y+). Why greedy, not Hungarian: a1 pieces are physically separated (spacing ≥ 1 cm), so the matching problem is well-conditioned; greedy keeps the code short and the dependency set small.
- Constant velocity updated by EMA (α=0.5) to absorb centroid wobble on truncated objects.
- Track class = argmax of a per-class confidence-sum vote. Robust to occasional misclassifications, which matters for synthetic error and Mode B.
- `max_missed_frames` bridges brief misses; `min_hits_to_confirm` suppresses one-frame flashes.
- Ambiguous associations (chosen distance close to runner-up) are logged, not suppressed. Useful for the talk.

### Validation (no GT IDs available)
- `tests/` has 30 passing tests: dataset loader (malformed, out-of-range, missing-file cases + a real-data M0 numbers check), config (defaults, dt scaling, YAML load), perception (oracle, synthetic determinism/flipping/divergence), tracker (single-object stability, bridging, retirement, entry/exit, two-object separation, class voting, deterministic replay).
- On the real 150-frame train4 window the tracker reports 61 confirmed tracks (56 steel + 5 copper ≈ 8% copper, consistent with the dataset's 13% copper instance share), median track length 65.5 frames, 1 ambiguous association. Visual check: `reports/figures/tracks_train4/montage.jpg` + per-frame overlays.

### Known limitations (flag to ask-back from an ML engineer)
- Vertex-mean centroid is biased for heavily truncated objects (~31% of instances touch a frame edge). M2 controller uses the leading edge for decisions, not the centroid.
- No GT track IDs, so association recall can't be scored — we rely on sanity checks.
- Greedy NN can thrash if pieces ever touch; the a1 spacing guarantee is what lets us get away with it.
- Scale and frame spacing are assumptions; both are config values.

## M2

### Timing model (one clock)
- Frame capture time: `i * frame_dt_s` where `frame_dt_s = (px_per_frame / px_per_m) / belt_speed_m_s`.
- `decision_t_s = frame_capture_t_s + inference_latency_s + comm_latency_s` (one consistent clock; elapsed time never counted twice).
- `t_enter_zone_s = capture_t + (actuator_y_px - leading_edge_y_px) / belt_speed_px_s`
- `t_exit_zone_s = capture_t + (actuator_y_px - trailing_edge_y_px) / belt_speed_px_s`
- `fire_t_s = max(t_enter_zone_s, decision_t_s + actuator_response_s)`
- Margin = `t_exit_zone_s - fire_t_s - actuator.duration_s`; scheduled iff margin ≥ 0.

### Frame-rate / inference-latency link
- `effective_processing_period_s = max(frame_dt_s, inference + comm)`.
- `frame_skip = ceil(effective_processing_period_s / frame_dt_s)`.
- Simulator processes every `k`-th camera frame; others are logged `frame_dropped`. At defaults (dt≈9.9 ms, inf+comm=17 ms), `k=2`. At belt 1.5 m/s, dt≈2.4 ms → `k=7` and recovery drops because the controller only sees ~1/7 of frames — exactly the story the headline M3 plot must tell.

### Decision point and duplicate-scheduling guard
- A track must be `confirmed` and have `hits ≥ min_decision_hits`.
- `require_full_visibility_for_decision` defers the commit until `trailing_edge_y_px ≥ truncation_margin_px`, defeating the M0 centroid-truncation bias for objects entering the frame.
- Each track commits exactly one decision: the controller keeps a `TrackState.outcome`, and `_decide` runs only while `outcome == "pending"`. No track can be scheduled twice.

### Three separate outcome axes (never conflated)
- **Scheduling outcome:** `scheduled | rejected | missed_deadline | conflict | never_decided` — pure controller.
- **Classification correctness:** aggregated (tracker-voted) class vs. ground-truth majority class on the linked GT track. Computed in `simulate.py`, not the controller.
- **Simulated physical outcome:** per scheduled fire, cross-reference the ground-truth leading/trailing edge against the pulse `[fire_t, fire_t + duration]` using the belt speed. Recovery/purity use this axis.

### Conflict policy
- First-deadline-first by construction: the earlier `fire_t_s` wins by being inserted first; a later request overlapping any busy interval `[fire, fire + duration + cooldown]` is rejected with `schedule_conflict` and the conflicting track id logged.
- Deterministic: the controller processes tracks in the fixed order the tracker returned them; identical config + identical sequence → identical schedule.

### Confidence threshold on raw perception (not class vote)
- `Track.confidence` as implemented is a class-consensus ratio (1.0 for single-class tracks); thresholding that is meaningless. The controller thresholds the **current detection's** confidence instead — matches the spec's "best observation" option and makes the knob meaningful for synthetic/Mode B perception.

### Interview-worthy numbers (default config, train4 frames 396-545)
- Belt 0.37 m/s, dt=9.91 ms, frame_skip=2, 75/150 frames processed. 5 GT copper / 61 GT steel. Scheduling: 3 scheduled, 1 conflict, 52 rejected (steel), 10 never_decided. **Copper recovery 60% (3/5), steel loss 0%, steel-stream purity 96.8%**. Classification accuracy 100% on decided tracks.
- Belt 1.5 m/s, dt=2.44 ms, frame_skip=7. Copper recovery drops to **40% (2/5)**: 2 scheduled, 4 conflicts, 2 missed deadlines, 14 never_decided — the latency envelope at work.

### Worked example: copper track #2 (default config)
- Observed over 33 of 150 frames (frame_skip=2). Hits=1 at frame 396 (not confirmed yet), hits=2 at frame 398 → confirmed, trailing edge at y=1157 (well past the 2 px truncation margin), decision committed on frame 398 at `sim_t = 19.82 ms`.
- `decision_t_s = 36.8 ms`, `t_enter_zone = 242.6 ms`, `t_exit_zone = 511.0 ms`, hit window = **268 ms**. `fire_t_s = 242.6 ms` (hit-window-limited, not latency-limited), margin **248 ms**. Scheduled; the simulated physical check confirms the pulse hit the ground-truth copper leading edge.

### Known limitations (for the talk)
- Single nozzle, full belt width: real sortation uses nozzle banks and lateral zones.
- No value-weighted priority (would change the conflict policy).
- `comm_latency` is a single scalar; a real bus has jitter.
- Linking sim tracks to GT tracks for scoring is spatial-NN at the first processed frame; in the clean-oracle default case this is tautologically perfect, but it would merit re-examination under heavy localization noise in Mode B.

## M3

### Proxy-model benchmark (MEASURED)
- YOLO11n-seg @ 640 px on MPS, 8 warmup + 40 measured, `torch.mps.synchronize()` per call. p50/p95/p99 by stage: preprocess 1.3/2.3/2.5 ms, **inference 5.0/5.6/5.8 ms**, postprocess 14.0/17.4/19.0 ms, total 43/51/51 ms. Stated plainly in `reports/eval/INTERPRETATION.md` that this is a PROXY: the model has never seen SteelDS.
- Why not ONNX comparison: the spec allows comparing ORT vs. PyTorch "only with the same weights and equivalent preprocessing"; we have no SteelDS weights yet, so ORT parity is deferred to Mode B.

### Experiments (all from `steelsort/eval/experiments.sweep`, deterministic, seeded)
- **E1 Belt speed** (0.2 → 2.5 m/s, default latency): recovery 80 % → 20 %; purity 98.4 % → 93.8 %. `frame_skip` grows from 1 → 12 as `d/v` falls below the processing period (17 ms).
- **E2 Perception errors** (synthetic, coupled miss_prob + class_confusion + 4 px loc noise + 0.05 conf noise, 7 points): recovery collapses to 0 % at any noise above zero while classification accuracy decays gracefully — steel loss rises 1.6 % → 20 %. The failure is *silent* (contamination), which is the real talking point.
- **E3 Cooldown** (belt 1.2 m/s, 0 → 200 ms): 5 copper is too sparse to see monotone decline; the plot shows the one measurable step at 0 ms (3 scheduled) vs. ≥5 ms (2 scheduled). Flagged as a small-sample artefact.
- **E4 Latency envelope (HEADLINE)** (8 belts × 7 latencies, 56 runs): max sustainable belt for recovery ≥ 60 % and miss ≤ 10 % sits at 0.6 m/s across the 5–100 ms range on this sequence. The envelope is flat because the observation-to-actuator distance gives ~290 ms of lead time at 0.6 m/s — orders of magnitude more than any latency tested. **The binding constraint is perception cadence (`frame_skip`), not the fire-time deadline**. Shortening the camera-to-actuator distance would make the envelope steeper — one config change away.

### What an ML engineer would reasonably challenge
- Only 5 GT copper objects in the window → 20-pp resolution. Longer window is cheap via `scripts/extract_subset.py`.
- E2 couples `miss_prob` and `class_confusion`; sweeping each independently would be more diagnostic.
- Postprocess dominates the measured proxy benchmark; it's a predictor API choice, not a lower bound on what a tight engine would show.
- Latency envelope flatness is a geometry artefact of our chosen observation/actuator lines (0.35 / 0.85 of image height); moving those changes the story.

### Reproduce
```
.venv/bin/python -m steelsort.evaluate --out reports/eval
```
Each JSON includes the override set and a full `config_snapshot`, so any single row can be reproduced by piping the snapshot back into `run_simulation`.

## M4

### Architecture
- `steelsort/api/` is a thin layer: `schemas.py` (Pydantic request/response), `services.py` (all logic, calls only core modules), `app.py` (routing + validation). Simulation logic stays **completely** independent of FastAPI; `services.submit_run` is a plain function that could be invoked from a notebook with no HTTP in sight.
- No SQLite. Runs persist as `reports/api_runs/{run_id}.json`. Each record contains the full `config_snapshot`, so a single row is reproducible by piping it back into `SimulationConfig.model_validate` + `run_simulation`.
- Simulations complete in ~1 s for 150 frames at defaults; synchronous endpoints are fine. No job queue needed.

### Endpoints
- `GET /api/health` → `{"status":"ok","service":"steelsort","version":"0.1.0"}`
- `GET /api/dataset` → list of `(split, run, start, count)` sequences inferred from `data/raw/a1/*/images/*.jpg`; class map; px_per_m.
- `GET /api/frames/{frame_id}` → image metadata + oracle detections (bbox, centroid, leading edge, class name, source="oracle"). Image bytes at `GET /api/frames/{frame_id}/image`.
- `POST /api/simulation/run` → accepts `{run, start, count, overrides}` (dotted overrides mirror the CLI `--set`). Runs synchronously, persists summary, returns `{run_id, summary, config_snapshot, created_at}`. Unknown override paths → 422.
- `GET /api/simulation/{run_id}` and `GET /api/simulation` (listing).
- `GET /api/metrics` and `GET /api/benchmarks` → serve `reports/eval/metrics.json` and `benchmark.json` read-only, with notes that distinguish MEASURED (benchmark) from SIMULATED (sweep results).

### Smoke test (real server, port 8765)
- `/api/dataset` lists train4 (150 frames) + val (30 frames).
- `/api/frames/a1_train4_00396` returns 30 detections.
- `POST /api/simulation/run` with `belt=0.6`, count=60 → copper_recovery 0.75, purity 0.975, run_id persisted and retrievable.
- `/api/metrics` + `/api/benchmarks` serve the M3 files with the correct notes.

### Measured-vs-simulated
- Every endpoint's note field says which numbers are measured on hardware vs. simulated from config. No endpoint leaks a measured latency without attribution.

### Fallback if time ran short
- Not needed. The precompute-and-serve-read-only plan was already available (`reports/eval/*.json` is what `/api/metrics` and `/api/benchmarks` serve).

## M5

### Stack
- Vite + React 18 + TypeScript + Tailwind CSS. Recharts for plots (one dependency; still "no component libraries" for the UI chrome). No router (single page, three tabs via local state).
- Lives under `web/`. Dev: `npm install && npm run dev` (on :5173). Prod: `npm run build && npm run preview` (on :4173). FastAPI CORS was extended to both those origins.
- Build produces `dist/`: one 12 kB CSS, one 561 kB JS (React + Recharts, gzip 160 kB). No icon fonts, no component libraries.

### Three tabs
1. **Inspection** — frame viewer with class-coloured polygon outlines, centroid dots, frame slider, prev/play/pause/next, `a1_train4_00396` as the default. Left/right side-car with sequence selector, per-frame steel/copper counters, and a visible **ORACLE** badge (also carried in the global header) so a viewer can never mistake replay for inference.
2. **Sorting Lab** — control panel (belt, inference/comm/response/cooldown in ms, confidence threshold, frames to simulate). Clicking "Run simulation" POSTs to `/api/simulation/run`; the result card shows per-outcome counts, three KPI tiles (recovery / purity / steel-loss, each tagged "simulated"), a timing block (frame_dt computed client-side from belt and px/m, plus `frame_skip` and the processed/dropped counts from the server), a ground-truth panel, and the persisted `run_id` so it can be deep-linked later.
3. **Performance** — pulls `/api/metrics` and `/api/benchmarks` once. Renders the proxy-benchmark bar chart first and labels it **MEASURED**; then E1 (belt vs. outcomes), E4 (latency envelope, HEADLINE), E2 (perception-noise sweep), E3 (cooldown). Each is tagged **SIMULATED** in a badge next to the title.

### Measured-vs-simulated separation
- Three pill badges: `badge-measured` (emerald), `badge-simulated` (sky), `badge-oracle` (amber). The global header carries `Oracle replay`. Every KPI card and every chart title carries the appropriate pill. Footer re-states the rule. A reviewer cannot look at a number without the label right next to it.

### Offline reliability
- No external CSS/fonts loaded (Inter listed as fallback, system fonts chain onward). No remote scripts. No analytics.
- Dev-mode errors surface as a red card at the top of the layout with the exact `fetch` failure plus the exact CLI command needed to start the server. The React layout still renders without data.

### Fallback
- The React build is not behind. If it were, FastAPI could serve the `web/dist` folder as static files; `create_app` already has all the paths it needs. Not wired in now because the dev-server + CORS workflow is strictly better during interviews (hot reload).

## Engineering notes
- Python 3.13.3 (no 3.11/3.12 available on this machine; all M1 deps install cleanly on 3.13).
- Deps installed in `.venv/`: numpy, opencv-python, Pillow, pytest, pydantic, PyYAML. No torch/ultralytics yet.
- Package installed editable so `scripts/visualize_tracks.py` runs without `PYTHONPATH`.
