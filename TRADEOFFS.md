# Engineering trade-offs (interview quick-reference)

One page, pulled from `DECISIONS.md`. Every line is something I might have
done differently and the reason I didn't. Ordered from most defensible to
most contestable.

## Data

- **Split by run, never by random frames.** Adjacent frames are 10 ms apart
  with ~14 px of belt motion; random split leaks. ✔ no regret.
- **Extract 180 of 11,371 frames.** External disk, two-day budget.
  Reproducible via `scripts/extract_subset.py`. ✔ cheap to redo.
- **Treat physical scale and frame spacing as inferred assumptions.** Readme
  numbers didn't reconcile with the measured px/frame. I stated both and
  showed the maths. ✔ the honest option.

## Perception

- **Oracle replay instead of training now.** Spec caps training at 40 min
  wall-clock on M2 MPS; the controller is the interesting part; oracle-mode
  outputs carry a `source` tag so they can't be mistaken for inference. ✔
  given the time budget.
- **Synthetic error model is seeded, per-frame-independent.** Determinism is
  the lever I lean on everywhere else; a stateful noise model would have
  blocked replay. ✔ no regret.
- **Confidence threshold is the raw detection confidence, not the tracker's
  class-vote ratio.** The class-vote ratio is always 1.0 for single-class
  tracks — thresholding it is a bug waiting to happen. ⚠ worth flagging; in a
  real deployment I'd calibrate per-detection confidence.

## Tracker

- **Greedy gated NN over Hungarian.** a1 pieces are physically spaced ≥ 1 cm;
  the matching problem is well-conditioned; greedy is a 60-line algorithm.
  ⚠ breaks when pieces touch — I log ambiguous associations rather than hide
  them.
- **Constant-velocity motion with an EMA on observed velocity.** The belt
  does one thing (translate). A Kalman filter would add parameters I couldn't
  tune in the time I had. ✔ good enough for the geometry.
- **Vertex-mean centroid.** Biased for truncated objects (31% of instances
  touch a frame edge). I expose the leading edge separately, and the
  controller uses that — not the centroid — for decisions. ✔ chose the right
  place to spend the compute.

## Controller

- **Three outcome axes kept separate everywhere** (scheduling / classification
  / simulated physical). Mixing them is the easiest way to overclaim recovery
  numbers. ✔ principle, not a trade-off.
- **Frame-dropping is derived, not a hand-waved rate limit.** `frame_skip =
  ceil(effective_processing_period / frame_dt)`. Changing belt speed
  automatically changes cadence. ✔ the single-best modelling choice.
- **Single nozzle, full-belt-width actuator.** Real sortation uses nozzle
  banks and lateral zones. Modelling banks would have cost most of M2's
  budget; the spec explicitly allowed the simplification. ⚠ I'd rewrite this
  first if Möbius shared their actuator geometry.
- **First-deadline-first conflict policy, no value weighting.** Fast,
  deterministic, documented; value weighting is a two-hour change once a
  per-material $-value exists. ⚠ fine for now, plan noted.
- **Full-visibility decision gate.** 31 % of objects are truncated as they
  enter; centroid math lies about them; I wait for the trailing edge to clear
  a 2 px margin. ✔ the right fix for the data.

## Evaluation

- **Benchmarks a *proxy* model (YOLO11n-seg, COCO weights, never trained on
  SteelDS).** The spec allowed this explicitly in the absence of Mode B
  weights. Every plot title says proxy. ✔ honest, deferred Mode B.
- **MPS synchronisation per call + warmup + repeats.** Catches an easy
  benchmarking footgun (reporting dispatch time, not kernel time). ✔ no
  regret.
- **E2 couples `miss_prob` and `class_confusion_prob`.** My own stress test,
  not a calibrated model of a specific real detector. A reviewer would ask
  for independent sweeps; it's one line in the config. ⚠ next cut.
- **Recovery resolution = 20 pp.** 5 ground-truth copper objects. Longer
  window is a `scripts/extract_subset.py` call away. ⚠ known limit.
- **Latency envelope is flat in this regime.** Observation-to-actuator
  distance = 290 ms of lead time. The headline sentence is therefore "cadence
  binds first, not deadline." Moving the observation line is one config edit.
  ⚠ geometry artifact, documented.

## API + persistence

- **No SQLite; one JSON per run under `reports/api_runs/`.** 1–2 kB each;
  synchronous endpoints. Fast enough that a job queue is overkill. ✔ fine for
  interview scale, swap-in a week's work if needed.
- **Synchronous `POST /api/simulation/run`.** 150-frame run completes in <2 s
  warm. A real multi-user server would stream. ⚠ demo-sized decision.
- **In-process `load_sequence` cache.** First post on a sequence takes ~7 s
  on exFAT; subsequent calls are instant. Added after the M5 validation pass.
  ✔ necessary.

## Frontend

- **Vite + React 18 + TypeScript + Tailwind, single page, three tabs,
  Recharts for plots.** No component libraries for UI chrome. Recharts is
  one dep for three plot types. ✔ correctly scoped.
- **No track IDs drawn on the Inspection view.** The Inspection tab only
  calls `/api/frames/{id}` (per-frame oracle detections, no tracker). Adding
  it means either a new endpoint or server-side tracking on frame reads.
  ⚠ flagged with the user; would wire it as the first follow-up if asked.
- **No per-track event list in the Sorting Lab.** The event log already lands
  on disk; the dashboard shows aggregate tiles, three KPIs, and the timing
  block only. A scrolling table of events is a small follow-up endpoint plus a
  component. ⚠ flagged, deferred.
- **CORS for `:5173` and `:4173` only.** Local dev + local preview; no
  production surface. ✔ appropriate.
- **Belt-speed default (0.37) doesn't align with the slider step (0.05).**
  The display shows 0.37 until the user drags, then snaps to 0.35. Cosmetic;
  the state math uses 0.37 until actually moved. ⚠ one-line fix; left in
  because changing step breaks the physics default visually.

## What I'd ship first if given another day

1. Wire track IDs into the Inspection overlay (new endpoint
   `/api/sequences/{run}/{start}/{count}/tracks`, same client code).
2. Fine-tune YOLO11n-seg on a1 train runs (Mode B) and rerun E4 with the
   measured model latency distribution instead of the proxy's.
3. Add a scrolling event-log table in the Sorting Lab.
4. Longer extraction window → 20-pp recovery resolution becomes 2-pp.
5. A per-zone actuator bank with lateral aim — the moment Möbius' geometry
   is known.
