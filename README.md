# SteelSort

A deterministic, from-scratch simulator for a vision-driven material-sorting
line. Replays real SteelDS conveyor imagery through perception, tracking, and
a timing-constrained sorting controller, so the achievable **copper recovery**,
**steel-stream purity**, and **steel loss** can be measured as a function of
belt speed, inference latency, actuator cooldown, and perception error rates.

Written as a two-day interview project for Möbius Industries. Public dataset,
public tooling, local only, no proprietary data.

---

## Honest framing

- **RGB is a proxy for material identity, not a production sensor.** Real
  sortation lines use spectral, inductive, or X-ray sensing for material
  class. SteelDS is a controlled-lab dataset where steel and copper happen to
  be visually distinguishable. SteelSort demonstrates the *decision layer*
  around any perception model — not a production-grade classifier.
- **Physical scale and frame spacing are inferred from the data.** M0 measures
  3736 px per metre (rail-to-rail, assumes a 1.0 m belt) and infers a ~10 ms
  frame spacing from the median per-frame object displacement (13.7 px) vs the
  readme's belt-speed range. Both are config values; the UI shows them with a
  simulated badge.
- **Nothing here is Möbius Industries' system or data.** We know nothing
  about their internal hardware or line design.

## What's in the box

```
steelsort/
├── steelsort/              # Python package (tested, typed)
│   ├── dataset.py          # YOLO-seg loader (M0)
│   ├── config.py           # Pydantic SimulationConfig (scale, time, latency,
│   │                       #   actuator, controller, synthetic)
│   ├── perception/         # Protocol, OraclePerception, SyntheticNoisyPerception
│   ├── tracking/           # Greedy gated-NN centroid tracker
│   ├── control/            # Actuator, SortingController, run_simulation
│   ├── eval/               # Benchmark (YOLO11n-seg proxy) + sweeps + plots
│   ├── api/                # FastAPI routes + Pydantic schemas + services
│   ├── simulate.py         # CLI: python -m steelsort.simulate
│   ├── evaluate.py         # CLI: python -m steelsort.evaluate
│   └── serve.py            # CLI: python -m steelsort.serve
├── configs/default.yaml    # one place for every physical / latency knob
├── tests/                  # 65 pytest, all passing
├── web/                    # Vite + React 18 + TS + Tailwind + Recharts
├── scripts/                # Data extraction + visualisation
├── data/raw/a1/            # Extracted SteelDS window (180 frames; see M0)
├── reports/
│   ├── M0_inspection_report.md
│   ├── eval/               # metrics.json, benchmark.json, 5 PNGs, INTERPRETATION.md
│   └── runs/               # Per-run event logs (JSONL) + summary.json
├── DECISIONS.md            # Full decision log, per milestone (interview notes)
├── TRADEOFFS.md            # Shorter list pulled from DECISIONS for the talk
└── TALK.md                 # 10-min outline + 3-min demo script + contingency
```

## Two-command setup

**Backend (Python 3.11+; this machine runs 3.13).**

```bash
cd steelsort
uv venv --python 3.13 .venv && .venv/bin/python -m pip install -e . matplotlib torch ultralytics fastapi 'uvicorn[standard]' httpx
.venv/bin/python -m steelsort.serve        # :8000
```

**Frontend (Node 20+).**

```bash
cd web && npm install && npm run dev       # :5173, auto-reloads
# or offline bundle: npm run build && npm run preview  # :4173
```

Open `http://localhost:5173`. The dashboard auto-detects the API at
`http://127.0.0.1:8000` (override with `VITE_API_BASE`). Three tabs:

- **Inspection** — real SteelDS frame + ground-truth polygon overlays.
- **Sorting Lab** — slide belt speed, latency, cooldown; click Run; see
  scheduling outcomes, recovery, purity, steel loss.
- **Performance** — the pre-computed M3 experiment plots + the measured
  proxy-model inference benchmark.

Pre-populated by `python -m steelsort.evaluate` once (takes ~2 min on MPS;
produces 5 JSON + 5 PNG files under `reports/eval/`).

## Architecture & data flow

```
                                    SteelDS a1 (180 frames extracted)
                                              │
     dataset.load_sequence ─────────────────► Frame[]  (YOLO-seg polygons, class 1/2)
                                              │
      ┌─────── every frame ────────┬──────────┼─── every k-th frame ──────┐
      │                            │          │  (k = frame_skip, derived │
      │                            │          │   from inference latency) │
      ▼                            ▼          ▼                           │
   GT Oracle                 UI /api/frames  Perception (Oracle | Synthetic | Model)
      │                                       │                           │
      ▼                                       ▼                           │
   GT CentroidTracker                        CentroidTracker               │
   (trajectories, class votes)                (predicted centroid,         │
      │                                       constant-velocity, EMA,     │
      │                                       ambiguity log)              │
      │                                       │                           │
      │                                       ▼                           │
      │                               SortingController                   │
      │                               (decision_t  = frame_t + inf + comm │
      │                                t_enter, t_exit from edges         │
      │                                fire_t = max(t_enter, dec+resp)    │
      │                                margin  = t_exit − fire − dur)     │
      │                                       │                           │
      │                                       ▼                           │
      │                                 Actuator (sorted busy intervals,  │
      │                                 first-deadline-first)             │
      │                                       │                           │
      ▼                                       ▼                           │
   gt_trajectory, gt_class ◄────── cross-reference ──────► scheduled fires│
                              (sim_t fires hit GT edge?)                  │
                                              │                           │
                                              ▼                           │
                              SimulationResult (counts, recovery, purity, │
                                                hits_by_track, events)    │
                                              │                           │
                 ┌────────────────┬───────────┴───────────┬───────────────┤
                 ▼                ▼                       ▼               ▼
         reports/runs/ JSONL   api_runs/*.json    reports/eval/*.json   /api/metrics
         (debug trail)         (dashboard POST)   (precomputed sweeps)  (dashboard GET)
```

Three outcome axes are kept separate everywhere:

1. **Scheduling outcome:** `scheduled | rejected | missed_deadline | conflict | never_decided` — pure controller.
2. **Classification correctness:** aggregated (tracker-voted) class vs. ground-truth majority class.
3. **Simulated physical outcome:** per scheduled fire, cross-reference GT trajectory against pulse `[fire_t, fire_t + duration]`. Recovery/purity use this axis.

## Limitations and assumptions

- RGB-as-proxy for material identity (above).
- 5 ground-truth copper tracks in the 150-frame window → 20-pp resolution on every recovery figure. Longer window is one call to `scripts/extract_subset.py`.
- Single full-belt-width actuator. Real lines use nozzle banks with lateral zones.
- Greedy nearest-neighbour association, constant-velocity motion model. Works because a1 pieces are spaced ≥ 1 cm; would fail under touching pieces.
- Latency envelope is flat in the tested regime because the observation-to-actuator distance gives ~290 ms of lead time — frame_skip (perception cadence) binds first, not the fire-time deadline.
- Proxy inference benchmark uses YOLO11n-seg COCO weights, **never trained on SteelDS**. Mode B (fine-tune) is not wired up yet.
- Simulation duplicate-tracking is defeated by a `TrackState.outcome != "pending"` guard. Under heavy synthetic noise the tracker still fragments into shorter per-track spans, which falsely inflates the number of scheduled events — visible in E2.

See `DECISIONS.md` and `TRADEOFFS.md` for the full list.

## Reproducing every number

```bash
# M0: dataset inspection (already done; see reports/M0_inspection_report.md)
.venv/bin/python -m pytest -q                   # 65 passing
.venv/bin/python -m steelsort.simulate \
    --config configs/default.yaml --count 150   # one run → reports/runs/
.venv/bin/python -m steelsort.evaluate \
    --out reports/eval                           # 4 experiments + proxy benchmark
.venv/bin/python -m steelsort.serve              # FastAPI
(cd web && npm run build && npm run preview)     # dashboard
```

## License / data

Dataset: [SteelDS (Zenodo 20271102)](https://zenodo.org/records/20271102), CC BY 4.0, used via the extracted a1 subset.
Proxy model weights: YOLO11n-seg from Ultralytics (AGPL-3.0); download on first run.
This repo's code: provided as an interview deliverable; no license declared.
