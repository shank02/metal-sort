# Architecture

Standalone copy of the control- and data-flow diagram from the README.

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

## Deployment topology

```
  localhost:5173  ────────────►  localhost:8000  ────────►  Python core
  (Vite / React)   HTTP+CORS      (FastAPI / uvicorn)        steelsort.{dataset,
   three tabs                      services layer             perception, tracking,
   per-tab state                   schemas layer              control, eval}
                                   runs cache
```

No daemons, no databases, no external services. One Python venv, one Node
install. All state is files under `reports/` or the in-process sequence cache.

## Three outcome axes

```
              ┌──────────────── GT identity (cls, trajectory) ──────────────┐
              │                                                             │
Perception ─► tracker ─► controller ─► actuator.schedule ─► simulate_physical
              │                │              │                     │
              ▼                ▼              ▼                     ▼
       classification    scheduling      scheduling           physical outcome
       correctness       outcome          outcome              (hit / miss)
       (cls vs GT)       (scheduled,      (re-stated for
                          rejected,        inspection)         └── recovery,
                          missed,                                  purity,
                          conflict,                                steel loss
                          never_decided)
```

These never cross in the report: a scheduled fire is not a recovery; a correct
classification is not a hit; a conflict is not a miss.

## Where screenshots live

- `docs/screenshots/01_inspection.png` — Inspection tab on frame 396
- `docs/screenshots/02_inspection_advanced.png` — a few frames later
- `docs/screenshots/03_inspection_playing.png` — during playback
- `docs/screenshots/04_lab_belt_0.4.png` — Sorting Lab, belt 0.4 m/s, recovery 75%
- `docs/screenshots/05_lab_belt_1.5.png` — Sorting Lab, belt 1.5 m/s, recovery 50%
- `docs/screenshots/06_performance.png` — Performance tab: proxy benchmark + E1 + E4 + E2 + E3
