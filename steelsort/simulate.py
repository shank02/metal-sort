"""CLI entry point:
    python -m steelsort.simulate --config configs/default.yaml [...overrides]

Prints a summary table and writes an event log (JSONL) plus a run summary
(JSON) under --out.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .config import SimulationConfig
from .control import run_simulation, write_jsonl
from .dataset import load_sequence


def _apply_overrides(cfg: SimulationConfig, pairs: list[str]) -> SimulationConfig:
    """Shallow dotted-path overrides like time.belt_speed_m_s=0.7."""
    if not pairs:
        return cfg
    data = cfg.model_dump()
    for p in pairs:
        k, v = p.split("=", 1)
        cur = data
        parts = k.split(".")
        for key in parts[:-1]:
            cur = cur[key]
        # Try numeric then bool then raw string.
        try:
            parsed: object = int(v)
        except ValueError:
            try:
                parsed = float(v)
            except ValueError:
                if v.lower() in ("true", "false"):
                    parsed = (v.lower() == "true")
                else:
                    parsed = v
        cur[parts[-1]] = parsed
    return SimulationConfig.model_validate(data)


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:5.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description="SteelSort M2 CLI simulator.")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--images", type=Path, default=Path("data/raw/a1/train/images"))
    ap.add_argument("--run", default="train4")
    ap.add_argument("--start", type=int, default=396)
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--out", type=Path, default=Path("reports/runs/default"))
    ap.add_argument("--set", action="append", default=[],
                    help="Dotted override, e.g. --set time.belt_speed_m_s=0.7")
    args = ap.parse_args()

    cfg = _apply_overrides(SimulationConfig.from_yaml(args.config), args.set)
    frames = load_sequence(args.images, args.run, args.start, args.count)
    result = run_simulation(cfg, frames)

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(result.events, args.out / "events.jsonl")
    summary = result.summary()
    summary["run"] = {"images": str(args.images), "run": args.run,
                      "start": args.start, "count": args.count}
    summary["physics_assumptions"] = {
        "belt_speed_m_s": cfg.time.belt_speed_m_s,
        "px_per_m": cfg.scale.px_per_m,
        "frame_dt_s": cfg.frame_dt_s,
        "actuator_line_y_px": cfg.actuator_line_y_px,
        "observation_line_y_px": cfg.observation_line_y_px,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    print("=" * 72)
    print("SteelSort M2 simulation summary (SIMULATED values)")
    print("=" * 72)
    print(f"Sequence:              {args.run} frames {args.start}..{args.start + args.count - 1}")
    print(f"Belt speed (sim):      {cfg.time.belt_speed_m_s} m/s")
    print(f"Frame dt (sim):        {cfg.frame_dt_s * 1000:.2f} ms  "
          f"| proc period: {cfg.effective_processing_period_s * 1000:.2f} ms  "
          f"| frame_skip: {cfg.frame_skip}")
    print(f"Frames processed:      {len(result.frames_processed)}")
    print(f"Frames dropped:        {len(result.frames_dropped)}")
    print()
    print("Scheduling outcomes (per unique track observed by sim perception):")
    for k, v in sorted(result.counts.items()):
        print(f"  {k:<18}  {v:>4}")
    print()
    gt = summary["ground_truth"]
    ph = summary["physical_simulated"]
    print("Ground-truth tracks (from oracle on every frame):")
    print(f"  copper:              {gt['copper_tracks']}")
    print(f"  steel:               {gt['steel_tracks']}")
    print()
    print("Simulated physical outcome (fires cross-referenced with GT trajectory):")
    print(f"  copper hit:          {ph['copper_hit']}   -> copper recovery: {_fmt_pct(ph['copper_recovery'])}")
    print(f"  steel wrongly hit:   {ph['steel_hit_wrongly']}   -> steel loss:      {_fmt_pct(ph['steel_loss'])}")
    print(f"  steel-stream purity: {_fmt_pct(ph['steel_stream_purity'])}")
    print()
    acc = summary["classification_accuracy_on_decided_tracks"]
    print(f"Classification accuracy (decided tracks): {_fmt_pct(acc)}")
    print()
    print(f"Wrote: {args.out / 'events.jsonl'}")
    print(f"Wrote: {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
