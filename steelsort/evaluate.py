"""Run the four Milestone 3 experiments (and optionally the proxy-model
benchmark) end-to-end.

Usage:
    python -m steelsort.evaluate --out reports/eval [--skip-benchmark]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .config import SimulationConfig
from .dataset import load_sequence
from .eval.experiments import sweep, rows_to_jsonable
from .eval import plots


DEFAULT_CFG = Path("configs/default.yaml")


def _save_rows(rows, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows_to_jsonable(rows), indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--images", type=Path, default=Path("data/raw/a1/train/images"))
    ap.add_argument("--run", default="train4")
    ap.add_argument("--start", type=int, default=396)
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--out", type=Path, default=Path("reports/eval"))
    ap.add_argument("--skip-benchmark", action="store_true",
                    help="Skip the proxy-model inference benchmark.")
    ap.add_argument("--benchmark-n-measure", type=int, default=60)
    ap.add_argument("--benchmark-device", default="mps")
    args = ap.parse_args()

    cfg = SimulationConfig.from_yaml(args.config)
    frames = load_sequence(args.images, args.run, args.start, args.count)
    args.out.mkdir(parents=True, exist_ok=True)

    bench_record: dict | None = None
    if not args.skip_benchmark:
        print("[benchmark] running proxy YOLO11n-seg on real a1 frames...")
        try:
            from .eval.benchmark import benchmark_proxy_model, result_to_dict
            image_paths = [f.path for f in frames[:16]]
            bench = benchmark_proxy_model(
                image_paths, device=args.benchmark_device,
                n_warmup=8, n_measure=args.benchmark_n_measure,
            )
            bench_record = result_to_dict(bench)
            (args.out / "benchmark.json").write_text(json.dumps(bench_record, indent=2))
            plots.plot_benchmark(bench_record, args.out / "benchmark.png")
            total = bench.by_stage("total_wallclock")
            inf = bench.by_stage("inference")
            print(f"[benchmark] inference p50={inf.p50_ms:.2f} p95={inf.p95_ms:.2f} "
                  f"p99={inf.p99_ms:.2f} ms (MEASURED)")
            print(f"[benchmark] total     p50={total.p50_ms:.2f} p95={total.p95_ms:.2f} "
                  f"p99={total.p99_ms:.2f} ms (MEASURED)")
        except Exception as exc:
            print(f"[benchmark] skipped: {type(exc).__name__}: {exc}")

    # ---------- E1: Belt speed vs missed-deadline rate ----------
    print("[E1] belt-speed sweep...")
    e1 = sweep(cfg, frames, "E1_belt_vs_missed", [
        {"time.belt_speed_m_s": v} for v in [0.2, 0.37, 0.6, 0.9, 1.2, 1.6, 2.0, 2.5]
    ])
    _save_rows(e1, args.out / "E1_belt_vs_missed.json")
    plots.plot_e1_belt_vs_missed(rows_to_jsonable(e1), args.out / "E1_belt_vs_missed.png")

    # ---------- E2: Synthetic perception error vs recovery / purity ----------
    print("[E2] synthetic-error sweep...")
    e2 = sweep(cfg, frames, "E2_perception_errors", [
        {"synthetic.enabled": True, "synthetic.seed": 7,
         "synthetic.miss_prob": p, "synthetic.class_confusion_prob": p / 2,
         "synthetic.confidence_noise_std": 0.05,
         "synthetic.localization_noise_px": 4.0}
        for p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
    ])
    _save_rows(e2, args.out / "E2_perception_errors.json")
    plots.plot_e2_errors(rows_to_jsonable(e2), args.out / "E2_perception_errors.png")

    # ---------- E3: Cooldown vs throughput / conflicts ----------
    # Use a slightly faster belt so conflicts actually appear.
    print("[E3] cooldown sweep...")
    e3 = sweep(cfg, frames, "E3_cooldown", [
        {"time.belt_speed_m_s": 1.2, "actuator.cooldown_s": c}
        for c in [0.0, 0.005, 0.015, 0.03, 0.06, 0.1, 0.2]
    ])
    _save_rows(e3, args.out / "E3_cooldown.json")
    plots.plot_e3_cooldown(rows_to_jsonable(e3), args.out / "E3_cooldown.png")

    # ---------- E4: Latency envelope ----------
    print("[E4] latency envelope grid...")
    latencies_ms = [5, 10, 15, 25, 40, 60, 100]
    belts = [0.2, 0.37, 0.6, 0.9, 1.2, 1.6, 2.0, 2.5]
    grid_overrides = []
    for lat_ms in latencies_ms:
        for belt in belts:
            grid_overrides.append({
                "latency.inference_latency_s": lat_ms / 1000.0,
                "time.belt_speed_m_s": belt,
            })
    e4 = sweep(cfg, frames, "E4_latency_envelope", grid_overrides)
    _save_rows(e4, args.out / "E4_latency_envelope.json")
    plots.plot_e4_latency_envelope(rows_to_jsonable(e4), args.out / "E4_latency_envelope.png")

    # ---------- Combined summary ----------
    master = {
        "sequence": {"images": str(args.images), "run": args.run,
                     "start": args.start, "count": args.count},
        "benchmark_measured": bench_record,
        "experiments": {
            "E1_belt_vs_missed": rows_to_jsonable(e1),
            "E2_perception_errors": rows_to_jsonable(e2),
            "E3_cooldown": rows_to_jsonable(e3),
            "E4_latency_envelope": rows_to_jsonable(e4),
        },
    }
    (args.out / "metrics.json").write_text(json.dumps(master, indent=2))
    print(f"[done] wrote {args.out}/metrics.json and 4 PNGs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
