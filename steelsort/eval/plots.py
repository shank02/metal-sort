"""Matplotlib plots for the four M3 experiments. Light styling, large fonts,
measured-vs-simulated separation shown in titles."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


_DEF = {
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 140,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
}


def _setup():
    plt.rcParams.update(_DEF)


def plot_e1_belt_vs_missed(rows: list[dict], out: Path) -> None:
    _setup()
    xs = [r["overrides"]["time.belt_speed_m_s"] for r in rows]
    y_miss = [r["metrics"]["missed_deadline_rate"] * 100 for r in rows]
    y_conf = [r["metrics"]["conflict_rate"] * 100 for r in rows]
    y_sched = [r["metrics"]["scheduled_rate"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, y_miss, "o-", label="missed deadline", color="#d62728")
    ax.plot(xs, y_conf, "s-", label="conflict", color="#ff7f0e")
    ax.plot(xs, y_sched, "^-", label="scheduled", color="#2ca02c")
    ax.set_xlabel("Belt speed (m/s, SIMULATED)")
    ax.set_ylabel("% of unique tracks")
    ax.set_title("E1: Belt speed vs. scheduling outcomes\n(simulated; latency held at defaults)")
    ax.grid(True, alpha=0.3)
    ax.legend(); fig.savefig(out); plt.close(fig)


def plot_e2_errors(rows: list[dict], out: Path) -> None:
    _setup()
    xs = [r["overrides"]["synthetic.miss_prob"] for r in rows]
    rec = [r["metrics"]["copper_recovery"] * 100 for r in rows]
    pur = [r["metrics"]["steel_stream_purity"] * 100 for r in rows]
    loss = [r["metrics"]["steel_loss"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, rec, "o-", label="copper recovery", color="#1f77b4")
    ax.plot(xs, pur, "s-", label="steel-stream purity", color="#2ca02c")
    ax.plot(xs, loss, "^-", label="steel loss", color="#d62728")
    ax.set_xlabel("Synthetic miss_prob")
    ax.set_ylabel("%")
    ax.set_title("E2: Perception miss-rate vs. recovery / purity / loss\n(synthetic error model layered on oracle)")
    ax.grid(True, alpha=0.3); ax.legend(); fig.savefig(out); plt.close(fig)


def plot_e3_cooldown(rows: list[dict], out: Path) -> None:
    _setup()
    xs = [r["overrides"]["actuator.cooldown_s"] * 1000 for r in rows]
    sched = [r["metrics"]["scheduled"] for r in rows]
    conf = [r["metrics"]["conflict"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, sched, "o-", label="scheduled (throughput)", color="#2ca02c")
    ax.plot(xs, conf, "s-", label="conflicts", color="#ff7f0e")
    ax.set_xlabel("Actuator cooldown (ms, SIMULATED)")
    ax.set_ylabel("Count per sequence")
    ax.set_title("E3: Cooldown vs. throughput and conflicts\n(simulated; actuator pulse 20 ms, default latency)")
    ax.grid(True, alpha=0.3); ax.legend(); fig.savefig(out); plt.close(fig)


def plot_e4_latency_envelope(grid: list[dict], out: Path, recovery_floor: float = 0.6) -> None:
    """Grid rows: {latency_ms, belt_speed, copper_recovery, missed_deadline_rate}."""
    _setup()
    import numpy as np
    # Build latency -> list[(belt, recovery, miss_rate)].
    by_lat: dict[float, list[tuple[float, float, float]]] = {}
    for r in grid:
        lat = r["overrides"]["latency.inference_latency_s"] * 1000
        belt = r["overrides"]["time.belt_speed_m_s"]
        rec = r["metrics"]["copper_recovery"]
        miss = r["metrics"]["missed_deadline_rate"]
        by_lat.setdefault(lat, []).append((belt, rec, miss))

    lats = sorted(by_lat)
    max_belt = []
    for lat in lats:
        pts = sorted(by_lat[lat])  # sort by belt
        # Max belt speed that still yields copper_recovery >= floor AND miss_rate <= 10%.
        best = 0.0
        for belt, rec, miss in pts:
            if rec >= recovery_floor and miss <= 0.10:
                best = max(best, belt)
        max_belt.append(best)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(lats, max_belt, "o-", color="#1f77b4")
    for lat, mb in zip(lats, max_belt):
        ax.annotate(f"{mb:.2f}", (lat, mb), textcoords="offset points", xytext=(5, 6), fontsize=9)
    ax.set_xlabel("Simulated inference latency (ms)")
    ax.set_ylabel(f"Max sustainable belt speed (m/s)\nrecovery ≥ {recovery_floor*100:.0f}% & miss ≤ 10%")
    ax.set_title("E4: Latency envelope (HEADLINE)\n(simulated; cooldown/response at defaults)")
    ax.grid(True, alpha=0.3)
    fig.savefig(out); plt.close(fig)


def plot_benchmark(result_dict: dict, out: Path) -> None:
    _setup()
    stages = {s["stage"]: s for s in result_dict["stages"]}
    xs = ["preprocess", "inference", "postprocess", "total_wallclock"]
    p50 = [stages[s]["p50_ms"] for s in xs]
    p95 = [stages[s]["p95_ms"] for s in xs]
    p99 = [stages[s]["p99_ms"] for s in xs]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    import numpy as np
    x = np.arange(len(xs))
    w = 0.26
    ax.bar(x - w, p50, width=w, label="p50", color="#1f77b4")
    ax.bar(x,     p95, width=w, label="p95", color="#ff7f0e")
    ax.bar(x + w, p99, width=w, label="p99", color="#d62728")
    ax.set_xticks(x); ax.set_xticklabels(xs)
    ax.set_ylabel("ms (MEASURED on MPS)")
    ax.set_title(f"Proxy model inference latency — {result_dict['model_name']} @ {result_dict['image_size_px']}px on {result_dict['device']}\n(proxy; never trained on SteelDS)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend()
    fig.savefig(out); plt.close(fig)
