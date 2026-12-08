"""Tests for the eval layer. Benchmarks aren't tested here (they are a
measurement, not a pure function). We test the sweep/metrics machinery."""
from __future__ import annotations
from pathlib import Path
import pytest

from steelsort.config import SimulationConfig
from steelsort.dataset import load_sequence
from steelsort.eval import sweep, metrics_from_result
from steelsort.control import run_simulation


CFG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


@pytest.mark.real_data
def test_sweep_returns_one_row_per_override(train4_images_dir):
    cfg = SimulationConfig.from_yaml(CFG)
    frames = load_sequence(train4_images_dir, "train4", 396, 40)
    rows = sweep(cfg, frames, "unit", [
        {"time.belt_speed_m_s": 0.37},
        {"time.belt_speed_m_s": 1.0},
    ])
    assert [r.overrides["time.belt_speed_m_s"] for r in rows] == [0.37, 1.0]
    for r in rows:
        assert set(r.metrics).issuperset({"copper_recovery", "missed_deadline_rate",
                                          "scheduled", "frame_skip"})


@pytest.mark.real_data
def test_metrics_from_result_matches_summary(train4_images_dir):
    cfg = SimulationConfig.from_yaml(CFG)
    frames = load_sequence(train4_images_dir, "train4", 396, 40)
    r = run_simulation(cfg, frames)
    m = metrics_from_result(r)
    s = r.summary()
    assert m["scheduled"] == s["scheduling"]["scheduled"]
    assert m["copper_recovery"] == s["physical_simulated"]["copper_recovery"]
    assert m["frame_skip"] == s["frame_skip"]


@pytest.mark.real_data
def test_latency_rise_lowers_recovery_or_raises_misses(train4_images_dir):
    cfg = SimulationConfig.from_yaml(CFG)
    frames = load_sequence(train4_images_dir, "train4", 396, 60)
    rows = sweep(cfg, frames, "latency_up", [
        {"latency.inference_latency_s": 0.005, "time.belt_speed_m_s": 1.6},
        {"latency.inference_latency_s": 0.100, "time.belt_speed_m_s": 1.6},
    ])
    lo, hi = rows
    # Higher latency either drops recovery or raises missed_deadline rate.
    assert (hi.metrics["copper_recovery"] <= lo.metrics["copper_recovery"]
            or hi.metrics["missed_deadline_rate"] >= lo.metrics["missed_deadline_rate"])
