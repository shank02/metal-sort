"""Integration-level tests for the simulate orchestrator."""
from __future__ import annotations
from pathlib import Path
import pytest

from steelsort.config import SimulationConfig
from steelsort.control import run_simulation
from steelsort.dataset import load_sequence


CFG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


@pytest.mark.real_data
def test_default_run_on_train4_window(train4_images_dir):
    cfg = SimulationConfig.from_yaml(CFG_PATH)
    frames = load_sequence(train4_images_dir, "train4", 396, 150)
    result = run_simulation(cfg, frames)
    s = result.summary()
    # We expect to decide most confirmed tracks over 150 frames.
    assert s["scheduling"]["scheduled"] + s["scheduling"]["rejected"] > 0
    # Copper ground-truth is non-empty for this window.
    assert s["ground_truth"]["copper_tracks"] >= 1
    # Determinism: re-run yields the same summary.
    result2 = run_simulation(cfg, frames)
    assert result2.summary() == s


@pytest.mark.real_data
def test_frame_skip_increases_with_latency(train4_images_dir):
    base_cfg = SimulationConfig.from_yaml(CFG_PATH)
    frames = load_sequence(train4_images_dir, "train4", 396, 60)
    r1 = run_simulation(base_cfg, frames)
    # Push inference latency past the frame period.
    slow_cfg = base_cfg.model_copy(update={
        "latency": base_cfg.latency.model_copy(update={"inference_latency_s": 0.1}),
    })
    r2 = run_simulation(slow_cfg, frames)
    assert slow_cfg.frame_skip > base_cfg.frame_skip
    assert len(r2.frames_dropped) > len(r1.frames_dropped)


def test_frame_skip_derived_from_config_only():
    """A pure-config invariant: no data needed."""
    cfg = SimulationConfig()
    assert cfg.frame_skip >= 1
    cfg_slow = cfg.model_copy(update={"latency": cfg.latency.model_copy(update={"inference_latency_s": 0.5})})
    assert cfg_slow.frame_skip > cfg.frame_skip
