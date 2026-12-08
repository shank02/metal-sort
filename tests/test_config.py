from __future__ import annotations
from pathlib import Path
import pytest
import yaml

from steelsort.config import SimulationConfig


def test_defaults_match_measured_m0():
    cfg = SimulationConfig()
    assert cfg.scale.px_per_m == 3736.0
    # belt_travel_m = 13.7 / 3736 ~= 3.667e-3 m
    assert cfg.belt_travel_m_per_frame == pytest.approx(13.7 / 3736.0, rel=1e-9)
    # dt at 0.37 m/s ~= 9.9 ms  (matches "~10 ms" inferred spacing)
    assert cfg.frame_dt_s == pytest.approx(13.7 / 3736.0 / 0.37, rel=1e-9)


def test_belt_speed_scales_frame_dt_inversely():
    fast = SimulationConfig(time={"belt_speed_m_s": 1.0})
    slow = SimulationConfig(time={"belt_speed_m_s": 0.1})
    assert fast.frame_dt_s < slow.frame_dt_s
    assert fast.frame_dt_s * 1.0 == pytest.approx(slow.frame_dt_s * 0.1, rel=1e-9)


def test_actuator_after_observation():
    with pytest.raises(ValueError, match="greater than observation_line_frac"):
        SimulationConfig(geometry={"observation_line_frac": 0.8, "actuator_line_frac": 0.5})


def test_from_yaml_default_file():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    cfg = SimulationConfig.from_yaml(cfg_path)
    assert cfg.scale.px_per_m == 3736.0
    assert cfg.time.belt_speed_m_s == pytest.approx(0.37)
