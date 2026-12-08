"""Unit tests for SortingController.

Each test builds a tiny synthetic Detection + TrackedDetection stream so we
can isolate controller behaviour without the full tracker.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pytest

from steelsort.config import SimulationConfig
from steelsort.dataset import Frame
from steelsort.perception.base import Detection
from steelsort.tracking.tracker import CentroidTracker, Track, TrackedDetection
from steelsort.control.controller import SortingController
from steelsort.control.actuator import Actuator


# Keep the physics simple: 1000 px/m, 1 m/s belt -> 1000 px/s.
BASE_CFG = {
    "scale": {"px_per_m": 1000.0, "image_height_px": 1000, "image_width_px": 1000},
    "time": {"belt_travel_px_per_frame": 10.0, "belt_speed_m_s": 1.0},
    "geometry": {"observation_line_frac": 0.3, "actuator_line_frac": 0.8},
    "tracker": {"min_hits_to_confirm": 1},
    "latency": {"inference_latency_s": 0.01, "comm_latency_s": 0.0, "actuator_response_s": 0.01},
    "actuator": {"duration_s": 0.01, "cooldown_s": 0.0},
    "controller": {"min_decision_hits": 1, "require_full_visibility_for_decision": False,
                   "confidence_threshold": 0.5},
}


def _mk_cfg(**patch) -> SimulationConfig:
    import copy
    data = copy.deepcopy(BASE_CFG)
    for k, v in patch.items():
        cur = data
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = v
    return SimulationConfig.model_validate(data)


def _det(cls: int, cx: float, cy: float, frame: int, *, conf: float = 1.0,
         length_px: float = 20.0) -> Detection:
    poly = np.array([[cx - 10, cy - length_px / 2], [cx + 10, cy - length_px / 2],
                     [cx + 10, cy + length_px / 2], [cx - 10, cy + length_px / 2]], dtype=float)
    return Detection(
        cls_id=cls, polygon_px=poly,
        bbox_px=(cx - 10, cy - length_px / 2, cx + 10, cy + length_px / 2),
        centroid_px=(cx, cy), area_px2=20 * length_px, frame_index=frame,
        timestamp_s=frame * 0.01, confidence=conf, source="oracle",
    )


def _tracker() -> CentroidTracker:
    return CentroidTracker(80, 3, 1, 10.0)


def _feed(tracker: CentroidTracker, controller: SortingController, frames: list[tuple[int, list[Detection]]],
          frame_dt_s: float) -> None:
    for i, (fi, dets) in enumerate(frames):
        tracked = tracker.step(fi, dets)
        controller.observe(tracker, tracked, frame_capture_t_s=i * frame_dt_s)


def test_valid_copper_gets_scheduled():
    cfg = _mk_cfg()
    t = _tracker(); c = SortingController(cfg)
    # Copper object entering top, belt pushes it down 10 px/frame.
    frames = [(f, [_det(2, 500, 100 + f * 10, f)]) for f in range(5)]
    _feed(t, c, frames, cfg.frame_dt_s)
    assert len(c.actuator.schedule) == 1
    assert list(c.states.values())[0].outcome == "scheduled"


def test_steel_is_rejected_not_scheduled():
    cfg = _mk_cfg()
    t = _tracker(); c = SortingController(cfg)
    frames = [(f, [_det(1, 500, 100 + f * 10, f)]) for f in range(5)]
    _feed(t, c, frames, cfg.frame_dt_s)
    assert c.actuator.schedule == []
    outcomes = {s.outcome for s in c.states.values()}
    assert outcomes == {"rejected"}


def test_low_confidence_rejected():
    cfg = _mk_cfg(**{"controller.confidence_threshold": 0.8})
    t = _tracker(); c = SortingController(cfg)
    frames = [(f, [_det(2, 500, 100 + f * 10, f, conf=0.3)]) for f in range(5)]
    _feed(t, c, frames, cfg.frame_dt_s)
    assert c.actuator.schedule == []
    state = list(c.states.values())[0]
    assert state.outcome == "rejected"
    reason_events = [e for e in c.events if e.kind == "schedule_rejected"]
    assert reason_events and reason_events[0].payload["reason"] == "low_confidence"


def test_missed_deadline_when_object_past_actuator():
    # Place the copper piece such that by the time the decision + response completes,
    # the object has already crossed the actuator line (and all of its length).
    cfg = _mk_cfg(**{"latency.inference_latency_s": 0.5, "latency.actuator_response_s": 0.5})
    t = _tracker(); c = SortingController(cfg)
    # Actuator y = 800 px; object at y=790 at t=0 moving 1000 px/s -> crosses actuator at ~10 ms
    # but decision+response = 1 s. Deadline is missed.
    frames = [(0, [_det(2, 500, 790, 0, length_px=20)])]
    _feed(t, c, frames, cfg.frame_dt_s)
    state = list(c.states.values())[0]
    assert state.outcome == "missed_deadline"
    assert c.actuator.schedule == []


def test_conflict_second_copper_overlapping_schedule():
    # Two copper objects reach the actuator at the same time. A long cooldown
    # (relative to the hit window) prevents scheduling the second.
    cfg = _mk_cfg(**{"actuator.duration_s": 0.005, "actuator.cooldown_s": 1.0})
    t = _tracker(); c = SortingController(cfg)
    frames = []
    for f in range(5):
        frames.append((f, [
            _det(2, 300, 100 + f * 10, f),   # first copper
            _det(2, 700, 100 + f * 10, f),   # second copper, same y so same deadline
        ]))
    _feed(t, c, frames, cfg.frame_dt_s)
    outcomes = sorted(s.outcome for s in c.states.values())
    assert outcomes.count("scheduled") == 1
    assert outcomes.count("conflict") == 1


def test_duplicate_scheduling_prevented():
    """Same track observed for 20 frames must only commit one decision."""
    cfg = _mk_cfg()
    t = _tracker(); c = SortingController(cfg)
    frames = [(f, [_det(2, 500, 50 + f * 10, f)]) for f in range(20)]
    _feed(t, c, frames, cfg.frame_dt_s)
    sched_events = [e for e in c.events if e.kind == "schedule_ok"]
    assert len(sched_events) == 1
    # Exactly one actuator pulse per track.
    assert len({e.track_id for e in c.actuator.schedule}) == len(c.actuator.schedule) == 1


def test_margin_exactly_zero_is_accepted():
    """Hit window length > actuator duration by zero -> boundary accept."""
    cfg = _mk_cfg()
    t = _tracker(); c = SortingController(cfg)
    # Object length == duration * belt_speed. 0.01s * 1000 px/s = 10 px. Length 10 px.
    # t_enter < t_exit by exactly duration_s if length == duration*bs. So margin=0.
    frames = [(f, [_det(2, 500, 100 + f * 10, f, length_px=10)]) for f in range(5)]
    _feed(t, c, frames, cfg.frame_dt_s)
    state = list(c.states.values())[0]
    assert state.outcome == "scheduled"


def test_require_full_visibility_delays_decision():
    cfg = _mk_cfg(**{"controller.require_full_visibility_for_decision": True,
                     "controller.min_decision_hits": 1,
                     "controller.truncation_margin_px": 2.0})
    t = _tracker(); c = SortingController(cfg)
    # Trailing edge at y=1 at f=0 (truncated at top), moves +10 per frame.
    # Length 20, centroid moves 100, 110, 120...
    dets = []
    for f in range(5):
        cy = 11 + f * 10  # trailing = cy - 10 -> 1, 11, 21, 31, 41; margin 2 reached at f=1
        dets.append((f, [_det(2, 500, cy, f, length_px=20)]))
    _feed(t, c, dets, cfg.frame_dt_s)
    state = list(c.states.values())[0]
    assert state.outcome == "scheduled"
    # Must have been committed on frame >= 1 (where trailing_edge_y >= 2).
    assert state.decided_at_frame is not None and state.decided_at_frame >= 1


def test_deterministic_replay():
    cfg = _mk_cfg()
    def run():
        t = _tracker(); c = SortingController(cfg)
        frames = [(f, [_det(2, 500, 50 + f * 10, f), _det(1, 1500 if False else 300, 50 + f * 10, f)]) for f in range(10)]
        _feed(t, c, frames, cfg.frame_dt_s)
        return [(tid, s.outcome, s.fire_t_s) for tid, s in sorted(c.states.items())]
    assert run() == run()


def test_track_never_decided_marked_in_finalize():
    cfg = _mk_cfg(**{"controller.min_decision_hits": 10})
    t = _tracker(); c = SortingController(cfg)
    frames = [(f, [_det(2, 500, 100 + f * 10, f)]) for f in range(3)]
    _feed(t, c, frames, cfg.frame_dt_s)
    c.finalize(final_sim_t_s=1.0)
    assert list(c.states.values())[0].outcome == "never_decided"


def test_zero_belt_speed_rejected_by_config():
    with pytest.raises(Exception):
        SimulationConfig.model_validate({**BASE_CFG, "time": {**BASE_CFG["time"], "belt_speed_m_s": 0.0}})


def test_scheduling_outcome_independent_from_classification_correctness():
    """A track mislabeled by the tracker can still be SCHEDULED; the two axes are separate."""
    cfg = _mk_cfg()
    t = _tracker(); c = SortingController(cfg)
    # One steel ground-truth object that the detector mislabels as copper.
    frames = [(f, [_det(2, 500, 100 + f * 10, f)]) for f in range(5)]
    _feed(t, c, frames, cfg.frame_dt_s)
    state = list(c.states.values())[0]
    # Controller sees cls=2, so it schedules. Classification correctness is NOT its concern.
    assert state.outcome == "scheduled"
