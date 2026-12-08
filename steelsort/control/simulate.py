"""Deterministic end-to-end simulation: frames -> perception -> tracker -> controller.

The camera emits a frame every `cfg.frame_dt_s`. The perception+decision stack
is serial and takes `inference_latency + comm_latency` per processed frame.
When that exceeds the camera period, some frames are *dropped* (not processed)
so the effective perception cadence is slower than the camera.

Modelled as `frame_skip = ceil(effective_processing_period / frame_dt_s)`,
which is deterministic and depends only on the config. Dropped frames are
recorded in the event log for visibility.

The simulation separates three outcome axes, as the spec requires:

  (A) scheduling outcome:    scheduled | rejected | missed_deadline | conflict | never_decided
  (B) classification correctness: ground-truth class vs. aggregated (tracker-voted) class
  (C) simulated physical outcome: hit | miss, derived from the firing window
      and the ground-truth object's trailing/leading edge position at that time.

Recovery/purity in SteelSort is defined via (C) against ground-truth copper
identity: copper that was *hit* is "recovered".
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable
import json

from ..config import SimulationConfig
from ..dataset import Frame, load_sequence
from ..perception import OraclePerception, SyntheticNoisyPerception
from ..perception.base import Detection, Perception
from ..tracking import CentroidTracker
from .actuator import Actuator, ActuatorEvent
from .controller import SortingController, TrackState
from .events import Event


@dataclass
class SimulationResult:
    config: SimulationConfig
    frames_processed: list[int]
    frames_dropped: list[int]
    track_states: dict[int, TrackState]
    actuator_schedule: list[ActuatorEvent]
    events: list[Event]
    # Ground-truth cross-referenced metrics.
    gt_copper_track_ids: set[int]
    gt_steel_track_ids: set[int]
    hits_by_track: dict[int, bool]           # scheduled copper that physically intersected the actuator pulse
    classification_correct: dict[int, bool]  # aggregated cls_id == gt majority
    # Scheduling-outcome counts.
    counts: dict[str, int]

    def summary(self) -> dict:
        n_sched = self.counts.get("scheduled", 0)
        n_rej = self.counts.get("rejected", 0)
        n_miss = self.counts.get("missed_deadline", 0)
        n_conf = self.counts.get("conflict", 0)
        n_nd = self.counts.get("never_decided", 0)
        gt_copper = len(self.gt_copper_track_ids)
        gt_steel = len(self.gt_steel_track_ids)
        copper_hit = sum(1 for tid in self.gt_copper_track_ids if self.hits_by_track.get(tid, False))
        steel_hit = sum(1 for tid in self.gt_steel_track_ids if self.hits_by_track.get(tid, False))
        copper_recovery = copper_hit / gt_copper if gt_copper else 0.0
        steel_lost = steel_hit  # steel wrongly ejected
        steel_loss = steel_lost / gt_steel if gt_steel else 0.0
        remaining_steel = gt_steel - steel_lost
        remaining_copper = gt_copper - copper_hit
        purity_denom = remaining_steel + remaining_copper
        steel_purity = remaining_steel / purity_denom if purity_denom else 0.0
        return {
            "frames_processed": len(self.frames_processed),
            "frames_dropped": len(self.frames_dropped),
            "frame_skip": self.config.frame_skip,
            "effective_processing_period_s": self.config.effective_processing_period_s,
            "scheduling": {
                "scheduled": n_sched, "rejected": n_rej,
                "missed_deadline": n_miss, "conflict": n_conf,
                "never_decided": n_nd,
            },
            "ground_truth": {"copper_tracks": gt_copper, "steel_tracks": gt_steel},
            "physical_simulated": {
                "copper_hit": copper_hit, "steel_hit_wrongly": steel_hit,
                "copper_recovery": copper_recovery,
                "steel_loss": steel_loss, "steel_stream_purity": steel_purity,
            },
            "classification_accuracy_on_decided_tracks": (
                sum(1 for v in self.classification_correct.values() if v)
                / len(self.classification_correct)
            ) if self.classification_correct else 0.0,
        }


def _gt_class_for_track(track_history_cls_ids: list[int]) -> int | None:
    if not track_history_cls_ids:
        return None
    # Majority vote (ties broken toward 1=steel, which matches the dataset's prior).
    counts: dict[int, int] = {}
    for c in track_history_cls_ids:
        counts[c] = counts.get(c, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def run_simulation(
    cfg: SimulationConfig,
    frames: list[Frame],
    perception: Perception | None = None,
    *,
    gt_tracker: CentroidTracker | None = None,
) -> SimulationResult:
    """Run the full simulation over a list of consecutive frames.

    `perception` defaults to OraclePerception + (if cfg.synthetic.enabled) a
    SyntheticNoisyPerception wrapper. `gt_tracker` is an optional *ground-truth*
    tracker fed from the clean oracle, used only to derive per-track ground-truth
    class and physical-outcome evaluation. This keeps GT identity independent
    of whatever the simulated perception layer did.
    """
    if perception is None:
        base = OraclePerception(cfg.scale.image_width_px, cfg.scale.image_height_px)
        if cfg.synthetic.enabled:
            perception = SyntheticNoisyPerception(
                base, seed=cfg.synthetic.seed,
                miss_prob=cfg.synthetic.miss_prob, false_prob=cfg.synthetic.false_prob,
                class_confusion_prob=cfg.synthetic.class_confusion_prob,
                confidence_noise_std=cfg.synthetic.confidence_noise_std,
                localization_noise_px=cfg.synthetic.localization_noise_px,
                image_width_px=cfg.scale.image_width_px,
                image_height_px=cfg.scale.image_height_px,
            )
        else:
            perception = base

    sim_tracker = CentroidTracker(
        max_match_distance_px=cfg.tracker.max_match_distance_px,
        max_missed_frames=cfg.tracker.max_missed_frames,
        min_hits_to_confirm=cfg.tracker.min_hits_to_confirm,
        velocity_prior_px_per_frame=cfg.tracker.velocity_prior_px_per_frame,
    )
    controller = SortingController(cfg)
    extra_events: list[Event] = []

    # Ground-truth tracker always runs over the clean oracle, every frame.
    gt_oracle = OraclePerception(cfg.scale.image_width_px, cfg.scale.image_height_px)
    gt_tracker = gt_tracker or CentroidTracker(
        max_match_distance_px=cfg.tracker.max_match_distance_px,
        max_missed_frames=cfg.tracker.max_missed_frames,
        min_hits_to_confirm=cfg.tracker.min_hits_to_confirm,
        velocity_prior_px_per_frame=cfg.tracker.velocity_prior_px_per_frame,
    )
    gt_cls_history: dict[int, list[int]] = {}
    gt_trajectory: dict[int, list[tuple[float, float, float, float]]] = {}
    # (sim_t_s, leading_edge_y_px, trailing_edge_y_px, cls_id)

    k = cfg.frame_skip
    sim_t_s = 0.0
    processed: list[int] = []
    dropped: list[int] = []
    # Map from sim_tracker track_id to the GT track_id that most matches it, inferred
    # by spatial proximity at the processed-frame's time. For oracle mode without
    # synthetic noise, these coincide; we keep the translation so synthetic / model
    # modes still produce defensible GT linkage.
    sim_to_gt: dict[int, int] = {}

    for i, frame in enumerate(frames):
        # Ground-truth pass (every frame).
        gt_dets = gt_oracle.detect(frame, timestamp_s=sim_t_s)
        gt_tracked = gt_tracker.step(frame.index, gt_dets)
        for td in gt_tracked:
            gt_cls_history.setdefault(td.track_id, []).append(td.detection.cls_id)
            gt_trajectory.setdefault(td.track_id, []).append((
                sim_t_s, td.detection.leading_edge_y_px, td.detection.trailing_edge_y_px, td.detection.cls_id,
            ))

        if i % k != 0:
            dropped.append(frame.index)
            extra_events.append(Event(
                kind="frame_dropped", sim_t_s=sim_t_s, frame_index=frame.index,
                track_id=None, payload={"frame_skip": k},
            ))
            sim_t_s += cfg.frame_dt_s
            continue

        processed.append(frame.index)
        sim_dets = perception.detect(frame, timestamp_s=sim_t_s)
        sim_tracked = sim_tracker.step(frame.index, sim_dets)
        extra_events.append(Event(
            kind="frame_processed", sim_t_s=sim_t_s, frame_index=frame.index,
            track_id=None, payload={"n_detections": len(sim_dets), "n_tracked": len(sim_tracked)},
        ))
        controller.observe(sim_tracker, sim_tracked, frame_capture_t_s=sim_t_s)

        # Build sim->gt linkage by centroid nearest-neighbour each processed frame.
        gt_by_pos = {td.track_id: td.detection.centroid_px for td in gt_tracked}
        for td in sim_tracked:
            if td.track_id in sim_to_gt:
                continue
            cx, cy = td.detection.centroid_px
            best = None; best_d2 = float("inf")
            for gt_id, (gx, gy) in gt_by_pos.items():
                d2 = (gx - cx) ** 2 + (gy - cy) ** 2
                if d2 < best_d2:
                    best_d2 = d2; best = gt_id
            if best is not None and best_d2 <= cfg.tracker.max_match_distance_px ** 2:
                sim_to_gt[td.track_id] = best

        sim_t_s += cfg.frame_dt_s

    final_t = sim_t_s
    controller.finalize(final_t)

    # Partition GT tracks by majority class.
    gt_copper = {tid for tid, hist in gt_cls_history.items() if _gt_class_for_track(hist) == 2}
    gt_steel = {tid for tid, hist in gt_cls_history.items() if _gt_class_for_track(hist) == 1}

    # Classification correctness per *decided* sim track.
    cls_correct: dict[int, bool] = {}
    for sim_tid, state in controller.states.items():
        if state.outcome in ("pending", "never_decided"):
            continue
        gt_tid = sim_to_gt.get(sim_tid)
        if gt_tid is None:
            continue
        gt_cls = _gt_class_for_track(gt_cls_history[gt_tid])
        aggregated = state.detail.get("aggregated_cls_id")
        cls_correct[sim_tid] = (aggregated == gt_cls)

    # Physical outcome: for each SCHEDULED fire, check whether the GT object
    # (from the linked GT track) was within the actuator zone during the pulse.
    actuator_y = cfg.actuator_line_y_px
    hits_by_track: dict[int, bool] = {}
    for ev in controller.actuator.schedule:
        gt_tid = sim_to_gt.get(ev.track_id)
        hit = False
        if gt_tid is not None:
            traj = gt_trajectory[gt_tid]
            # Use the latest GT observation at or before fire time; extrapolate.
            earlier = [row for row in traj if row[0] <= ev.scheduled_fire_t_s] or [traj[0]]
            t_ref, y_lead, y_trail, _cls = earlier[-1]
            # Extrapolate at belt speed.
            belt_px_s = cfg.belt_speed_px_per_s
            dt = ev.scheduled_fire_t_s - t_ref
            y_lead_at_fire = y_lead + belt_px_s * dt
            y_trail_at_fire = y_trail + belt_px_s * dt
            # At any instant during the pulse, the object occupies [y_trail+bs*s, y_lead+bs*s]
            # for s in [0, duration_s]. The actuator y is hit iff y_trail_at_fire <= actuator_y
            # at some s AND y_lead_at_fire >= actuator_y at some s.
            # Simplify: object's leading edge covers actuator_y when y_lead + bs*s >= actuator_y
            # AND trailing edge still above actuator_y: y_trail + bs*s <= actuator_y.
            s_lead = (actuator_y - y_lead_at_fire) / belt_px_s  # time into pulse when lead reaches actuator
            s_trail = (actuator_y - y_trail_at_fire) / belt_px_s
            # Object in actuator zone for s in [s_lead, s_trail] (s_lead < s_trail).
            if s_lead <= ev.duration_s and s_trail >= 0:
                hit = True
        hits_by_track[ev.track_id] = hit
        extra_events.append(Event(
            kind="fire_executed", sim_t_s=ev.scheduled_fire_t_s,
            frame_index=None, track_id=ev.track_id,
            payload={"duration_s": ev.duration_s, "hit": hit, "linked_gt_track_id": gt_tid},
        ))

    # Aggregate counts.
    counts: dict[str, int] = {}
    for state in controller.states.values():
        counts[state.outcome] = counts.get(state.outcome, 0) + 1

    return SimulationResult(
        config=cfg,
        frames_processed=processed,
        frames_dropped=dropped,
        track_states=controller.states,
        actuator_schedule=controller.actuator.schedule,
        events=controller.events + extra_events,
        gt_copper_track_ids=gt_copper,
        gt_steel_track_ids=gt_steel,
        hits_by_track=hits_by_track,
        classification_correct=cls_correct,
        counts=counts,
    )
