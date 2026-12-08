"""Sorting controller: tracked detections -> actuator schedule.

Consumes `TrackedDetection` only (never raw images), has no FastAPI/UI
dependency, and runs deterministically for a fixed config and sequence.

Decision policy (one commit per track):
  - Wait until the tracker has produced at least `min_decision_hits` hits for
    the track AND the track is confirmed.
  - If `require_full_visibility_for_decision` is set, wait until the track's
    trailing edge has moved below the top of the frame (defeats centroid bias
    on objects truncated as they enter the field of view).
  - At the moment of commit:
        decision_t_s = frame_capture_t_s + inference_latency + comm_latency
        belt_speed_px_s = belt_speed_m_s * px_per_m
        t_enter_zone = frame_capture_t_s + (actuator_y - leading_edge_y) / belt_speed_px_s
        t_exit_zone  = frame_capture_t_s + (actuator_y - trailing_edge_y) / belt_speed_px_s
        fire_t_s     = max(t_enter_zone, decision_t_s + actuator_response_s)
    The track is SCHEDULED iff:
        cls_id == 2 (copper)  AND
        confidence >= threshold                              -> else schedule_rejected
        fire_t_s + duration_s <= t_exit_zone                 -> else schedule_missed_deadline
        actuator.try_schedule(...) returns "ok"              -> else schedule_conflict

Classification correctness (track.cls_id vs. ground-truth) is NOT entangled
with scheduling. The simulate layer computes it by cross-referencing with the
ground-truth labels, separately.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

from ..config import SimulationConfig
from ..tracking import CentroidTracker, TrackedDetection
from .actuator import Actuator, ActuatorEvent, ScheduleAttempt
from .events import Event


DecisionOutcome = Literal[
    "pending",            # not yet decided
    "scheduled",          # fire request accepted
    "rejected",           # wrong class or confidence too low
    "missed_deadline",    # too late: decision came after the hit window closed
    "conflict",           # actuator busy with an earlier-deadline target
    "never_decided",      # track disappeared before meeting commit criteria
]


@dataclass
class TrackState:
    """Controller's per-track memory."""
    track_id: int
    outcome: DecisionOutcome = "pending"
    decided_at_frame: int | None = None
    decided_at_sim_t_s: float | None = None
    last_frame_capture_t_s: float | None = None
    last_leading_edge_y_px: float | None = None
    last_trailing_edge_y_px: float | None = None
    last_cls_id: int | None = None
    last_confidence: float | None = None
    last_hits: int = 0
    fire_t_s: float | None = None             # scheduled fire time, if any
    detail: dict = field(default_factory=dict)


@dataclass
class TrackDecision:
    """A one-shot result returned by SortingController.observe()."""
    track_id: int
    outcome: DecisionOutcome
    events: list[Event]


class SortingController:
    def __init__(self, cfg: SimulationConfig, actuator: Actuator | None = None) -> None:
        self.cfg = cfg
        self.actuator = actuator or Actuator(cfg.actuator.duration_s, cfg.actuator.cooldown_s)
        self._states: dict[int, TrackState] = {}
        self._events: list[Event] = []

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    @property
    def states(self) -> dict[int, TrackState]:
        return dict(self._states)

    # ---- public API -------------------------------------------------------

    def observe(
        self,
        tracker: CentroidTracker,
        tracked: list[TrackedDetection],
        frame_capture_t_s: float,
    ) -> list[TrackDecision]:
        """Called once per processed frame with the tracker's output."""
        decisions: list[TrackDecision] = []
        for td in tracked:
            state = self._states.setdefault(td.track_id, TrackState(track_id=td.track_id))
            # Update observation state.
            det = td.detection
            state.last_frame_capture_t_s = frame_capture_t_s
            state.last_leading_edge_y_px = det.leading_edge_y_px
            state.last_trailing_edge_y_px = det.trailing_edge_y_px
            state.last_cls_id = det.cls_id
            state.last_confidence = det.confidence
            track = tracker._tracks.get(td.track_id)  # noqa: SLF001
            if track is not None:
                state.last_hits = track.hits
                aggregated_cls = track.cls_id
            else:
                aggregated_cls = det.cls_id
            # Confidence threshold is checked against the current detection's
            # perception confidence -- the "best observation" policy from the spec.
            # The tracker's class *vote* (copper vs. steel) stabilises the class;
            # the threshold is about the raw perception's own confidence.
            aggregated_conf = det.confidence

            self._log(Event(
                kind="track_observed", sim_t_s=frame_capture_t_s,
                frame_index=det.frame_index, track_id=td.track_id,
                payload={
                    "leading_edge_y_px": det.leading_edge_y_px,
                    "trailing_edge_y_px": det.trailing_edge_y_px,
                    "aggregated_cls_id": aggregated_cls,
                    "aggregated_confidence": aggregated_conf,
                    "hits": state.last_hits,
                    "is_new": td.is_new, "is_confirmed": td.is_confirmed,
                },
            ))

            if state.outcome != "pending":
                continue
            if not td.is_confirmed:
                continue
            if state.last_hits < self.cfg.controller.min_decision_hits:
                continue
            if self.cfg.controller.require_full_visibility_for_decision:
                if det.trailing_edge_y_px < self.cfg.controller.truncation_margin_px:
                    continue

            decisions.append(self._decide(state, aggregated_cls, aggregated_conf, frame_capture_t_s, det.frame_index))
        return decisions

    def finalize(self, final_sim_t_s: float) -> None:
        """Mark any still-pending tracks as 'never_decided'. Call at end-of-run."""
        for tid, state in self._states.items():
            if state.outcome == "pending":
                state.outcome = "never_decided"
                self._log(Event(
                    kind="track_never_decided", sim_t_s=final_sim_t_s,
                    frame_index=None, track_id=tid, payload={},
                ))

    # ---- decision core ----------------------------------------------------

    def _decide(
        self,
        state: TrackState,
        cls_id: int,
        confidence: float,
        frame_capture_t_s: float,
        frame_index: int,
    ) -> TrackDecision:
        cfg = self.cfg
        decision_t_s = frame_capture_t_s + cfg.latency.inference_latency_s + cfg.latency.comm_latency_s
        state.decided_at_frame = frame_index
        state.decided_at_sim_t_s = decision_t_s

        belt_speed_px_s = cfg.belt_speed_px_per_s
        actuator_y = cfg.actuator_line_y_px
        # Time to reach the actuator line: leading edge enters, trailing edge exits.
        t_enter = frame_capture_t_s + (actuator_y - state.last_leading_edge_y_px) / belt_speed_px_s
        t_exit = frame_capture_t_s + (actuator_y - state.last_trailing_edge_y_px) / belt_speed_px_s

        detail = {
            "decision_t_s": decision_t_s,
            "t_enter_zone_s": t_enter,
            "t_exit_zone_s": t_exit,
            "leading_edge_y_px": state.last_leading_edge_y_px,
            "trailing_edge_y_px": state.last_trailing_edge_y_px,
            "aggregated_cls_id": cls_id,
            "aggregated_confidence": confidence,
            "inference_latency_s": cfg.latency.inference_latency_s,
            "comm_latency_s": cfg.latency.comm_latency_s,
            "actuator_response_s": cfg.latency.actuator_response_s,
            "actuator_duration_s": cfg.actuator.duration_s,
        }
        self._log(Event(
            kind="decision_committed", sim_t_s=decision_t_s,
            frame_index=frame_index, track_id=state.track_id, payload=detail,
        ))

        if cls_id != 2 or confidence < cfg.controller.confidence_threshold:
            state.outcome = "rejected"
            state.detail = detail
            self._log(Event(
                kind="schedule_rejected", sim_t_s=decision_t_s,
                frame_index=frame_index, track_id=state.track_id,
                payload={**detail, "reason": "wrong_class" if cls_id != 2 else "low_confidence"},
            ))
            return TrackDecision(state.track_id, state.outcome, self._events[-2:])

        earliest_fire = decision_t_s + cfg.latency.actuator_response_s
        fire_t_s = max(t_enter, earliest_fire)
        margin_s = t_exit - fire_t_s - cfg.actuator.duration_s
        detail.update({
            "earliest_fire_t_s": earliest_fire,
            "proposed_fire_t_s": fire_t_s,
            "margin_s": margin_s,
        })
        if margin_s < 0:
            state.outcome = "missed_deadline"
            state.detail = detail
            self._log(Event(
                kind="schedule_missed_deadline", sim_t_s=decision_t_s,
                frame_index=frame_index, track_id=state.track_id, payload=detail,
            ))
            return TrackDecision(state.track_id, state.outcome, self._events[-2:])

        attempt = self.actuator.try_schedule(state.track_id, fire_t_s)
        if attempt.status == "conflict":
            state.outcome = "conflict"
            state.detail = detail
            self._log(Event(
                kind="schedule_conflict", sim_t_s=decision_t_s,
                frame_index=frame_index, track_id=state.track_id,
                payload={**detail, "conflict_with_track_id": attempt.conflict_with_track_id,
                         "conflict_with_fire_t_s": attempt.conflict_with_fire_t_s},
            ))
            return TrackDecision(state.track_id, state.outcome, self._events[-2:])

        state.outcome = "scheduled"
        state.fire_t_s = fire_t_s
        state.detail = detail
        self._log(Event(
            kind="schedule_ok", sim_t_s=decision_t_s,
            frame_index=frame_index, track_id=state.track_id,
            payload={**detail, "fire_t_s": fire_t_s},
        ))
        return TrackDecision(state.track_id, state.outcome, self._events[-2:])

    # ---- helpers ----------------------------------------------------------

    def _log(self, event: Event) -> None:
        self._events.append(event)
