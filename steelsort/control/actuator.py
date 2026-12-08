"""Single-nozzle, full-belt-width actuator model.

The nozzle is treated as a point along the belt axis with a firing *pulse* of
`duration_s` plus a `cooldown_s` lockout. The actuator holds a sorted list of
busy intervals; a new fire request is admissible iff its pulse plus cooldown
does not overlap any existing busy interval.

The actuator does NOT decide whether an object was hit. That is a separate
simulation step that cross-references the physical object trajectory with the
fire timing (see controller.simulate_physical_outcome). Keeping these apart
makes it easy to report scheduling outcomes vs. simulated physical outcomes
separately, which the spec requires.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class ActuatorEvent:
    """One scheduled or executed pulse."""
    track_id: int
    scheduled_fire_t_s: float
    duration_s: float
    cooldown_s: float

    @property
    def busy_end_t_s(self) -> float:
        return self.scheduled_fire_t_s + self.duration_s + self.cooldown_s


ScheduleStatus = Literal["ok", "conflict"]


@dataclass(frozen=True)
class ScheduleAttempt:
    status: ScheduleStatus
    event: ActuatorEvent | None
    conflict_with_track_id: int | None = None
    conflict_with_fire_t_s: float | None = None


class Actuator:
    def __init__(self, duration_s: float, cooldown_s: float) -> None:
        if duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be non-negative")
        self.duration_s = float(duration_s)
        self.cooldown_s = float(cooldown_s)
        self._schedule: list[ActuatorEvent] = []

    @property
    def schedule(self) -> list[ActuatorEvent]:
        return list(self._schedule)

    def try_schedule(self, track_id: int, fire_t_s: float) -> ScheduleAttempt:
        """First-deadline-first conflict policy: existing schedule wins; new
        requests that overlap are rejected with a conflict reason.
        """
        new_start, new_end = fire_t_s, fire_t_s + self.duration_s + self.cooldown_s
        for ev in self._schedule:
            ev_start, ev_end = ev.scheduled_fire_t_s, ev.busy_end_t_s
            if new_start < ev_end and ev_start < new_end:  # open-interval overlap
                return ScheduleAttempt(
                    status="conflict", event=None,
                    conflict_with_track_id=ev.track_id,
                    conflict_with_fire_t_s=ev.scheduled_fire_t_s,
                )
        ev = ActuatorEvent(
            track_id=int(track_id),
            scheduled_fire_t_s=float(fire_t_s),
            duration_s=self.duration_s,
            cooldown_s=self.cooldown_s,
        )
        # Keep sorted by fire time for inspection; small lists, insertion sort fine.
        pos = 0
        while pos < len(self._schedule) and self._schedule[pos].scheduled_fire_t_s < ev.scheduled_fire_t_s:
            pos += 1
        self._schedule.insert(pos, ev)
        return ScheduleAttempt(status="ok", event=ev)
