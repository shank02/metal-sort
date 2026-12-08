"""Structured event log for the sorting controller.

Every observable step in the simulation becomes one Event dict. JSONL on disk;
Python dataclasses in memory. Events are deliberately flat (no nested dataclasses)
so they round-trip through json.dumps without custom encoders.

An Event has:
  - kind: discrete category (see EventKind)
  - sim_t_s: simulation clock in seconds
  - frame_index: originating camera frame (if any)
  - track_id: originating track (if any)
  - payload: a dict of category-specific fields
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Iterable, Literal
import json

EventKind = Literal[
    "frame_processed",
    "frame_dropped",
    "track_observed",
    "decision_committed",
    "schedule_ok",
    "schedule_rejected",       # confidence or class
    "schedule_missed_deadline",
    "schedule_conflict",
    "fire_executed",
    "track_never_decided",
]


@dataclass(frozen=True)
class Event:
    kind: EventKind
    sim_t_s: float
    frame_index: int | None = None
    track_id: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "sim_t_s": self.sim_t_s,
            "frame_index": self.frame_index,
            "track_id": self.track_id,
            **self.payload,
        }


def write_jsonl(events: Iterable[Event], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for e in events:
            f.write(json.dumps(e.to_dict(), separators=(",", ":")) + "\n")
            n += 1
    return n
