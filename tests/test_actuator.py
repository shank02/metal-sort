from __future__ import annotations
import pytest

from steelsort.control.actuator import Actuator


def test_rejects_invalid_duration():
    with pytest.raises(ValueError):
        Actuator(duration_s=0.0, cooldown_s=0.01)


def test_rejects_negative_cooldown():
    with pytest.raises(ValueError):
        Actuator(duration_s=0.02, cooldown_s=-0.01)


def test_single_fire_ok():
    a = Actuator(duration_s=0.02, cooldown_s=0.01)
    r = a.try_schedule(track_id=1, fire_t_s=0.1)
    assert r.status == "ok"
    assert r.event is not None
    assert r.event.scheduled_fire_t_s == pytest.approx(0.1)
    assert r.event.busy_end_t_s == pytest.approx(0.1 + 0.02 + 0.01)


def test_second_fire_conflicts_inside_pulse_plus_cooldown():
    a = Actuator(duration_s=0.02, cooldown_s=0.01)
    assert a.try_schedule(1, 0.1).status == "ok"
    # Overlaps the cooldown tail.
    r = a.try_schedule(2, 0.115)
    assert r.status == "conflict"
    assert r.conflict_with_track_id == 1


def test_second_fire_ok_after_cooldown():
    a = Actuator(duration_s=0.02, cooldown_s=0.01)
    assert a.try_schedule(1, 0.1).status == "ok"
    # Exactly at busy_end: open-interval -> admissible.
    r = a.try_schedule(2, 0.1 + 0.02 + 0.01)
    assert r.status == "ok"


def test_conflict_reports_earliest_overlap():
    a = Actuator(duration_s=0.02, cooldown_s=0.01)
    assert a.try_schedule(1, 0.10).status == "ok"
    assert a.try_schedule(2, 0.20).status == "ok"
    r = a.try_schedule(3, 0.11)
    assert r.status == "conflict"
    assert r.conflict_with_track_id == 1


def test_schedule_kept_sorted_by_fire_time():
    a = Actuator(duration_s=0.01, cooldown_s=0.0)
    a.try_schedule(1, 0.30)
    a.try_schedule(2, 0.10)
    a.try_schedule(3, 0.20)
    times = [e.scheduled_fire_t_s for e in a.schedule]
    assert times == sorted(times)
