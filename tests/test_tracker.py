from __future__ import annotations
import numpy as np

from steelsort.perception.base import Detection
from steelsort.tracking import CentroidTracker


def _det(cls: int, cx: float, cy: float, *, frame: int, conf: float = 1.0,
         src: str = "oracle") -> Detection:
    poly = np.array([[cx - 10, cy - 10], [cx + 10, cy - 10],
                     [cx + 10, cy + 10], [cx - 10, cy + 10]], dtype=float)
    return Detection(
        cls_id=cls, polygon_px=poly, bbox_px=(cx - 10, cy - 10, cx + 10, cy + 10),
        centroid_px=(cx, cy), area_px2=400.0, frame_index=frame,
        timestamp_s=frame * 0.01, confidence=conf, source=src,
    )


def test_single_object_through_frames_keeps_one_id():
    t = CentroidTracker(max_match_distance_px=50, max_missed_frames=2,
                        min_hits_to_confirm=2, velocity_prior_px_per_frame=14)
    ids = []
    for f in range(5):
        y = 100 + f * 14
        out = t.step(f, [_det(1, 500, y, frame=f)])
        ids.append(out[0].track_id)
    assert len(set(ids)) == 1
    track = t.active_tracks[0]
    assert track.hits == 5 and track.misses == 0
    assert track.confirmed


def test_min_hits_to_confirm_suppresses_single_frame():
    t = CentroidTracker(max_match_distance_px=50, max_missed_frames=2,
                        min_hits_to_confirm=3, velocity_prior_px_per_frame=14)
    out0 = t.step(0, [_det(2, 500, 100, frame=0)])
    assert not out0[0].is_confirmed
    # Nothing seen for a few frames: track is retired.
    for f in range(1, 4):
        t.step(f, [])
    assert t.active_tracks == []
    assert len(t.retired_tracks) == 1 and not t.retired_tracks[0].confirmed


def test_missed_detection_bridging():
    t = CentroidTracker(max_match_distance_px=60, max_missed_frames=2,
                        min_hits_to_confirm=1, velocity_prior_px_per_frame=14)
    t.step(0, [_det(1, 500, 100, frame=0)])
    tid = t.active_tracks[0].track_id
    t.step(1, [_det(1, 500, 114, frame=1)])
    t.step(2, [])  # one missed frame
    out = t.step(3, [_det(1, 500, 142, frame=3)])
    assert out[0].track_id == tid
    assert t.active_tracks[0].hits == 3


def test_track_retired_after_max_misses():
    t = CentroidTracker(max_match_distance_px=60, max_missed_frames=2,
                        min_hits_to_confirm=1, velocity_prior_px_per_frame=14)
    t.step(0, [_det(1, 500, 100, frame=0)])
    for f in range(1, 5):
        t.step(f, [])
    assert t.active_tracks == []
    assert len(t.retired_tracks) == 1


def test_entry_and_exit_separate_tracks():
    """One object enters, moves through, exits; later a new object enters."""
    t = CentroidTracker(max_match_distance_px=60, max_missed_frames=1,
                        min_hits_to_confirm=1, velocity_prior_px_per_frame=14)
    # Object A at y=100..142 (frames 0..3), then disappears.
    for f, y in enumerate([100, 114, 128, 142]):
        t.step(f, [_det(1, 500, y, frame=f)])
    # Gap long enough to retire.
    t.step(4, [])
    t.step(5, [])
    # Object B enters.
    out = t.step(6, [_det(2, 500, 100, frame=6)])
    assert len(t.retired_tracks) == 1
    assert out[0].track_id != t.retired_tracks[0].track_id


def test_two_objects_distinct_ids():
    t = CentroidTracker(max_match_distance_px=60, max_missed_frames=2,
                        min_hits_to_confirm=1, velocity_prior_px_per_frame=14)
    out = t.step(0, [_det(1, 500, 100, frame=0), _det(1, 1500, 100, frame=0)])
    assert len({r.track_id for r in out}) == 2
    out = t.step(1, [_det(1, 500, 114, frame=1), _det(1, 1500, 114, frame=1)])
    assert len({r.track_id for r in out}) == 2
    # Each stayed a single track.
    assert t._next_id == 3  # noqa: SLF001 -- intentional invariant check


def test_class_votes_resolve_to_majority():
    t = CentroidTracker(max_match_distance_px=50, max_missed_frames=2,
                        min_hits_to_confirm=1, velocity_prior_px_per_frame=14)
    t.step(0, [_det(1, 500, 100, frame=0, conf=0.9)])   # steel strong
    t.step(1, [_det(2, 500, 114, frame=1, conf=0.3)])   # copper weak
    t.step(2, [_det(1, 500, 128, frame=2, conf=0.9)])   # steel strong
    assert t.active_tracks[0].cls_id == 1


def test_deterministic_replay():
    def run():
        t = CentroidTracker(max_match_distance_px=60, max_missed_frames=2,
                            min_hits_to_confirm=1, velocity_prior_px_per_frame=14)
        ids = []
        for f in range(5):
            out = t.step(f, [_det(1, 500, 100 + f * 14, frame=f),
                             _det(2, 1500, 100 + f * 14, frame=f)])
            ids.extend((r.track_id, r.detection.cls_id) for r in sorted(out, key=lambda r: r.detection.centroid_px[0]))
        return ids
    assert run() == run()
