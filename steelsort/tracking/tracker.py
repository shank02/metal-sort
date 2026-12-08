"""Lightweight centroid-distance tracker with a constant-velocity prior.

Association: greedy gated nearest-neighbour on predicted centroids. We use
greedy NN (sorted by squared distance) rather than the Hungarian algorithm
because pieces are physically well separated (a1 subset guarantees >=1 cm) and
we want a dependency-light, explainable implementation. Ambiguous assignments
-- cases where the chosen match's distance is close to the runner-up -- are
logged for later inspection.

Motion model: constant velocity along the belt (predominantly +y in pixel
space; a global prior is used before per-track history accumulates). Velocity
is updated with an EMA to smooth out polygon vertex-mean centroid wobble on
truncated objects.

Class label: because detections may be noisy (synthetic error model, or Mode B
model), each Track keeps a per-class confidence sum and reports the arg-max.

ID stability: tracks keep their id across brief misses (up to
`max_missed_frames`). After that they are retired and never reused. Confirmation
after `min_hits_to_confirm` observations suppresses one-frame flashes.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable
import math
import numpy as np

from ..perception.base import Detection


@dataclass
class Track:
    track_id: int
    cls_votes: dict[int, float]            # cls_id -> accumulated confidence
    centroid_px: tuple[float, float]       # last observed centroid
    velocity_px: tuple[float, float]       # per-frame displacement (x, y)
    last_frame_index: int
    first_frame_index: int
    hits: int
    misses: int
    last_detection: Detection | None
    history: list[tuple[int, float, float]] = field(default_factory=list)  # (frame, x, y) observed only
    confirmed: bool = False

    @property
    def cls_id(self) -> int:
        return max(self.cls_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def confidence(self) -> float:
        total = sum(self.cls_votes.values()) or 1.0
        return self.cls_votes[self.cls_id] / total

    def predict(self, dframes: int) -> tuple[float, float]:
        x, y = self.centroid_px
        vx, vy = self.velocity_px
        return x + vx * dframes, y + vy * dframes


@dataclass(frozen=True)
class TrackedDetection:
    """A detection associated to a Track, returned once per frame per track."""
    track_id: int
    detection: Detection
    is_new: bool
    is_confirmed: bool


class CentroidTracker:
    def __init__(
        self,
        max_match_distance_px: float,
        max_missed_frames: int,
        min_hits_to_confirm: int,
        velocity_prior_px_per_frame: float,
        ambiguity_ratio: float = 0.75,
    ) -> None:
        self.max_d2 = float(max_match_distance_px) ** 2
        self.max_missed = int(max_missed_frames)
        self.min_hits = int(min_hits_to_confirm)
        self.prior_v = (0.0, float(velocity_prior_px_per_frame))
        self.ambig_ratio = float(ambiguity_ratio)
        self._tracks: dict[int, Track] = {}
        self._retired: list[Track] = []
        self._next_id: int = 1
        self._last_frame_index: int | None = None
        self.ambiguity_log: list[dict] = []

    # ---- public API -------------------------------------------------------

    @property
    def active_tracks(self) -> list[Track]:
        return list(self._tracks.values())

    @property
    def retired_tracks(self) -> list[Track]:
        return list(self._retired)

    def all_tracks(self) -> list[Track]:
        return self.active_tracks + self._retired

    def step(self, frame_index: int, detections: list[Detection]) -> list[TrackedDetection]:
        dframes = 1 if self._last_frame_index is None else max(1, frame_index - self._last_frame_index)
        self._last_frame_index = frame_index

        # 1. Predict current centroids for active tracks.
        if self._tracks and detections:
            track_ids = list(self._tracks.keys())
            preds = np.array([self._tracks[tid].predict(dframes) for tid in track_ids])
            det_cs = np.array([d.centroid_px for d in detections])
            # pairwise squared distances: (T, D)
            diff = preds[:, None, :] - det_cs[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
        else:
            track_ids = list(self._tracks.keys())
            d2 = np.empty((len(track_ids), len(detections)))

        # 2. Greedy gated NN assignment.
        assigned_det: set[int] = set()
        assigned_track: set[int] = set()
        results: list[TrackedDetection] = []
        if track_ids and detections:
            # Sort all candidate pairs by distance.
            ti, di = np.unravel_index(np.argsort(d2, axis=None), d2.shape)
            for t_idx, d_idx in zip(ti, di):
                if d2[t_idx, d_idx] > self.max_d2:
                    break
                tid = track_ids[t_idx]
                if tid in assigned_track or d_idx in assigned_det:
                    continue
                # Ambiguity check: runner-up for this detection among unassigned tracks.
                col = d2[:, d_idx].copy()
                col[t_idx] = np.inf
                for other_t in assigned_track:
                    col[track_ids.index(other_t)] = np.inf
                runner_up = col.min() if col.size else np.inf
                if runner_up < self.max_d2 and d2[t_idx, d_idx] > self.ambig_ratio * runner_up:
                    self.ambiguity_log.append({
                        "frame": frame_index, "track_id": tid, "det_index": int(d_idx),
                        "d2": float(d2[t_idx, d_idx]), "runner_up_d2": float(runner_up),
                    })
                assigned_track.add(tid)
                assigned_det.add(int(d_idx))
                det = detections[int(d_idx)]
                track = self._tracks[tid]
                was_confirmed = track.confirmed
                self._update_track(track, det, dframes, frame_index)
                is_new_confirm = track.confirmed and not was_confirmed
                results.append(TrackedDetection(track_id=tid, detection=det,
                                                is_new=False, is_confirmed=track.confirmed))
                _ = is_new_confirm  # reserved for future event logging

        # 3. Unassigned detections -> new tracks.
        newly_spawned: set[int] = set()
        for d_idx, det in enumerate(detections):
            if d_idx in assigned_det:
                continue
            tid = self._spawn_track(det, frame_index)
            newly_spawned.add(tid)
            track = self._tracks[tid]
            results.append(TrackedDetection(track_id=tid, detection=det,
                                            is_new=True, is_confirmed=track.confirmed))

        # 4. Unassigned active tracks -> miss or retire.
        for tid in list(self._tracks.keys()):
            if tid in assigned_track or tid in newly_spawned:
                continue
            track = self._tracks[tid]
            track.misses += 1
            if track.misses > self.max_missed:
                self._retired.append(track)
                del self._tracks[tid]

        return results

    # ---- internals --------------------------------------------------------

    def _spawn_track(self, det: Detection, frame_index: int) -> int:
        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = Track(
            track_id=tid,
            cls_votes={det.cls_id: float(det.confidence)},
            centroid_px=det.centroid_px,
            velocity_px=self.prior_v,
            last_frame_index=frame_index,
            first_frame_index=frame_index,
            hits=1,
            misses=0,
            last_detection=det,
            history=[(frame_index, det.centroid_px[0], det.centroid_px[1])],
            confirmed=(1 >= self.min_hits),
        )
        return tid

    def _update_track(self, track: Track, det: Detection, dframes: int, frame_index: int) -> None:
        x0, y0 = track.centroid_px
        x1, y1 = det.centroid_px
        # Observed per-frame velocity since last sighting.
        vx_obs = (x1 - x0) / dframes
        vy_obs = (y1 - y0) / dframes
        if track.hits <= 1:
            vx, vy = vx_obs, vy_obs
        else:
            alpha = 0.5  # EMA smoothing
            vx = alpha * vx_obs + (1 - alpha) * track.velocity_px[0]
            vy = alpha * vy_obs + (1 - alpha) * track.velocity_px[1]
        track.centroid_px = (x1, y1)
        track.velocity_px = (vx, vy)
        track.last_frame_index = frame_index
        track.last_detection = det
        track.hits += 1
        track.misses = 0
        track.cls_votes[det.cls_id] = track.cls_votes.get(det.cls_id, 0.0) + float(det.confidence)
        track.history.append((frame_index, x1, y1))
        if not track.confirmed and track.hits >= self.min_hits:
            track.confirmed = True
