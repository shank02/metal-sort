"""Perception protocol: one call per frame -> list of detections.

Coordinates are in **pixels of the raw 3840x2160 image**, regardless of whether
the working-set JPEG was resized -- labels in SteelDS are normalized so this is
resolution-independent and the whole stack can stay in a single coordinate space.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, Literal, Protocol

import numpy as np

from ..dataset import Frame

DetectionSource = Literal["oracle", "synthetic", "model"]


@dataclass(frozen=True)
class Detection:
    cls_id: int                              # 1 steel, 2 copper
    polygon_px: np.ndarray                   # (N, 2), pixel coords of raw image
    bbox_px: tuple[float, float, float, float]  # x0, y0, x1, y1
    centroid_px: tuple[float, float]         # x, y
    area_px2: float
    frame_index: int
    timestamp_s: float
    confidence: float
    source: DetectionSource

    @property
    def leading_edge_y_px(self) -> float:
        """Furthest-along-the-belt point (belt moves top->bottom, so max y)."""
        return float(self.polygon_px[:, 1].max())

    @property
    def trailing_edge_y_px(self) -> float:
        return float(self.polygon_px[:, 1].min())

    @property
    def length_along_belt_px(self) -> float:
        return self.leading_edge_y_px - self.trailing_edge_y_px


class Perception(Protocol):
    """One call per frame. Receives the Frame (from dataset.load_sequence)
    plus its timestamp and returns the detections for that frame."""

    def detect(self, frame: Frame, timestamp_s: float) -> list[Detection]: ...
