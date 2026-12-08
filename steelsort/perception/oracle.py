"""Oracle "perception": ground-truth labels as detections.

This is NOT inference. Always tagged source="oracle" so downstream code,
logs, and UI can refuse to call it a model.
"""
from __future__ import annotations
import numpy as np

from ..dataset import Frame
from .base import Detection


class OraclePerception:
    """Converts YOLO-seg polygons (normalized) into Detection objects in pixel
    coordinates of a chosen raw image resolution.

    Confidence is 1.0 for the oracle (ground truth). Polygon vertex mean is
    used as the centroid, matching dataset.Instance.centroid.
    """

    def __init__(self, image_width_px: int, image_height_px: int) -> None:
        self.w = int(image_width_px)
        self.h = int(image_height_px)

    def detect(self, frame: Frame, timestamp_s: float) -> list[Detection]:
        out: list[Detection] = []
        for inst in frame.instances:
            poly_px = inst.polygon.copy()
            poly_px[:, 0] *= self.w
            poly_px[:, 1] *= self.h
            x0, y0 = poly_px.min(axis=0)
            x1, y1 = poly_px.max(axis=0)
            cx, cy = poly_px.mean(axis=0)
            # Shoelace area in pixel units
            x, y = poly_px[:, 0], poly_px[:, 1]
            area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            out.append(Detection(
                cls_id=inst.cls_id,
                polygon_px=poly_px,
                bbox_px=(float(x0), float(y0), float(x1), float(y1)),
                centroid_px=(float(cx), float(cy)),
                area_px2=area,
                frame_index=frame.index,
                timestamp_s=float(timestamp_s),
                confidence=1.0,
                source="oracle",
            ))
        return out
