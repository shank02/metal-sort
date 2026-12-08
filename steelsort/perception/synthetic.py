"""Seeded synthetic error model layered on top of any Perception.

Applies, in order, per oracle detection:
  - drop with probability `miss_prob`
  - flip class (steel<->copper) with probability `class_confusion_prob`
  - add Gaussian confidence noise and clip to [0, 1]
  - shift centroid/bbox/polygon by Gaussian noise of std `localization_noise_px`

Then, with probability `false_prob` per frame, inject one spurious detection
near a random image location. Confidence of injected detection is low-mid
(0.3-0.6).

Determinism: the RNG is seeded once per instance and advances deterministically
with frame index, so replaying the same sequence yields identical output. The
source is retagged "synthetic" so simulation and logs cannot mistake this for
either oracle truth or a model.
"""
from __future__ import annotations
import numpy as np

from ..dataset import Frame
from .base import Detection, Perception


class SyntheticNoisyPerception:
    def __init__(
        self,
        base: Perception,
        seed: int,
        miss_prob: float = 0.0,
        false_prob: float = 0.0,
        class_confusion_prob: float = 0.0,
        confidence_noise_std: float = 0.0,
        localization_noise_px: float = 0.0,
        image_width_px: int = 3840,
        image_height_px: int = 2160,
    ) -> None:
        self._base = base
        self._seed = int(seed)
        self.miss_prob = float(miss_prob)
        self.false_prob = float(false_prob)
        self.class_confusion_prob = float(class_confusion_prob)
        self.confidence_noise_std = float(confidence_noise_std)
        self.localization_noise_px = float(localization_noise_px)
        self.w = int(image_width_px)
        self.h = int(image_height_px)

    def _rng(self, frame_index: int) -> np.random.Generator:
        # A per-frame substream keeps determinism independent of call order.
        return np.random.default_rng((self._seed, frame_index))

    def detect(self, frame: Frame, timestamp_s: float) -> list[Detection]:
        rng = self._rng(frame.index)
        out: list[Detection] = []
        for det in self._base.detect(frame, timestamp_s):
            if rng.random() < self.miss_prob:
                continue
            cls_id = det.cls_id
            if rng.random() < self.class_confusion_prob:
                cls_id = 2 if cls_id == 1 else 1
            conf = det.confidence
            if self.confidence_noise_std > 0:
                conf = float(np.clip(conf + rng.normal(0.0, self.confidence_noise_std), 0.0, 1.0))
            poly = det.polygon_px
            cx, cy = det.centroid_px
            x0, y0, x1, y1 = det.bbox_px
            if self.localization_noise_px > 0:
                dx, dy = rng.normal(0.0, self.localization_noise_px, size=2)
                poly = poly + np.array([dx, dy])
                cx += dx; cy += dy
                x0 += dx; x1 += dx; y0 += dy; y1 += dy
            out.append(Detection(
                cls_id=cls_id,
                polygon_px=poly,
                bbox_px=(float(x0), float(y0), float(x1), float(y1)),
                centroid_px=(float(cx), float(cy)),
                area_px2=det.area_px2,
                frame_index=det.frame_index,
                timestamp_s=det.timestamp_s,
                confidence=conf,
                source="synthetic",
            ))
        if rng.random() < self.false_prob:
            # Inject one spurious detection at a random location.
            cx = float(rng.uniform(0.1 * self.w, 0.9 * self.w))
            cy = float(rng.uniform(0.1 * self.h, 0.9 * self.h))
            r = 40.0  # small square blob
            poly = np.array([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]])
            cls_id = int(rng.choice([1, 2]))
            conf = float(rng.uniform(0.3, 0.6))
            out.append(Detection(
                cls_id=cls_id,
                polygon_px=poly,
                bbox_px=(cx - r, cy - r, cx + r, cy + r),
                centroid_px=(cx, cy),
                area_px2=(2 * r) ** 2,
                frame_index=frame.index,
                timestamp_s=float(timestamp_s),
                confidence=conf,
                source="synthetic",
            ))
        return out
