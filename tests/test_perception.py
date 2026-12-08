from __future__ import annotations
import numpy as np
import pytest

from steelsort.dataset import Frame, Instance
from steelsort.perception import OraclePerception, SyntheticNoisyPerception


def _frame(idx: int, *insts: Instance) -> Frame:
    return Frame(path=None, run="train4", index=idx, instances=tuple(insts))


def _unit_square(cls: int) -> Instance:
    poly = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    return Instance(cls_id=cls, polygon=poly)


def test_oracle_scales_to_pixel_coords():
    oracle = OraclePerception(image_width_px=1000, image_height_px=500)
    frame = _frame(5, _unit_square(1))
    [det] = oracle.detect(frame, timestamp_s=0.05)
    assert det.source == "oracle"
    assert det.confidence == 1.0
    assert det.frame_index == 5
    assert det.timestamp_s == pytest.approx(0.05)
    assert det.bbox_px == pytest.approx((100.0, 50.0, 900.0, 450.0))
    assert det.centroid_px == pytest.approx((500.0, 250.0))
    # Scaled unit-square area: 800 * 400.
    assert det.area_px2 == pytest.approx(800 * 400, rel=1e-9)


def test_oracle_leading_edge_is_max_y():
    det = OraclePerception(1000, 500).detect(_frame(0, _unit_square(2)), 0.0)[0]
    assert det.leading_edge_y_px == pytest.approx(450.0)
    assert det.trailing_edge_y_px == pytest.approx(50.0)


def test_synthetic_miss_prob_1_drops_everything():
    oracle = OraclePerception(1000, 500)
    noisy = SyntheticNoisyPerception(oracle, seed=0, miss_prob=1.0,
                                     image_width_px=1000, image_height_px=500)
    assert noisy.detect(_frame(0, _unit_square(1), _unit_square(2)), 0.0) == []


def test_synthetic_class_confusion_flips():
    oracle = OraclePerception(1000, 500)
    noisy = SyntheticNoisyPerception(oracle, seed=1, class_confusion_prob=1.0,
                                     image_width_px=1000, image_height_px=500)
    [a, b] = noisy.detect(_frame(0, _unit_square(1), _unit_square(2)), 0.0)
    assert {a.cls_id, b.cls_id} == {1, 2}
    # The steel was flipped to copper and vice versa.
    assert a.cls_id == 2 and b.cls_id == 1
    assert all(d.source == "synthetic" for d in [a, b])


def test_synthetic_is_deterministic_for_fixed_seed():
    oracle = OraclePerception(1000, 500)
    cfg = dict(seed=42, miss_prob=0.3, false_prob=0.5, class_confusion_prob=0.2,
               confidence_noise_std=0.1, localization_noise_px=5.0,
               image_width_px=1000, image_height_px=500)
    a = SyntheticNoisyPerception(oracle, **cfg)
    b = SyntheticNoisyPerception(oracle, **cfg)
    frame = _frame(7, _unit_square(1), _unit_square(2), _unit_square(1))
    ra = a.detect(frame, 0.07)
    rb = b.detect(frame, 0.07)
    assert len(ra) == len(rb)
    for da, db in zip(ra, rb):
        assert da.cls_id == db.cls_id
        assert da.centroid_px == pytest.approx(db.centroid_px)
        assert da.confidence == pytest.approx(db.confidence)


def test_synthetic_different_seed_differs():
    oracle = OraclePerception(1000, 500)
    cfg = dict(miss_prob=0.5, false_prob=0.5, localization_noise_px=5.0,
               image_width_px=1000, image_height_px=500)
    frame = _frame(0, *(_unit_square(1) for _ in range(5)))
    ra = SyntheticNoisyPerception(oracle, seed=1, **cfg).detect(frame, 0.0)
    rb = SyntheticNoisyPerception(oracle, seed=2, **cfg).detect(frame, 0.0)
    # Localization noise is seeded; two independent seeds must diverge.
    sig_a = (len(ra), [d.centroid_px for d in ra])
    sig_b = (len(rb), [d.centroid_px for d in rb])
    assert sig_a != sig_b
