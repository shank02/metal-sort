"""Tests for steelsort.dataset (M0 carry-over).

Covers synthetic label files (no real data required) plus a real-data
spot-check that reflects M0 report numbers.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest

from steelsort.dataset import Frame, Instance, load_instances, load_sequence, CLASS_NAMES


def _write_label(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def test_classes_steel_and_copper_only():
    assert CLASS_NAMES == {1: "steel", 2: "copper"}


def test_load_instances_parses_normalized_polygon(tmp_path):
    lbl = tmp_path / "x.txt"
    _write_label(lbl, ["1 0.1 0.1 0.9 0.1 0.9 0.9"])  # triangle, 3 vertices (6 floats = 3 pts)
    insts = load_instances(lbl)
    assert len(insts) == 1
    assert insts[0].cls_id == 1
    assert insts[0].cls_name == "steel"
    assert insts[0].polygon.shape == (3, 2)
    assert insts[0].polygon.min() >= 0.0 and insts[0].polygon.max() <= 1.0


def test_load_instances_missing_file_means_empty(tmp_path):
    assert load_instances(tmp_path / "nope.txt") == ()


def test_load_instances_rejects_unknown_class(tmp_path):
    lbl = tmp_path / "x.txt"
    _write_label(lbl, ["0 0.1 0.1 0.9 0.1 0.9 0.9"])
    with pytest.raises(ValueError, match="unexpected class"):
        load_instances(lbl)


@pytest.mark.parametrize("line", [
    "1 0.1",                      # not a multiple of 2 after class
    "1 0.1 0.1 0.9 0.1",          # only 2 points
    "1 0.1 0.1 0.9 0.1 0.9",      # odd count after class
])
def test_load_instances_rejects_malformed(tmp_path, line):
    lbl = tmp_path / "x.txt"
    _write_label(lbl, [line])
    with pytest.raises(ValueError, match="malformed polygon"):
        load_instances(lbl)


def test_load_instances_rejects_out_of_range(tmp_path):
    lbl = tmp_path / "x.txt"
    _write_label(lbl, ["2 0.1 0.1 1.5 0.1 0.9 0.9"])  # 1.5 > 1
    with pytest.raises(ValueError, match="out of range"):
        load_instances(lbl)


def test_instance_centroid_and_area():
    # Unit square polygon.
    poly = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    inst = Instance(cls_id=2, polygon=poly)
    cx, cy = inst.centroid
    assert cx == pytest.approx(0.5) and cy == pytest.approx(0.5)
    assert inst.area == pytest.approx(1.0)
    assert inst.bbox == (0.0, 0.0, 1.0, 1.0)


def test_load_sequence_requires_contiguous_frames(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir(); labels.mkdir()
    (images / "a1_train4_00001.jpg").write_bytes(b"\xff\xd8\xff")
    (images / "a1_train4_00002.jpg").write_bytes(b"\xff\xd8\xff")
    # Frame 2 is unlabeled: load_sequence should still succeed (empty belt).
    _write_label(labels / "a1_train4_00001.txt", ["1 0.1 0.1 0.9 0.1 0.9 0.9"])
    frames = load_sequence(images, "train4", 1, 2)
    assert [f.index for f in frames] == [1, 2]
    assert len(frames[0].instances) == 1
    assert frames[1].instances == ()


def test_load_sequence_raises_on_missing(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (tmp_path / "labels").mkdir()
    (images / "a1_train4_00001.jpg").write_bytes(b"\xff\xd8\xff")
    with pytest.raises(FileNotFoundError):
        load_sequence(images, "train4", 1, 2)


@pytest.mark.real_data
def test_real_train4_window_matches_m0_report(train4_images_dir):
    """M0 report: train run 4 frames 396-545, 150 frames, no missing files."""
    frames = load_sequence(train4_images_dir, "train4", 396, 150)
    assert len(frames) == 150
    # Every frame should have instances in the middle of a run.
    n_per_frame = [len(f.instances) for f in frames]
    # M0 says train4 per-frame mean 27.8, min 25, max 31 across its entire run;
    # the window should be squarely in that range.
    assert min(n_per_frame) >= 20 and max(n_per_frame) <= 35
    classes = {c for f in frames for c in (i.cls_id for i in f.instances)}
    assert classes.issubset({1, 2}) and 1 in classes  # steel always present
