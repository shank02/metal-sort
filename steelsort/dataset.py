"""Validated frame + annotation loader for the SteelDS subset (YOLO-seg labels, background implicit)."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np

CLASS_NAMES = {1: "steel", 2: "copper"}  # id 0 (background) never appears in label files

@dataclass(frozen=True)
class Instance:
    cls_id: int
    polygon: np.ndarray  # (N, 2) normalized [0, 1], x then y

    @property
    def cls_name(self) -> str: return CLASS_NAMES[self.cls_id]
    @property
    def centroid(self) -> np.ndarray: return self.polygon.mean(axis=0)  # vertex mean (approximate)
    @property
    def bbox(self) -> tuple[float, float, float, float]:
        (x0, y0), (x1, y1) = self.polygon.min(axis=0), self.polygon.max(axis=0); return x0, y0, x1, y1
    @property
    def area(self) -> float:
        x, y = self.polygon[:, 0], self.polygon[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

@dataclass(frozen=True)
class Frame:
    path: Path
    run: str
    index: int
    instances: tuple[Instance, ...]

_STEM = re.compile(r"a1_(train\d+|val|test)_(\d+)$")

def load_instances(label_path: Path) -> tuple[Instance, ...]:
    out = []
    if not label_path.exists(): return ()  # unlabeled frame = empty belt (verified at run starts/ends)
    for line in label_path.read_text().splitlines():
        t = line.split()
        if not t: continue
        cid, vals = int(t[0]), np.array(t[1:], dtype=float)
        if cid not in CLASS_NAMES: raise ValueError(f"{label_path}: unexpected class {cid}")
        if len(vals) % 2 or len(vals) < 6: raise ValueError(f"{label_path}: malformed polygon")
        pts = vals.reshape(-1, 2)
        if pts.min() < 0 or pts.max() > 1: raise ValueError(f"{label_path}: coordinates out of range")
        out.append(Instance(cid, pts))
    return tuple(out)

def load_sequence(images_dir: Path, run: str, start: int, count: int) -> list[Frame]:
    """Consecutive frames [start, start+count) of one run, in order. Raises if any frame is missing."""
    frames = []
    for i in range(start, start + count):
        stem = f"a1_{run}_{i:05d}" ; img = images_dir / f"{stem}.jpg"
        if not img.exists(): raise FileNotFoundError(img)
        frames.append(Frame(img, run, i, load_instances(images_dir.parent / "labels" / f"{stem}.txt")))
    return frames
