"""Thin service layer. The FastAPI routes are pure IO + validation; the real
work lives here and uses only the core steelsort modules. This keeps
simulation logic completely independent of FastAPI (a core M4 requirement).
"""
from __future__ import annotations
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import copy
import json
import uuid

from ..config import SimulationConfig
from ..control import run_simulation
from ..dataset import load_sequence, CLASS_NAMES
from ..perception import OraclePerception


class ServerPaths:
    """Where to read inputs from and where to put API artifacts."""

    def __init__(self, project_root: Path, images_root: Path, config_path: Path,
                 runs_dir: Path, eval_dir: Path) -> None:
        self.project_root = project_root
        self.images_root = images_root        # e.g. data/raw/a1
        self.config_path = config_path
        self.runs_dir = runs_dir
        self.eval_dir = eval_dir

    def split_dir(self, split: str) -> Path:
        return self.images_root / split / "images"


def list_available_sequences(paths: ServerPaths) -> list[dict]:
    """Infer available (split, run) pairs from the images directory."""
    out: list[dict] = []
    if not paths.images_root.exists():
        return out
    for split_dir in sorted(paths.images_root.iterdir()):
        split = split_dir.name
        images_dir = split_dir / "images"
        if not images_dir.is_dir():
            continue
        runs: dict[str, list[int]] = {}
        for p in images_dir.glob("*.jpg"):
            # file stem: a1_{run}_{index:05d}
            parts = p.stem.split("_")
            if len(parts) < 3:
                continue
            run = parts[1]
            try:
                idx = int(parts[-1])
            except ValueError:
                continue
            runs.setdefault(run, []).append(idx)
        for run, idxs in runs.items():
            idxs.sort()
            out.append({
                "split": split, "run": run,
                "start": idxs[0], "count": len(idxs),
                "n_frames_on_disk": len(idxs),
            })
    return out


def find_frame_path(paths: ServerPaths, frame_id: str) -> tuple[Path, str, int]:
    """Resolve 'a1_train4_00396' -> (image_path, run, index). Raises FileNotFoundError."""
    for split_dir in paths.images_root.iterdir() if paths.images_root.exists() else []:
        candidate = split_dir / "images" / f"{frame_id}.jpg"
        if candidate.exists():
            parts = frame_id.split("_")
            run = parts[1]; idx = int(parts[-1])
            return candidate, run, idx
    raise FileNotFoundError(frame_id)


def frame_response_dict(paths: ServerPaths, cfg: SimulationConfig, frame_id: str) -> dict:
    img_path, run, idx = find_frame_path(paths, frame_id)
    frames = load_sequence(img_path.parent, run, idx, 1)
    frame = frames[0]
    oracle = OraclePerception(cfg.scale.image_width_px, cfg.scale.image_height_px)
    dets = oracle.detect(frame, timestamp_s=0.0)
    return {
        "frame_index": idx,
        "run": run,
        "image_width_px": cfg.scale.image_width_px,
        "image_height_px": cfg.scale.image_height_px,
        "image_url": f"/api/frames/{frame_id}/image",
        "detections": [
            {
                "cls_id": d.cls_id, "cls_name": CLASS_NAMES[d.cls_id],
                "centroid_px": d.centroid_px, "bbox_px": d.bbox_px,
                "leading_edge_y_px": d.leading_edge_y_px,
                "trailing_edge_y_px": d.trailing_edge_y_px,
                "area_px2": d.area_px2, "confidence": d.confidence,
                "source": d.source,
            }
            for d in dets
        ],
    }


def _apply_dotted(cfg_dump: dict, overrides: dict[str, Any]) -> dict:
    out = copy.deepcopy(cfg_dump)
    for k, v in overrides.items():
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            if p not in cur:
                raise KeyError(f"Unknown override path: {k}")
            cur = cur[p]
        if parts[-1] not in cur and not isinstance(cur, dict):
            raise KeyError(f"Unknown override path: {k}")
        cur[parts[-1]] = v
    return out


_SEQUENCE_CACHE: dict[tuple[str, str, int, int], list] = {}


def _cached_load_sequence(images_dir: Path, run: str, start: int, count: int):
    """Cache loaded Frame objects so repeat API calls don't re-read 150 label
    files from disk (first call on this sequence can take several seconds on
    external storage; subsequent calls are then a hash lookup)."""
    key = (str(images_dir), run, start, count)
    hit = _SEQUENCE_CACHE.get(key)
    if hit is not None:
        return hit
    frames = load_sequence(images_dir, run, start, count)
    _SEQUENCE_CACHE[key] = frames
    return frames


def submit_run(paths: ServerPaths, base_cfg: SimulationConfig, req: dict) -> dict:
    """Run a simulation synchronously and persist its summary as JSON on disk.

    `req` fields: run, start, count, overrides.
    """
    merged = _apply_dotted(base_cfg.model_dump(), req.get("overrides", {}))
    cfg = SimulationConfig.model_validate(merged)

    # Resolve images_dir for the requested run. We pick whichever split has
    # frames matching `a1_{run}_{start:05d}.jpg`.
    run = req["run"]; start = int(req["start"]); count = int(req["count"])
    images_dir = None
    for split_dir in paths.images_root.iterdir() if paths.images_root.exists() else []:
        candidate = split_dir / "images" / f"a1_{run}_{start:05d}.jpg"
        if candidate.exists():
            images_dir = candidate.parent
            break
    if images_dir is None:
        raise FileNotFoundError(f"No frames found for run={run} start={start}")

    frames = _cached_load_sequence(images_dir, run, start, count)
    result = run_simulation(cfg, frames)

    run_id = uuid.uuid4().hex[:12]
    record = {
        "run_id": run_id,
        "sequence": {"run": run, "start": start, "count": count,
                     "images_dir": str(images_dir)},
        "summary": result.summary(),
        "overrides": req.get("overrides", {}),
        "config_snapshot": merged,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    paths.runs_dir.mkdir(parents=True, exist_ok=True)
    (paths.runs_dir / f"{run_id}.json").write_text(json.dumps(record, indent=2))
    return record


def load_run(paths: ServerPaths, run_id: str) -> dict:
    p = paths.runs_dir / f"{run_id}.json"
    if not p.exists():
        raise FileNotFoundError(run_id)
    return json.loads(p.read_text())


def list_runs(paths: ServerPaths) -> list[dict]:
    out: list[dict] = []
    if not paths.runs_dir.exists():
        return out
    for p in sorted(paths.runs_dir.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        rec = json.loads(p.read_text())
        out.append({
            "run_id": rec["run_id"],
            "created_at": rec["created_at"],
            "sequence": rec["sequence"],
            "overrides": rec.get("overrides", {}),
            "copper_recovery": rec["summary"]["physical_simulated"]["copper_recovery"],
        })
    return out


def load_metrics(paths: ServerPaths) -> dict | None:
    p = paths.eval_dir / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def load_benchmark(paths: ServerPaths) -> dict | None:
    p = paths.eval_dir / "benchmark.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())
