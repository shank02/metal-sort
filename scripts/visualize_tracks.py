"""Draw tracked IDs on the extracted train4 window and write a frame strip.

Usage (from project root):
    .venv/bin/python scripts/visualize_tracks.py \
        --images data/raw/a1/train/images --run train4 --start 396 --count 150 \
        --out reports/figures/tracks_train4

Writes per-frame overlays and a montage of 8 evenly-spaced frames.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json

import cv2
import numpy as np

from steelsort.config import SimulationConfig
from steelsort.dataset import load_sequence
from steelsort.perception import OraclePerception
from steelsort.tracking import CentroidTracker


def color_for(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 2654435761 & 0xFFFFFFFF)
    return tuple(int(c) for c in rng.integers(64, 255, size=3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--run", default="train4")
    ap.add_argument("--start", type=int, default=396)
    ap.add_argument("--count", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--downscale", type=int, default=4, help="Draw at raw_px / downscale.")
    args = ap.parse_args()

    cfg = SimulationConfig.from_yaml(args.config)
    frames = load_sequence(args.images, args.run, args.start, args.count)
    oracle = OraclePerception(cfg.scale.image_width_px, cfg.scale.image_height_px)
    tracker = CentroidTracker(
        max_match_distance_px=cfg.tracker.max_match_distance_px,
        max_missed_frames=cfg.tracker.max_missed_frames,
        min_hits_to_confirm=cfg.tracker.min_hits_to_confirm,
        velocity_prior_px_per_frame=cfg.tracker.velocity_prior_px_per_frame,
    )
    args.out.mkdir(parents=True, exist_ok=True)

    overlays: list[Path] = []
    t_s = 0.0
    class_color = {1: (0, 255, 255), 2: (0, 128, 255)}  # steel yellow-ish, copper orange (BGR)
    for frame in frames:
        dets = oracle.detect(frame, timestamp_s=t_s)
        results = tracker.step(frame.index, dets)
        img = cv2.imread(str(frame.path))
        if img is None:
            raise RuntimeError(f"cv2 could not read {frame.path}")
        for r in results:
            det = r.detection
            poly = det.polygon_px.astype(np.int32)
            cv2.polylines(img, [poly], isClosed=True, color=class_color[det.cls_id], thickness=4)
            cx, cy = det.centroid_px
            cid_color = color_for(r.track_id)
            cv2.circle(img, (int(cx), int(cy)), 10, cid_color, -1)
            tag = f"#{r.track_id}" + ("" if r.is_confirmed else "?")
            cv2.putText(img, tag, (int(cx) + 12, int(cy) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, cid_color, 3, cv2.LINE_AA)
        # lines: observation + actuator
        h = cfg.scale.image_height_px
        oy = int(cfg.geometry.observation_line_frac * h)
        ay = int(cfg.geometry.actuator_line_frac * h)
        cv2.line(img, (0, oy), (img.shape[1], oy), (255, 255, 255), 2)
        cv2.line(img, (0, ay), (img.shape[1], ay), (0, 0, 255), 2)
        if args.downscale > 1:
            img = cv2.resize(img, (img.shape[1] // args.downscale, img.shape[0] // args.downscale),
                             interpolation=cv2.INTER_AREA)
        out_path = args.out / f"{frame.path.stem}.jpg"
        cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        overlays.append(out_path)
        t_s += cfg.frame_dt_s

    # Montage of 8 evenly-spaced overlays.
    picks = np.linspace(0, len(overlays) - 1, num=min(8, len(overlays))).astype(int)
    tiles = [cv2.imread(str(overlays[i])) for i in picks]
    if tiles:
        h = min(t.shape[0] for t in tiles)
        tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
        row1 = np.hstack(tiles[:4]) if len(tiles) >= 4 else np.hstack(tiles)
        if len(tiles) > 4:
            row2 = np.hstack(tiles[4:8])
            if row2.shape[1] < row1.shape[1]:
                pad = np.zeros((h, row1.shape[1] - row2.shape[1], 3), dtype=row2.dtype)
                row2 = np.hstack([row2, pad])
            montage = np.vstack([row1, row2])
        else:
            montage = row1
        cv2.imwrite(str(args.out / "montage.jpg"), montage, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # Summary stats.
    all_tracks = tracker.all_tracks()
    lengths = [t.hits for t in all_tracks]
    confirmed = sum(1 for t in all_tracks if t.confirmed)
    class_counts: dict[int, int] = {}
    for t in all_tracks:
        if t.confirmed:
            class_counts[t.cls_id] = class_counts.get(t.cls_id, 0) + 1
    summary = {
        "run": args.run, "start": args.start, "count": args.count,
        "n_tracks_total": len(all_tracks),
        "n_tracks_confirmed": confirmed,
        "class_counts_confirmed": {("steel" if k == 1 else "copper"): v for k, v in class_counts.items()},
        "track_length_hits": {
            "min": int(min(lengths)) if lengths else 0,
            "max": int(max(lengths)) if lengths else 0,
            "median": float(np.median(lengths)) if lengths else 0.0,
            "mean": float(np.mean(lengths)) if lengths else 0.0,
        },
        "n_ambiguous_associations": len(tracker.ambiguity_log),
        "frame_dt_s_simulated": cfg.frame_dt_s,
        "belt_speed_m_s_simulated": cfg.time.belt_speed_m_s,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
