"""Inference-latency benchmark for a NAMED proxy model.

The proxy is pretrained YOLO11n-seg (COCO, Ultralytics). SteelSort has no
trained model yet; this benchmark is explicitly a stand-in that lets us feed a
realistic latency distribution into `run_simulation`. It is NOT a measure of
SteelSort's perception quality -- the model has never seen steel or copper.

We measure three stages separately (preprocess / infer / postprocess) by
wrapping Ultralytics' predictor, plus total wall-clock. The run is repeated
with warmup and proper MPS synchronisation so the latency samples are not
contaminated by dispatch lag.

Report: p50 / p95 / p99 in ms, plus mean and n.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import json
import time
import statistics

import numpy as np


Device = Literal["cpu", "mps"]


@dataclass
class StageSummary:
    stage: str
    n: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


@dataclass
class BenchmarkResult:
    model_name: str
    device: str
    image_size_px: int
    n_warmup: int
    n_measure: int
    stages: list[StageSummary]
    total_ms_samples: list[float]

    def by_stage(self, stage: str) -> StageSummary | None:
        for s in self.stages:
            if s.stage == stage:
                return s
        return None


def _summarize(stage: str, samples_ms: list[float]) -> StageSummary:
    arr = np.array(samples_ms)
    return StageSummary(
        stage=stage, n=len(arr),
        mean_ms=float(arr.mean()),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        min_ms=float(arr.min()),
        max_ms=float(arr.max()),
    )


def benchmark_proxy_model(
    image_paths: list[Path],
    device: Device = "mps",
    weights: str = "yolo11n-seg.pt",
    image_size: int = 640,
    n_warmup: int = 10,
    n_measure: int = 60,
) -> BenchmarkResult:
    """Run YOLO11n-seg over `image_paths` and record per-stage latency."""
    import torch
    from ultralytics import YOLO

    model = YOLO(weights)
    # Pre-move weights to device once. Ultralytics will handle input device too.
    _ = model.predict(str(image_paths[0]), imgsz=image_size, device=device,
                      verbose=False, save=False)  # one-shot ensures weights uploaded

    pre_samples: list[float] = []
    inf_samples: list[float] = []
    post_samples: list[float] = []
    total_samples: list[float] = []

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    n_total = n_warmup + n_measure
    for i in range(n_total):
        img = image_paths[i % len(image_paths)]
        t0 = time.perf_counter()
        results = model.predict(str(img), imgsz=image_size, device=device,
                                verbose=False, save=False)
        sync()
        t1 = time.perf_counter()
        # Ultralytics records its own stage-wise timings in result.speed (ms).
        r = results[0]
        if i >= n_warmup:
            pre_samples.append(float(r.speed["preprocess"]))
            inf_samples.append(float(r.speed["inference"]))
            post_samples.append(float(r.speed["postprocess"]))
            total_samples.append((t1 - t0) * 1000.0)

    return BenchmarkResult(
        model_name=weights,
        device=device,
        image_size_px=image_size,
        n_warmup=n_warmup,
        n_measure=n_measure,
        stages=[
            _summarize("preprocess", pre_samples),
            _summarize("inference", inf_samples),
            _summarize("postprocess", post_samples),
            _summarize("total_wallclock", total_samples),
        ],
        total_ms_samples=total_samples,
    )


def result_to_dict(r: BenchmarkResult) -> dict:
    return {
        "model_name": r.model_name,
        "device": r.device,
        "image_size_px": r.image_size_px,
        "n_warmup": r.n_warmup,
        "n_measure": r.n_measure,
        "stages": [s.__dict__ for s in r.stages],
        "total_ms_samples": r.total_ms_samples,
        "note": (
            "This is a PROXY model benchmark. YOLO11n-seg has never seen steel "
            "or copper; the distribution here is used only as a realistic input "
            "to the SteelSort simulator's inference_latency_s parameter."
        ),
    }
