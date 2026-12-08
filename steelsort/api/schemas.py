"""Pydantic request/response models for the FastAPI layer."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "steelsort"
    version: str = "0.1.0"


class DatasetSequence(BaseModel):
    split: str
    run: str
    start: int
    count: int
    n_frames_on_disk: int


class DatasetResponse(BaseModel):
    root: str
    sequences: list[DatasetSequence]
    class_names: dict[int, str]
    scale_px_per_m: float
    note: str


class DetectionJson(BaseModel):
    cls_id: int
    cls_name: str
    centroid_px: tuple[float, float]
    bbox_px: tuple[float, float, float, float]
    leading_edge_y_px: float
    trailing_edge_y_px: float
    area_px2: float
    confidence: float
    source: str


class FrameResponse(BaseModel):
    frame_index: int
    run: str
    image_width_px: int
    image_height_px: int
    image_url: str = Field(description="Relative URL to fetch the JPEG bytes.")
    detections: list[DetectionJson]


class RunRequest(BaseModel):
    """Overrides are dotted-paths just like the CLI's --set. All optional; the
    server falls back to configs/default.yaml for anything not given."""
    run: str = "train4"
    start: int = 396
    count: int = 150
    overrides: dict[str, Any] = Field(default_factory=dict)


class RunSummaryResponse(BaseModel):
    run_id: str
    sequence: dict
    summary: dict
    overrides: dict
    config_snapshot: dict
    created_at: str


class RunListResponse(BaseModel):
    runs: list[dict]


class BenchmarkResponse(BaseModel):
    exists: bool
    benchmark: dict | None = None
    note: str


class MetricsResponse(BaseModel):
    exists: bool
    metrics: dict | None = None
    note: str
