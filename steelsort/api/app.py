"""FastAPI app factory. Keep this file thin: validation + routing only."""
from __future__ import annotations
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from ..config import SimulationConfig
from ..dataset import CLASS_NAMES
from . import services
from .schemas import (
    HealthResponse, DatasetResponse, FrameResponse,
    RunRequest, RunSummaryResponse, RunListResponse,
    BenchmarkResponse, MetricsResponse,
)


def create_app(
    project_root: Path | None = None,
    images_root: Path | None = None,
    config_path: Path | None = None,
    runs_dir: Path | None = None,
    eval_dir: Path | None = None,
) -> FastAPI:
    project_root = Path(project_root) if project_root else Path.cwd()
    images_root = Path(images_root) if images_root else project_root / "data/raw/a1"
    config_path = Path(config_path) if config_path else project_root / "configs/default.yaml"
    runs_dir = Path(runs_dir) if runs_dir else project_root / "reports/api_runs"
    eval_dir = Path(eval_dir) if eval_dir else project_root / "reports/eval"

    paths = services.ServerPaths(
        project_root=project_root, images_root=images_root,
        config_path=config_path, runs_dir=runs_dir, eval_dir=eval_dir,
    )
    base_cfg = SimulationConfig.from_yaml(config_path) if config_path.exists() else SimulationConfig()

    app = FastAPI(
        title="SteelSort API",
        description="Minimal local backend for the SteelSort simulator. "
                    "All physical values returned are SIMULATED; MEASURED values "
                    "(e.g. the proxy YOLO11n-seg benchmark) are labelled as such "
                    "in the payload.",
        version="0.1.0",
    )
    # Local dev: Vite serves the dashboard on :5173; FastAPI on :8000. Allow
    # that origin (and the standard loopback variants) so the dashboard can
    # fetch /api/... without a proxy.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173", "http://127.0.0.1:5173",
            "http://localhost:4173", "http://127.0.0.1:4173",
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/api/dataset", response_model=DatasetResponse)
    def dataset() -> DatasetResponse:
        seqs = services.list_available_sequences(paths)
        return DatasetResponse(
            root=str(images_root),
            sequences=seqs,
            class_names=CLASS_NAMES,
            scale_px_per_m=base_cfg.scale.px_per_m,
            note=("Scale and frame interval are SIMULATION ASSUMPTIONS derived "
                  "in Milestone 0. See reports/M0_inspection_report.md."),
        )

    @app.get("/api/frames/{frame_id}", response_model=FrameResponse)
    def frame(frame_id: str) -> FrameResponse:
        try:
            data = services.frame_response_dict(paths, base_cfg, frame_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"frame {frame_id} not found")
        return FrameResponse(**data)

    @app.get("/api/frames/{frame_id}/image")
    def frame_image(frame_id: str) -> FileResponse:
        try:
            path, _run, _idx = services.find_frame_path(paths, frame_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"frame {frame_id} not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/simulation/run", response_model=RunSummaryResponse)
    def simulation_run(req: RunRequest) -> RunSummaryResponse:
        try:
            record = services.submit_run(paths, base_cfg, req.model_dump())
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except KeyError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            # Validation errors from Pydantic bubble out as 400s.
            raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}")
        return RunSummaryResponse(**record)

    @app.get("/api/simulation/{run_id}", response_model=RunSummaryResponse)
    def simulation_get(run_id: str) -> RunSummaryResponse:
        try:
            record = services.load_run(paths, run_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        return RunSummaryResponse(**record)

    @app.get("/api/simulation", response_model=RunListResponse)
    def simulation_list() -> RunListResponse:
        return RunListResponse(runs=services.list_runs(paths))

    @app.get("/api/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        m = services.load_metrics(paths)
        return MetricsResponse(
            exists=m is not None, metrics=m,
            note=("Precomputed by `python -m steelsort.evaluate`. "
                  "Includes the M3 experiment sweeps (SIMULATED) and the "
                  "proxy-model inference benchmark (MEASURED on MPS)."),
        )

    @app.get("/api/benchmarks", response_model=BenchmarkResponse)
    def benchmarks() -> BenchmarkResponse:
        b = services.load_benchmark(paths)
        return BenchmarkResponse(
            exists=b is not None, benchmark=b,
            note=("Proxy model: pretrained YOLO11n-seg on COCO weights, NEVER "
                  "trained on SteelDS. Latency is MEASURED on Apple M2 MPS and "
                  "fed into the simulator as a configurable input."),
        )

    return app
