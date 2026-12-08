"""API-layer tests via starlette.testclient (httpx-backed).

These exercise the real routes end-to-end against the real a1 extract. The
runs_dir is isolated per test in tmp_path so parallel/ordered runs can't
leak state through the filesystem.
"""
from __future__ import annotations
from pathlib import Path
import pytest

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - import guard
    TestClient = None  # type: ignore

from steelsort.api import create_app


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_ROOT = PROJECT_ROOT / "data" / "raw" / "a1"


@pytest.fixture
def client(tmp_path):
    if TestClient is None:
        pytest.skip("fastapi.testclient unavailable")
    app = create_app(
        project_root=PROJECT_ROOT,
        images_root=IMAGES_ROOT,
        config_path=PROJECT_ROOT / "configs" / "default.yaml",
        runs_dir=tmp_path / "runs",
        eval_dir=PROJECT_ROOT / "reports" / "eval",
    )
    return TestClient(app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["service"] == "steelsort"


@pytest.mark.real_data
def test_dataset_lists_extracted_sequences(client):
    if not IMAGES_ROOT.exists():
        pytest.skip("no real data")
    r = client.get("/api/dataset")
    assert r.status_code == 200
    body = r.json()
    assert body["class_names"]["1"] == "steel"
    assert body["class_names"]["2"] == "copper"
    assert body["scale_px_per_m"] == 3736.0
    runs = {(s["split"], s["run"]) for s in body["sequences"]}
    assert ("train", "train4") in runs


@pytest.mark.real_data
def test_frame_returns_detections_and_image(client):
    if not IMAGES_ROOT.exists():
        pytest.skip("no real data")
    r = client.get("/api/frames/a1_train4_00396")
    assert r.status_code == 200
    body = r.json()
    assert body["frame_index"] == 396
    assert body["run"] == "train4"
    assert body["image_width_px"] == 3840 and body["image_height_px"] == 2160
    # The M0 inspection says 30 instances in this frame; just check it's in range.
    assert 20 <= len(body["detections"]) <= 35
    # cls_name mapping sanity.
    assert set(d["cls_name"] for d in body["detections"]).issubset({"steel", "copper"})
    # Image bytes endpoint works.
    img = client.get("/api/frames/a1_train4_00396/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"


def test_frame_404_for_unknown(client):
    r = client.get("/api/frames/does_not_exist_00000")
    assert r.status_code == 404


@pytest.mark.real_data
def test_simulation_run_persist_and_fetch(client):
    if not IMAGES_ROOT.exists():
        pytest.skip("no real data")
    req = {"run": "train4", "start": 396, "count": 60,
           "overrides": {"time.belt_speed_m_s": 0.6}}
    r = client.post("/api/simulation/run", json=req)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "run_id" in body
    run_id = body["run_id"]
    # Summary echoed.
    assert "scheduling" in body["summary"]
    # Config override reflected.
    assert body["config_snapshot"]["time"]["belt_speed_m_s"] == 0.6
    # Fetch by id round-trips.
    r2 = client.get(f"/api/simulation/{run_id}")
    assert r2.status_code == 200
    assert r2.json()["run_id"] == run_id
    # Listing contains it.
    r3 = client.get("/api/simulation")
    assert any(row["run_id"] == run_id for row in r3.json()["runs"])


def test_simulation_404_for_unknown(client):
    r = client.get("/api/simulation/doesnotexist")
    assert r.status_code == 404


def test_simulation_422_for_unknown_override(client, tmp_path):
    req = {"run": "train4", "start": 396, "count": 5,
           "overrides": {"nope.not_real": 0}}
    r = client.post("/api/simulation/run", json=req)
    assert r.status_code == 422


def test_benchmarks_route_returns_note_even_without_file(client, tmp_path):
    # Point the client at an empty eval dir so benchmark file is absent.
    app = create_app(
        project_root=PROJECT_ROOT, images_root=IMAGES_ROOT,
        config_path=PROJECT_ROOT / "configs" / "default.yaml",
        runs_dir=tmp_path / "runs", eval_dir=tmp_path / "empty_eval",
    )
    client2 = TestClient(app)
    r = client2.get("/api/benchmarks")
    assert r.status_code == 200
    body = r.json()
    assert body["exists"] is False and body["benchmark"] is None
    assert "Proxy" in body["note"]


def test_metrics_route_returns_note_even_without_file(client, tmp_path):
    app = create_app(
        project_root=PROJECT_ROOT, images_root=IMAGES_ROOT,
        config_path=PROJECT_ROOT / "configs" / "default.yaml",
        runs_dir=tmp_path / "runs", eval_dir=tmp_path / "empty_eval",
    )
    client2 = TestClient(app)
    r = client2.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["exists"] is False and body["metrics"] is None


@pytest.mark.real_data
def test_metrics_route_serves_file_when_present(client):
    # /reports/eval/metrics.json was written by `python -m steelsort.evaluate` in M3.
    metrics_file = PROJECT_ROOT / "reports" / "eval" / "metrics.json"
    if not metrics_file.exists():
        pytest.skip("no M3 metrics available")
    r = client.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["exists"] is True and body["metrics"] is not None
    assert "experiments" in body["metrics"]
