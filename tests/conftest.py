"""Shared paths/fixtures. Tests that need real imagery mark themselves with
`@pytest.mark.real_data` and skip when the external data dir is missing."""
from __future__ import annotations
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_A1 = PROJECT_ROOT / "data" / "raw" / "a1"


def pytest_configure(config):
    config.addinivalue_line("markers", "real_data: requires extracted SteelDS a1 frames")


@pytest.fixture(scope="session")
def train4_images_dir() -> Path:
    p = RAW_A1 / "train" / "images"
    if not p.exists():
        pytest.skip(f"no real data at {p}")
    return p


@pytest.fixture(scope="session")
def val_images_dir() -> Path:
    p = RAW_A1 / "val" / "images"
    if not p.exists():
        pytest.skip(f"no real data at {p}")
    return p
