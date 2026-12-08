"""Local server entrypoint:
    python -m steelsort.serve [--host 127.0.0.1] [--port 8000]
"""
from __future__ import annotations
import argparse
from pathlib import Path

import uvicorn

from .api import create_app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    args = ap.parse_args()

    app = create_app(project_root=args.project_root)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
