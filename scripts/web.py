"""Launch the local React build and API in one loopback process."""

import os
import sys
from pathlib import Path

if not Path("frontend/dist/index.html").exists():
    raise SystemExit("Build frontend first. See frontend/README.md")
if not Path("artifacts/viewer/tables.json").exists():
    raise SystemExit("Prepare the viewer artifacts first.")
os.execv(
    sys.executable,
    [
        sys.executable,
        "-m",
        "uvicorn",
        "api.site:app",
        "--host",
        "127.0.0.1",
        "--port",
        os.getenv("SPACEBIO_API_PORT", "8792"),
        "--no-access-log",
    ],
)
