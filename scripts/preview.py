"""Serve the real interface with only the synthetic smoke-test catalog."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from scripts.ci_smoke import synthetic

if __name__ == "__main__":
    if not Path("frontend/dist/index.html").is_file():
        raise SystemExit("Run npm run build in frontend first")
    with TemporaryDirectory() as temp:
        root, viewer = synthetic(Path(temp))
        os.environ.update(
            SPACEBIO_ARTIFACTS=str(root),
            SPACEBIO_VIEWER=str(viewer),
            SPACEBIO_MODE="portfolio",
        )
        print("Synthetic preview at http://127.0.0.1:8792/glossary", flush=True)
        uvicorn.run("api.site:app", host="127.0.0.1", port=8792)
