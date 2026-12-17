"""Synthetic CI only. Serve no biological records and exercise real built assets."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pandas as pd
from playwright.sync_api import sync_playwright

from spacebio_ai.experiments.tracker import digest


def synthetic(folder):
    a = folder / "application" / "portfolio"
    b = folder / "viewer"
    a.mkdir(parents=True)
    b.mkdir()
    fake = pd.DataFrame({"accession": ["SYNTHETIC-CI"]})
    fake.to_parquet(a / "datasets.parquet", index=False)
    fixture = {
        "schema": "1.0",
        "mode": "portfolio",
        "revision": "synthetic-ci",
        "tables": {
            "datasets": {
                "columns": ["accession"],
                "sha256": digest(a / "datasets.parquet"),
            }
        },
    }
    (a / "manifest.json").write_text(json.dumps(fixture))
    fake.to_parquet(b / "portfolio.parquet", index=False)
    (b / "tables.json").write_text(
        json.dumps(
            {
                "tables": {},
                "atlas": {"portfolio.parquet": digest(b / "portfolio.parquet")},
            }
        )
    )
    return a.parent, b


def smoke(url):
    for _ in range(80):
        try:
            if httpx.get(url + "/api/health").json()["revision"] == "synthetic-ci":
                break
        except httpx.TransportError:
            time.sleep(0.25)
    else:
        raise RuntimeError("No synthetic service")
    assert httpx.get(url + "/api/datasets").json()["records"] == [
        {"accession": "SYNTHETIC-CI"}
    ]
    assert httpx.get(url + "/api/datasets?limit=6000").status_code == 422
    assert httpx.post(url + "/api/datasets").status_code == 405
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(url + "/glossary")
        page.get_by_label("Search terms").fill("pseudobulk")
        page.locator("article").first.wait_for()
        assert page.locator("article").count() == 1
        page.get_by_label("Toggle sidebar").click()
        page.locator(".rail").get_by_label("Methodology").click()
        page.get_by_text("Animal-level summaries").wait_for()
        browser.close()


if __name__ == "__main__":
    if "container" in sys.argv:
        smoke("http://127.0.0.1:8794")
    elif "fixture" in sys.argv:
        synthetic(Path(".cache/ci-only"))
    else:
        with tempfile.TemporaryDirectory() as folder:
            root, viewer = synthetic(Path(folder))
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "api.site:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8795",
                ],
                env={
                    **os.environ,
                    "SPACEBIO_ARTIFACTS": str(root),
                    "SPACEBIO_VIEWER": str(viewer),
                    "SPACEBIO_MODE": "portfolio",
                },
            )
            try:
                smoke("http://127.0.0.1:8795")
            finally:
                proc.terminate()
                proc.wait(timeout=15)
