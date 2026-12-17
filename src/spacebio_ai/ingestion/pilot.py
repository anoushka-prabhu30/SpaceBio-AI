"""Retrieve only the approved Phase 1B files and pin their contents."""

import csv
import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path("data/raw/pilot")
LOCK = Path("reports/pilot_files.csv")
ATLAS = {"OSD-918", "OSD-922", "OSD-924"}
BULK = {"OSD-47", "OSD-137", "OSD-242", "OSD-245"}


def read(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def selection():
    rows = []
    for r in read("reports/file_manifest.csv"):
        acc, name = r["accession"], r["file_name"]
        if acc in ATLAS and name.endswith(
            ("_matrix.mtx.gz", "_barcodes.tsv.gz", "_features.tsv.gz")
        ):
            host = "ftp.ncbi.nlm.nih.gov"
        elif (
            acc in BULK
            and name
            == f"GLDS-{acc[4:]}_rna_seq_STAR_Unnormalized_Counts_GLbulkRNAseq.csv"
        ):
            host = "osdr.nasa.gov"
        else:
            continue
        url = urlparse(r["download_url"])
        if url.scheme != "https" or url.hostname != host or Path(name).name != name:
            raise ValueError(name)
        rows.append(r)
    if (
        len(rows) != 76
        or len({r["file_name"] for r in rows}) != 76
        or sum(int(r["size_bytes"]) for r in rows) != 229089160
    ):
        raise ValueError("Pilot scope changed")
    return sorted(rows, key=lambda r: r["file_name"])


def fetch(session, r, path):
    size = int(r["size_bytes"])
    if path.exists():
        if path.stat().st_size != size:
            raise ValueError(f"Unexpected local length {path}")
        return
    part = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with session.get(
                r["download_url"], timeout=(10, 60), stream=True
            ) as response:
                response.raise_for_status()
                with part.open("wb") as out:
                    for chunk in response.iter_content(131072):
                        if out.tell() + len(chunk) > size:
                            raise ValueError(f"Oversized {path}")
                        out.write(chunk)
                if part.stat().st_size != size:
                    raise OSError(f"Short response {path}")
                part.replace(path)
                return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def main():
    pinned = {r["file_name"]: r for r in read(LOCK)} if LOCK.exists() else {}
    rows = []
    ROOT.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for i, r in enumerate(selection(), 1):
            path = ROOT / r["file_name"]
            print(i, path.name, flush=True)
            fetch(session, r, path)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if pinned and pinned[path.name]["sha256"] != digest:
                raise ValueError(f"Checksum mismatch {path}")
            rows.append(
                {
                    **r,
                    "sha256": digest,
                    "local_mtime_utc": datetime.fromtimestamp(
                        path.stat().st_mtime, UTC
                    ).isoformat(),
                }
            )
    save(LOCK, rows)


if __name__ == "__main__":
    main()
