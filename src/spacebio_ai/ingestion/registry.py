"""Verify pilot matrices with bounded memory and freeze the sample mapping."""

import csv
import gzip
import hashlib
from pathlib import Path

import pandas as pd

from .pilot import ATLAS, BULK, LOCK, ROOT, read, save, selection


def bulk(path, expected):
    with path.open() as stream:
        ids = next(csv.reader(stream))[1:]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f"Unexpected or duplicate columns in {path}")
    frame = pd.read_csv(path, index_col=0)
    if (
        frame.empty
        or frame.index.has_duplicates
        or frame.index.hasnans
        or not all(pd.api.types.is_integer_dtype(t) for t in frame.dtypes)
        or frame.min().min() < 0
    ):
        raise ValueError(f"Invalid bulk count table {path}")
    return ids, len(frame), hashlib.sha256("\n".join(frame.index).encode()).hexdigest()


def annotations(path):
    with gzip.open(path, "rt") as stream:
        ids = [line.rstrip().split("\t")[0] for line in stream]
    if not ids or len(ids) != len(set(ids)) or "" in ids:
        raise ValueError(f"Invalid annotation identifiers {path}")
    return ids


def single(matrix, features, barcodes):
    genes = annotations(features)
    cells = annotations(barcodes)
    with gzip.open(matrix, "rt") as stream:
        if (
            stream.readline().strip()
            != "%%MatrixMarket matrix coordinate integer general"
        ):
            raise ValueError(f"Invalid Matrix Market header {matrix}")
        line = stream.readline()
        while line.startswith("%"):
            line = stream.readline()
        g, b, nnz = map(int, line.split())
        if (g, b) != (len(genes), len(cells)) or nnz <= 0:
            raise ValueError(f"Dimension mismatch {matrix}")
        seen = 0
        with pd.read_csv(stream, sep=r"\s+", header=None, chunksize=250000) as chunks:
            for chunk in chunks:
                if (
                    chunk.shape[1] != 3
                    or not all(pd.api.types.is_integer_dtype(t) for t in chunk.dtypes)
                    or chunk.min().min() < 1
                    or chunk[0].max() > g
                    or chunk[1].max() > b
                ):
                    raise ValueError(f"Invalid coordinate or count {matrix}")
                seen += len(chunk)
        if seen != nnz:
            raise ValueError(f"Entry count mismatch {matrix}")
    return g, b, nnz, hashlib.sha256("\n".join(genes).encode()).hexdigest()


def verify():
    files = read(LOCK)
    approved = selection()
    if len(files) != len(approved):
        raise ValueError("Incomplete lock")
    for record, source in zip(files, approved, strict=True):
        if any(record[k] != v for k, v in source.items()):
            raise ValueError("Manifest changed")
        path = ROOT / record["file_name"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"Hash mismatch {path}")
    registry = []
    metadata = read("reports/sample_metadata.csv")
    for acc in sorted(ATLAS | BULK):
        group = [r for r in metadata if r["accession"] == acc]
        ids = [r["sample_id"] for r in group]
        if len(ids) != len(set(ids)) or not ids:
            raise ValueError(f"Invalid sample group {acc}")
        paths = [r for r in files if r["accession"] == acc]
        if acc in BULK:
            (item,) = paths
            matrix = ROOT / item["file_name"]
            _, g, signature = bulk(matrix, ids)
        elif len(ids) != 8 or len(paths) != 24:
            raise ValueError(f"Incomplete triplets {acc}")
        for r in group:
            sid = r["sample_id"]
            if acc in ATLAS:

                def locate(suffix, paths=paths, sid=sid):
                    (name,) = [
                        f["file_name"]
                        for f in paths
                        if f["sample_id"] == sid and f["file_name"].endswith(suffix)
                    ]
                    return ROOT / name

                matrix = locate("_matrix.mtx.gz")
                g, b, nnz, signature = single(
                    matrix, locate("_features.tsv.gz"), locate("_barcodes.tsv.gz")
                )
            registry.append(
                {
                    **r,
                    "matrix": matrix.name,
                    "sample_column": sid if acc in BULK else "",
                    "features": g,
                    "feature_order_sha256": signature,
                    "barcodes": b if acc in ATLAS else "",
                    "entries": nnz if acc in ATLAS else "",
                    "flight_ground": r["condition"]
                    in {"Space Flight", "Ground Control"},
                }
            )
    target = Path("reports/pilot_registry.csv")
    if target.exists() and read(target) != [
        {k: str(v) for k, v in row.items()} for row in registry
    ]:
        raise ValueError("Frozen registry changed. Review before replacing.")
    save(target, registry)
    print(f"Verified {len(files)} files and {len(registry)} sample mappings")


if __name__ == "__main__":
    verify()
