"""Sample-aligned representation cache. No remote model code."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from spacebio_ai.experiments.tracker import digest


def validate_frame(values: pd.DataFrame, ids: pd.Index, width: int) -> None:
    if (
        not values.index.is_unique
        or not values.index.equals(ids)
        or values.shape != (len(ids), width)
        or not np.isfinite(values.to_numpy()).all()
    ):
        raise ValueError("Invalid representation alignment or values")


def store(frame: pd.DataFrame, path: Path, key: str) -> None:
    validate_frame(frame, frame.index, frame.shape[1])
    frame.to_parquet(path)
    path.with_suffix(".json").write_text(
        json.dumps({"key": key, "width": frame.shape[1], "sha256": digest(path)})
    )


def load(path: Path, key: str, ids: pd.Index, width: int) -> pd.DataFrame:
    meta = json.loads(path.with_suffix(".json").read_text())
    if key != meta["key"] or width != meta["width"] or digest(path) != meta["sha256"]:
        raise ValueError("Stale cache")
    frame = pd.read_parquet(path)
    validate_frame(frame, ids, width)
    return frame
