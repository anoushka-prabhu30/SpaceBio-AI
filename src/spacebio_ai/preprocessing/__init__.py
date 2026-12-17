"""Shared configuration and local paths."""

from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, PositiveFloat, PositiveInt


class Settings(BaseModel):
    mad: PositiveFloat
    seed: int
    neighbors: PositiveInt
    pcs: PositiveInt
    hvg: PositiveInt
    scale: PositiveInt
    clusters: PositiveInt


cfg = Settings(**yaml.safe_load(Path("configs/preprocessing.yaml").read_text()))
out = Path("data/processed")
tables = Path("reports/tables")
raw = Path("data/raw/pilot")


def registry() -> pd.DataFrame:
    return pd.read_csv("reports/pilot_registry.csv", index_col="sample_id")
