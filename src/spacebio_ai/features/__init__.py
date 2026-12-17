"""Prediction transforms. Only fit inside a training split."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


def panels(mapping: pd.DataFrame) -> dict[str, list[str]]:
    sets = yaml.safe_load(Path("configs/features.yaml").read_text())["panels"]
    return {
        name: mapping.index[
            mapping.symbol.isin(symbols) & ~mapping.symbol.duplicated(keep=False)
        ].tolist()
        for name, symbols in sets.items()
    }


class Counts(TransformerMixin, BaseEstimator):
    def __init__(self, groups=None):
        self.groups = groups

    def fit(self, X: pd.DataFrame, y=None):
        if X.columns.has_duplicates:
            raise ValueError("Duplicate genes")
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = len(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        if (
            not X.columns.equals(pd.Index(self.feature_names_in_))
            or not np.isfinite(X.to_numpy()).all()
            or (X < 0).any().any()
            or (X.sum(axis=1) <= 0).any()
        ):
            raise ValueError("Nonfinite, negative, empty or misaligned counts")
        log = np.log1p(X.div(X.sum(axis=1), axis=0) * 1e6)
        if self.groups is None:
            return log
        if any(not ids for ids in self.groups.values()):
            raise ValueError("Empty panel")
        return pd.DataFrame(
            {name: log[ids].mean(axis=1) for name, ids in self.groups.items()}
        )


def pipeline(groups: dict | None = None, k: int | None = None) -> Pipeline:
    steps = [("counts", Counts(groups))]
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    return Pipeline([*steps, ("scale", StandardScaler())])
